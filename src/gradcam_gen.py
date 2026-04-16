import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        stride=1,
        padding=0,
        dilation=1,
        bias=False,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pointwise(x)
        return x


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super().__init__()

        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=True)
        rep = []
        filters = in_filters

        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))

        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)

        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp

        x += skip
        return x


class Xception(nn.Module):
    def __init__(self, xception_config):
        super().__init__()
        self.num_classes = xception_config["num_classes"]
        self.mode = xception_config["mode"]
        inc = xception_config["inc"]
        dropout = xception_config["dropout"]

        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)

        self.block4 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block8 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)

        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)

        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)

        final_channel = 2048
        if self.mode == "adjust_channel_iid":
            final_channel = 512
            self.mode = "adjust_channel"

        self.last_linear = nn.Linear(final_channel, self.num_classes)
        if dropout:
            self.last_linear = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(final_channel, self.num_classes),
            )

        self.adjust_channel = nn.Sequential(
            nn.Conv2d(2048, 512, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
        )

    def features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)

        x = self.conv4(x)
        x = self.bn4(x)

        if self.mode == "adjust_channel":
            x = self.adjust_channel(x)

        return x

    def classifier(self, features):
        if self.mode == "adjust_channel":
            x = features
        else:
            x = self.relu(features)

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.last_linear(x)

    def forward(self, x):
        features = self.features(x)
        logits = self.classifier(features)
        return logits


BACKBONE_CONFIG = {
    "mode": "original",
    "num_classes": 2,
    "inc": 3,
    "dropout": False,
}
IMAGE_SIZE = 256
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
MAX_IMAGES = 20


def build_transform():
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD),
        ]
    )


def load_model(ckpt_path, device):
    model = Xception(BACKBONE_CONFIG)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = {k[len("backbone."):]: v for k, v in ckpt.items() if k.startswith("backbone.")}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def load_image_tensor(image_path, transform):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"failed to read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    tensor = transform(image_rgb).unsqueeze(0)
    return image_bgr, tensor


def generate_gradcam(model, input_tensor, class_idx=1):
    model.zero_grad(set_to_none=True)

    features = model.features(input_tensor)
    features.retain_grad()
    logits = model.classifier(features)
    probs = torch.softmax(logits, dim=1)
    score = probs[:, class_idx]
    pred = int(probs.argmax(dim=1).item())

    logits[:, class_idx].backward()

    grads = features.grad[0]
    fmap = features.detach()[0]
    weights = grads.mean(dim=(1, 2))
    cam = torch.sum(weights[:, None, None] * fmap, dim=0)
    cam = torch.relu(cam)

    cam -= cam.min()
    cam_max = cam.max()
    if cam_max > 0:
        cam /= cam_max

    return cam.cpu().numpy(), float(score.item()), pred


def overlay_heatmap(image_bgr, cam, score, pred):
    heatmap = cv2.resize(cam, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.6, heatmap, 0.4, 0.0)

    text = f"score={score:.4f} pred={pred}"
    cv2.putText(
        overlay,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def collect_images(frames_dir):
    exts = ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG")
    image_paths = []
    for ext in exts:
        image_paths.extend(frames_dir.glob(ext))
    return sorted(image_paths)[:MAX_IMAGES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    frames_dir = Path(args.frames_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    if not frames_dir.exists():
        raise FileNotFoundError(f"frames directory not found: {frames_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = build_transform()
    model = load_model(str(ckpt_path), device)

    image_paths = collect_images(frames_dir)
    if not image_paths:
        raise ValueError(f"no JPG images found in {frames_dir}")

    for image_path in image_paths:
        image_bgr, input_tensor = load_image_tensor(image_path, transform)
        input_tensor = input_tensor.to(device)

        cam, score, pred = generate_gradcam(model, input_tensor, class_idx=1)
        overlay = overlay_heatmap(image_bgr, cam, score, pred)

        out_path = out_dir / image_path.name
        cv2.imwrite(str(out_path), overlay)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
