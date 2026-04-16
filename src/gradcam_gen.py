import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from xception_ffpp import build_transform, collect_image_paths, load_image_tensor, load_model


MAX_IMAGES = 10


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

    # Load top-N highest fake_prob frames from predictions.csv if available,
    # filtered to paths under frames_dir; otherwise run inference on frames_dir.
    predictions_csv = Path("outputs/predictions.csv")
    if predictions_csv.exists():
        frames_dir_resolved = frames_dir.resolve()
        with open(predictions_csv) as f:
            rows = list(csv.DictReader(f))
        under_dir = [r for r in rows if Path(r["path"]).resolve().is_relative_to(frames_dir_resolved)]
        fake_rows = [r for r in under_dir if int(r["label"]) == 1]
        fake_rows.sort(key=lambda r: float(r["fake_prob"]), reverse=True)
        image_paths = [Path(r["path"]) for r in fake_rows[:MAX_IMAGES]
                       if Path(r["path"]).exists()]
        print(f"[gradcam] using top {len(image_paths)} fakes from predictions.csv under {frames_dir}")
    else:
        image_paths = collect_image_paths(frames_dir, limit=MAX_IMAGES)

    if not image_paths:
        raise ValueError(f"no images to process")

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
