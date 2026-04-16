import argparse
import csv
import sys
from pathlib import Path

import cv2
import torch
import yaml

ROOT = Path.home() / "College" / "DeepfakeBench"
sys.path.insert(0, str(ROOT / "training"))

from networks.xception import Xception


def preprocess_image(path, size, mean, std):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"failed to read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x - mean) / std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    with open(ROOT / "training/config/detector/xception.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Xception(cfg["backbone_config"]).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = {k[len("backbone."):]: v for k, v in ckpt.items() if k.startswith("backbone.")}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    frames_dir = Path(args.frames_dir)
    image_paths = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.JPG")) + list(frames_dir.glob("*.jpeg")) + list(frames_dir.glob("*.JPEG")))

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "score", "pred"])
        writer.writeheader()

        for image_path in image_paths:
            x = preprocess_image(
                image_path,
                size=cfg["resolution"],
                mean=cfg["mean"],
                std=cfg["std"],
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                feat = model.features(x)
                logits = model.classifier(feat)
                score = torch.softmax(logits, dim=1)[0, 1].item()

            writer.writerow({
                "image_path": str(image_path),
                "label": args.label,
                "score": f"{score:.6f}",
                "pred": int(score >= 0.5),
            })


if __name__ == "__main__":
    main()