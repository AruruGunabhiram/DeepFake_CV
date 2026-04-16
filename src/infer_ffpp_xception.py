import argparse
import csv
from pathlib import Path

import torch

from xception_ffpp import collect_image_paths, load_model, preprocess_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    frames_dir = Path(args.frames_dir)
    image_paths = collect_image_paths(frames_dir)

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "score", "pred"])
        writer.writeheader()

        for image_path in image_paths:
            x = preprocess_image(image_path).unsqueeze(0).to(device)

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
