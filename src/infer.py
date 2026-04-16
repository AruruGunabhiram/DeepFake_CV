import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Use the custom DeepfakeBench Xception class — weights were trained with this
# architecture (256x256 input, last_linear head), not timm's variant.
sys.path.insert(0, str(Path(__file__).parent))
from xception_ffpp import (
    BACKBONE_CONFIG,
    IMAGE_SIZE,
    MEAN,
    STD,
    Xception,
    collect_image_paths,
    extract_backbone_state_dict,
    preprocess_image,
)


def load_checkpoint(ckpt_path: str, model: torch.nn.Module) -> str:
    total = len(model.state_dict())
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = extract_backbone_state_dict(ckpt)

    missing, unexpected = model.load_state_dict(state, strict=False)
    matched = total - len(missing)
    print(f"[checkpoint] matched {matched}/{total} keys ({len(missing)/total:.1%} missing)")
    if missing:
        print(f"[checkpoint] missing ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"[checkpoint] unexpected ({len(unexpected)}): {unexpected[:5]}")

    if len(missing) / total > 0.50:
        print("[checkpoint] WARNING: >50% keys missing — weights will not produce meaningful scores")

    return ckpt_path


def run_inference(model: torch.nn.Module, paths: list[Path], label: int) -> list[dict]:
    rows = []
    for i, p in enumerate(paths, 1):
        x = preprocess_image(p, size=IMAGE_SIZE, mean=MEAN, std=STD).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            fake_prob = F.softmax(logits, dim=1)[0, 1].item()
        rows.append({"path": str(p), "label": label, "fake_prob": round(fake_prob, 6)})
        if i % 50 == 0:
            print(f"  processed {i}/{len(paths)}")
    return rows


def collect_images(directory: Path) -> list[Path]:
    return collect_image_paths(directory)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/xception_best.pth")
    ap.add_argument("--real_dir", default="data/real")
    ap.add_argument("--fake_dir", default="data/fake")
    ap.add_argument("--out_csv", default="outputs/predictions.csv")
    args = ap.parse_args()

    model = Xception(BACKBONE_CONFIG)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        sys.exit(f"[checkpoint] {ckpt_path} not found — provide a valid --ckpt path")

    source = load_checkpoint(str(ckpt_path), model)
    print(f"[model] weights: {source}  |  input size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    model.eval()

    real_dir, fake_dir = Path(args.real_dir), Path(args.fake_dir)
    real_paths = collect_images(real_dir) if real_dir.exists() else []
    fake_paths = collect_images(fake_dir) if fake_dir.exists() else []

    if not real_paths and not fake_paths:
        sys.exit(f"No images found in {real_dir} or {fake_dir}")

    print(f"[data] real: {len(real_paths)} images | fake: {len(fake_paths)} images")

    rows = []
    if real_paths:
        print("[infer] processing real frames...")
        rows.extend(run_inference(model, real_paths, label=0))
    if fake_paths:
        print("[infer] processing fake frames...")
        rows.extend(run_inference(model, fake_paths, label=1))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "fake_prob"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[output] saved {len(rows)} rows to {out_path}")

    real_rows = [r for r in rows if r["label"] == 0]
    fake_rows = [r for r in rows if r["label"] == 1]
    if real_rows:
        real_mean = sum(r["fake_prob"] for r in real_rows) / len(real_rows)
        print(f"[scores] real  mean fake_prob: {real_mean:.4f}  (want: ~0.0)")
    if fake_rows:
        fake_mean = sum(r["fake_prob"] for r in fake_rows) / len(fake_rows)
        print(f"[scores] fake  mean fake_prob: {fake_mean:.4f}  (want: ~1.0)")
    if real_rows and fake_rows:
        gap = fake_mean - real_mean
        flag = "(good separation)" if gap > 0.3 else "(POOR — check weights/preprocessing)"
        print(f"[scores] separation gap: {gap:.4f}  {flag}")


if __name__ == "__main__":
    main()
