import matplotlib
matplotlib.use('Agg')

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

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

DEFAULT_CKPT = "weights/xception_best.pth"
PLOT_OUT     = "outputs/video_scores.png"


def extract_frames(video_path: Path, out_dir: Path) -> None:
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found — install it and make sure it is on PATH")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", "fps=1",
        "-q:v", "2",
        str(out_dir / "frame_%04d.jpg"),
        "-loglevel", "error", "-y",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{result.stderr}")


def load_model(ckpt_path: str) -> Xception:
    model = Xception(BACKBONE_CONFIG)
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = extract_backbone_state_dict(ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def score_frames(model: Xception, frame_paths: list[Path]) -> list[float]:
    scores = []
    for p in frame_paths:
        x = preprocess_image(p, size=IMAGE_SIZE, mean=MEAN, std=STD).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            prob = F.softmax(logits, dim=1)[0, 1].item()
        scores.append(prob)
    return scores


def plot_scores(scores: list[float], video_name: str, out_path: Path) -> None:
    timestamps = list(range(len(scores)))
    mean_score = sum(scores) / len(scores)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(timestamps, scores, color="#2563eb", lw=1.5, marker="o",
            markersize=4, label="fake_prob per frame")
    ax.axhline(mean_score, color="#dc2626", lw=1.5, linestyle="--",
               label=f"mean = {mean_score:.3f}")
    ax.axhline(0.5, color="#6b7280", lw=1.0, linestyle=":", label="threshold 0.5")
    ax.fill_between(timestamps, scores, 0.5,
                    where=[s > 0.5 for s in scores],
                    alpha=0.15, color="#dc2626", label="above threshold")
    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Fake probability", fontsize=11)
    ax.set_title(f"Deepfake score over time — {video_name}", fontsize=12)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--plot_out", default=PLOT_OUT)
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"Video not found: {video_path}")
    if not Path(args.ckpt).exists():
        sys.exit(f"Checkpoint not found: {args.ckpt}")

    print(f"[video]  {video_path.name}")
    print(f"[model]  {args.ckpt}")

    model = load_model(args.ckpt)

    with tempfile.TemporaryDirectory(prefix="deepfake_frames_") as tmp:
        tmp_dir = Path(tmp)
        print("[extract] extracting 1 fps frames with ffmpeg...")
        extract_frames(video_path, tmp_dir)

        frame_paths = collect_image_paths(tmp_dir)
        if not frame_paths:
            sys.exit("ffmpeg produced no frames — check the video file")
        print(f"[extract] {len(frame_paths)} frames extracted")

        print("\n[infer]  frame-by-frame scores:")
        print(f"  {'sec':>4}  {'fake_prob':>9}  bar")
        scores = []
        for i, score in enumerate(score_frames(model, frame_paths)):
            scores.append(score)
            bar = "#" * int(score * 20)
            flag = " <-- FAKE" if score > 0.5 else ""
            print(f"  {i:>4}s  {score:>9.4f}  {bar}{flag}")

    mean_score = sum(scores) / len(scores)
    verdict = (
        f"LIKELY DEEPFAKE (score: {mean_score:.3f})"
        if mean_score > 0.5
        else f"LIKELY REAL    (score: {mean_score:.3f})"
    )

    print(f"\n{'='*44}")
    print(f"  Frames analysed : {len(scores)}")
    print(f"  Mean fake_prob  : {mean_score:.4f}")
    print(f"  Verdict         : {verdict}")
    print(f"{'='*44}")

    plot_out = Path(args.plot_out)
    plot_scores(scores, video_path.name, plot_out)
    print(f"\n[plot]   saved to {plot_out}")


if __name__ == "__main__":
    main()
