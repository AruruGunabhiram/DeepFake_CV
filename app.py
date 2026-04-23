"""
Deepfake Detection Demo — Gradio UI (compatible with Gradio 6.x)
Usage: python app.py [--ckpt weights/xception_best.pth]
"""

import argparse
import io
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC))

from xception_ffpp import (
    BACKBONE_CONFIG,
    IMAGE_SIZE,
    MEAN,
    STD,
    Xception,
    build_transform,
    collect_image_paths,
    extract_backbone_state_dict,
    load_image_tensor,
    preprocess_image,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_frames(video_path: Path, out_dir: Path, max_frames: int) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found — install it and add to PATH")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps=1,select='lt(n\\,{max_frames})'",
        "-vsync", "vfr", "-q:v", "2",
        str(out_dir / "frame_%04d.jpg"),
        "-loglevel", "error", "-y",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr}")


def _gradcam(model, tensor, class_idx=1):
    model.zero_grad(set_to_none=True)
    features = model.features(tensor)
    features.retain_grad()
    logits = model.classifier(features)
    torch.softmax(logits, dim=1)[:, class_idx].backward()
    grads   = features.grad[0]
    fmap    = features.detach()[0]
    weights = grads.mean(dim=(1, 2))
    cam     = torch.relu(torch.sum(weights[:, None, None] * fmap, dim=0))
    cam    -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam.cpu().numpy()


def _overlay(image_bgr, cam):
    h, w  = image_bgr.shape[:2]
    heat  = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    heat  = np.uint8(255 * heat)
    heat  = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    out   = cv2.addWeighted(image_bgr, 0.55, heat, 0.45, 0)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _score_plot(scores: list, video_name: str):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ts     = list(range(len(scores)))
    mean_s = sum(scores) / len(scores) if scores else 0

    ax.plot(ts, scores, color="#3b82f6", lw=1.8, marker="o", markersize=4,
            label="fake prob / frame")
    ax.axhline(mean_s, color="#ef4444", lw=1.5, ls="--",
               label=f"mean = {mean_s:.3f}")
    ax.axhline(0.5, color="#6b7280", lw=1.0, ls=":", label="threshold 0.5")
    ax.fill_between(ts, scores, 0.5,
                    where=[s > 0.5 for s in scores],
                    alpha=0.15, color="#ef4444")
    ax.set_xlim(-0.5, max(len(scores) - 0.5, 0.5))
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Second", fontsize=10)
    ax.set_ylabel("Fake probability", fontsize=10)
    ax.set_title(f"Frame-by-frame deepfake score  --  {video_name}", fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def _resolve_video_path(video_file):
    """Handle Gradio 4/5 (plain string) and Gradio 6 (nested dict) video input."""
    if video_file is None:
        return None
    if isinstance(video_file, (str, Path)):
        return Path(video_file)
    if isinstance(video_file, dict):
        for key in ("video", "name", "path"):
            val = video_file.get(key)
            if val is None:
                continue
            if isinstance(val, str):
                return Path(val)
            if isinstance(val, dict):
                for inner_key in ("path", "name"):
                    inner = val.get(inner_key)
                    if inner:
                        return Path(inner)
    return None


# ---------------------------------------------------------------------------
# Main inference function
# ---------------------------------------------------------------------------

def analyse_video(video_file, ckpt_path: str, max_frames: int = 40):
    try:
        return _run(video_file, ckpt_path, int(max_frames))
    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        err_html = (
            f"<div style='color:#ef4444;font-family:monospace;white-space:pre-wrap'>"
            f"<b>Error:</b> {e}\n\n{tb}</div>"
        )
        return err_html, None, [], f"Error: {e}\n\n{tb}"


def _run(video_file, ckpt_path: str, max_frames: int):
    video_path = _resolve_video_path(video_file)
    if video_path is None or not video_path.exists():
        raise FileNotFoundError(
            f"Could not resolve video path.\n"
            f"Received: {video_file!r}\n"
            f"Resolved: {video_path}"
        )

    ckpt = Path(ckpt_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = Xception(BACKBONE_CONFIG)
    raw   = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = extract_backbone_state_dict(raw)
    model.load_state_dict(state, strict=True)
    model.eval()

    with tempfile.TemporaryDirectory(prefix="deepfake_demo_") as tmp:
        tmp_dir = Path(tmp)
        _extract_frames(video_path, tmp_dir, max_frames=max_frames)
        frame_paths = collect_image_paths(tmp_dir)
        if not frame_paths:
            raise RuntimeError("ffmpeg extracted no frames — check the video file.")

        scores = []
        for p in frame_paths:
            x = preprocess_image(p, size=IMAGE_SIZE, mean=MEAN, std=STD).unsqueeze(0)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, 1].item()
            scores.append(prob)

        plot_img = _score_plot(scores, video_path.name)

        transform    = build_transform()
        ranked       = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        gradcam_imgs = []
        for idx in ranked[:6]:
            p = frame_paths[idx]
            image_bgr, tensor = load_image_tensor(p, transform)
            cam     = _gradcam(model, tensor, class_idx=1)
            overlay = _overlay(image_bgr, cam)
            bgr     = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            label   = f"t={idx}s  score={scores[idx]:.3f}"
            cv2.putText(bgr, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 1, cv2.LINE_AA)
            gradcam_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    mean_score  = sum(scores) / len(scores)
    fake_frames = sum(1 for s in scores if s > 0.5)
    fake_pct    = 100 * fake_frames / len(scores)

    if mean_score >= 0.70:
        verdict, color, emoji = "LIKELY DEEPFAKE", "#ef4444", "&#9888;"
    elif mean_score >= 0.50:
        verdict, color, emoji = "POSSIBLY FAKE",  "#f97316", "&#9888;"
    else:
        verdict, color, emoji = "LIKELY REAL",    "#22c55e", "&#10003;"

    verdict_html = f"""
    <div style="font-family:monospace;padding:18px;border-radius:8px;
                background:#111827;border:2px solid {color};text-align:center;">
      <div style="font-size:2rem;color:{color};font-weight:800;letter-spacing:.05em;">
        {emoji} {verdict}
      </div>
      <div style="color:#d1d5db;margin-top:8px;font-size:1rem;">
        mean fake prob: <b style="color:{color}">{mean_score:.3f}</b>
        &nbsp;|&nbsp;
        frames flagged: <b style="color:{color}">{fake_frames}/{len(scores)} ({fake_pct:.0f}%)</b>
      </div>
    </div>"""

    details = (
        f"Video        : {video_path.name}\n"
        f"Frames       : {len(scores)}\n"
        f"Mean fake p  : {mean_score:.4f}\n"
        f"Flagged      : {fake_frames}/{len(scores)} ({fake_pct:.1f}%)\n"
        f"Verdict      : {verdict}"
    )

    return verdict_html, plot_img, gradcam_imgs, details


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui(default_ckpt: str):
    with gr.Blocks(
        title="Deepfake Detection Demo",
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
        ),
        css=".gradio-container { max-width: 980px !important; }",
    ) as demo:
        gr.Markdown(
            "# Deepfake Detection\n"
            "**XceptionNet pretrained on FaceForensics++** -- upload a video, get a verdict.  \n"
            "Frame-level inference (1 fps) + GradCAM heatmaps on the most suspicious frames."
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(label="Input video", height=260)
                ckpt_box    = gr.Textbox(
                    value=default_ckpt,
                    label="Checkpoint path",
                    placeholder="weights/xception_best.pth",
                )
                max_frames  = gr.Slider(10, 60, value=40, step=5,
                                        label="Max frames to analyse")
                run_btn     = gr.Button("Analyse video", variant="primary")

            with gr.Column(scale=2):
                verdict_out = gr.HTML(label="Verdict")
                details_out = gr.Textbox(label="Summary", lines=5, interactive=False)

        plot_out = gr.Image(label="Frame-by-frame fake probability", type="numpy")

        gr.Markdown("### GradCAM heatmaps (top suspicious frames)")
        gradcam_out = gr.Gallery(label="", columns=3, height=340)

        run_btn.click(
            fn=analyse_video,
            inputs=[video_input, ckpt_box, max_frames],
            outputs=[verdict_out, plot_out, gradcam_out, details_out],
        )

    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",  default=str(ROOT / "weights" / "xception_best.pth"))
    ap.add_argument("--port",  type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    demo = build_ui(default_ckpt=args.ckpt)
    demo.launch(server_port=args.port, share=args.share, inbrowser=True)