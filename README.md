# Deepfake Detection — CV Course Project
**Student:** Gunabhiram Aruru | CSCI 5722 | CU Boulder | Prof. Tom Yeh

## What this is
Visual frame-level deepfake detection using pretrained XceptionNet evaluated on a
small FaceForensics++ subset. GradCAM heatmaps highlight which facial regions the
model flags as manipulated.

## Dataset
- **FaceForensics++ (FF++)**: 10 real YouTube videos + 20 fake videos across
  Deepfakes and FaceSwap manipulation methods (c40 compression). Downloaded via
  the official FF++ access script.
- **Subset used**: 10 real IDs, 2 fake methods, 15 frames/video cap.
  Total: 141 real + 279 fake frames.
- `data/faceforensics_benchmark_images/`: 1000 PNGs from the FF++ benchmark image
  set. Not used in the main pipeline -- kept for reference only.
- `data/celeb_df/`: Reserved for Celeb-DF v2 cross-dataset evaluation (not yet
  downloaded).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm grad-cam opencv-python scikit-learn matplotlib pandas tqdm Pillow
brew install ffmpeg   # or: sudo apt install ffmpeg
```

## Reproduce frame extraction
```bash
python src/extract_frames.py --clean
```

## Dependencies
Python 3.14, PyTorch 2.x (CPU), torchvision, timm, opencv-python, scikit-learn,
matplotlib, pandas, Pillow, grad-cam, ffmpeg 8.x
