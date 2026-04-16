# Deepfake Detection — CV Course Project
**Student:** Gunabhiram Aruru | CSCI 5722 | CU Boulder | Prof. Tom Yeh

## Project Scope
Visual frame-level deepfake detection only. No audio, no multimodal components.

## Dataset
FaceForensics++ (FF++) subset, c40 compression:

| Split | Videos | Frames |
|-------|--------|--------|
| Real (YouTube) | 10 | ~141 |
| Fake — Deepfakes | 10 | ~139 |
| Fake — FaceSwap | 10 | ~140 |
| **Total** | **30** | **~420** |

Frames are extracted at 1 fps with a hard cap of 15 frames per video via ffmpeg.

## Model
- Architecture: XceptionNet (256×256 input, mean/std 0.5 normalisation)
- Weights: `weights/xception_best.pth` from DeepfakeBench pretrained suite
- Inference: CPU only, no fine-tuning

## Results
Evaluated on the 420-frame FF++ subset described above.

| Threshold | Accuracy | F1 | AUC-ROC |
|-----------|----------|----|---------|
| 0.50 (fixed) | 0.7452 | 0.7747 | 0.9026 |
| 0.0925 (max-F1) | 0.8429 | 0.8866 | 0.9026 |

Threshold was selected on the same corpus used for evaluation — these numbers should
be treated as in-sample estimates, not generalisation results.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python==4.13.0.92 numpy==2.4.3 pandas==3.0.2 scikit-learn==1.8.0 matplotlib==3.10.8
brew install ffmpeg   # macOS — or: sudo apt install ffmpeg
```

## Reproduce End-to-End

**1. Extract frames from FF++ source videos:**
```bash
python src/extract_frames.py --clean
```

**2. Run inference and save per-frame scores:**
```bash
python src/infer.py \
    --ckpt weights/xception_best.pth \
    --real_dir data/real \
    --fake_dir data/fake \
    --out_csv outputs/predictions.csv
```

**3. Compute metrics and plot ROC curve:**
```bash
python src/metrics.py \
    --csv outputs/predictions.csv \
    --roc_out outputs/roc_curve.png \
    --summary_out outputs/metrics_summary.txt
```

**4. Generate GradCAM heatmaps for top-scoring fake frames:**
```bash
python src/gradcam_gen.py \
    --ckpt weights/xception_best.pth \
    --frames_dir data/fake \
    --out_dir outputs/gradcam
```

## Limitations
- Small sample: 30 source videos, ~420 frames. Performance estimates have high variance.
- No held-out test set: threshold selection and evaluation share the same corpus.
- Single dataset: no cross-dataset evaluation (Celeb-DF v2 not yet run).
- Two manipulation types only: results may not transfer to Face2Face, NeuralTextures, or
  high-quality generation methods.

## Not Implemented / Future Work
- Cross-dataset generalisation (Celeb-DF v2 evaluation)
- Larger FF++ subset with disjoint calibration and test splits
- Video-level score aggregation (temporal pooling across frames)
