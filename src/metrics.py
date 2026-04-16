import matplotlib
matplotlib.use('Agg')

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

LABEL_MAP = {"real": 0, "fake": 1, "0": 0, "1": 1}


def load_predictions(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)

    required = {"path", "label", "fake_prob"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"predictions.csv is missing columns: {missing}")

    raw = df["label"]
    if raw.dtype == object:
        df["label"] = raw.str.strip().str.lower().map(LABEL_MAP)
        if df["label"].isna().any():
            bad = raw[df["label"].isna()].unique()
            sys.exit(f"Unrecognised label values: {bad}. Expected 0/1 or 'real'/'fake'.")
    else:
        df["label"] = raw.astype(int)

    return df["label"].to_numpy(), df["fake_prob"].to_numpy()


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Return (threshold, f1) that maximises F1 via precision_recall_curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve appends a final point with no matching threshold
    f1_scores = np.where(
        (precision[:-1] + recall[:-1]) > 0,
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path, auc: float) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — FF++ Deepfake Detection", fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/predictions.csv")
    ap.add_argument("--roc_out", default="outputs/roc_curve.png")
    ap.add_argument("--summary_out", default="outputs/metrics_summary.txt")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Override threshold (default: auto via max-F1)")
    args = ap.parse_args()

    y_true, y_prob = load_predictions(args.csv)

    n_total = len(y_true)
    n_real = int((y_true == 0).sum())
    n_fake = int((y_true == 1).sum())

    real_mean = float(y_prob[y_true == 0].mean()) if n_real else float("nan")
    fake_mean = float(y_prob[y_true == 1].mean()) if n_fake else float("nan")

    if len(np.unique(y_true)) < 2:
        sys.exit("predictions.csv contains only one class — cannot compute AUC.")

    auc = float(roc_auc_score(y_true, y_prob))

    if args.threshold is not None:
        threshold = args.threshold
        y_pred = (y_prob >= threshold).astype(int)
        f1 = float(f1_score(y_true, y_pred))
    else:
        threshold, _ = find_optimal_threshold(y_true, y_prob)
        y_pred = (y_prob >= threshold).astype(int)
        f1 = float(f1_score(y_true, y_pred))

    acc = float(accuracy_score(y_true, y_pred))

    auc_flag = "PASS" if auc >= 0.90 else "FAIL (target >= 0.90)"
    f1_flag  = "PASS" if f1  >= 0.85 else "FAIL (target >= 0.85)"

    lines = [
        "=" * 48,
        "  Deepfake Detection — Metrics Summary",
        "=" * 48,
        f"  Samples      : {n_total} total  ({n_real} real / {n_fake} fake)",
        f"  Score dist   : real mean={real_mean:.4f}  fake mean={fake_mean:.4f}",
        f"  Separation   : {fake_mean - real_mean:.4f}",
        "-" * 48,
        f"  AUC-ROC      : {auc:.4f}   [{auc_flag}]",
        f"  F1 Score     : {f1:.4f}   [{f1_flag}]",
        f"  Accuracy     : {acc:.4f}",
        f"  Threshold    : {threshold:.4f}  (max-F1 via PR curve)",
        "=" * 48,
    ]

    for line in lines:
        print(line)

    roc_path = Path(args.roc_out)
    roc_path.parent.mkdir(parents=True, exist_ok=True)
    plot_roc(y_true, y_prob, roc_path, auc)
    print(f"\n  ROC curve saved  -> {roc_path}")

    summary_path = Path(args.summary_out)
    write_summary(summary_path, lines)
    print(f"  Summary saved    -> {summary_path}")


if __name__ == "__main__":
    main()
