import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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

CKPT_IN  = "weights/xception_best.pth"
CKPT_OUT = "weights/xception_finetuned.pth"
REAL_DIR = "data/real"
FAKE_DIR = "data/fake"

EPOCHS     = 20
BATCH_SIZE = 8
LR_HEAD    = 1e-3   # last_linear — learns fast
LR_BLOCKS  = 1e-5   # last 3 Xception blocks — adapts slowly
VAL_FRAC   = 0.20
SEED       = 42

# Backbone layers to unfreeze (closest to the output = most task-specific features)
UNFREEZE_LAYERS = {"block10", "block11", "block12", "conv3", "conv4", "bn3", "bn4", "last_linear"}


class FrameDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        x = preprocess_image(path, size=IMAGE_SIZE, mean=MEAN, std=STD)
        return x, label


def build_splits(real_dir: str, fake_dir: str, val_frac: float, seed: int):
    real_paths = [(p, 0) for p in collect_image_paths(Path(real_dir))]
    fake_paths = [(p, 1) for p in collect_image_paths(Path(fake_dir))]
    all_items = real_paths + fake_paths

    rng = random.Random(seed)
    rng.shuffle(all_items)

    n_val = max(1, int(len(all_items) * val_frac))
    val_items   = all_items[:n_val]
    train_items = all_items[n_val:]
    return train_items, val_items


def class_weights(items: list[tuple[Path, int]]) -> torch.Tensor:
    n = len(items)
    n_real = sum(1 for _, lbl in items if lbl == 0)
    n_fake = n - n_real
    # weight[c] = N / (n_classes * n_c)
    w_real = n / (2 * n_real) if n_real else 1.0
    w_fake = n / (2 * n_fake) if n_fake else 1.0
    return torch.tensor([w_real, w_fake], dtype=torch.float32)


def configure_param_groups(model: Xception) -> list[dict]:
    """Freeze early backbone; return two param groups with differential LRs."""
    head_params   = []
    block_params  = []

    for name, param in model.named_parameters():
        top = name.split(".")[0]
        if top == "last_linear":
            param.requires_grad = True
            head_params.append(param)
        elif top in UNFREEZE_LAYERS:
            param.requires_grad = True
            block_params.append(param)
        else:
            param.requires_grad = False

    frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[freeze] frozen={frozen:,}  trainable={trainable:,} "
          f"(head lr={LR_HEAD}, blocks lr={LR_BLOCKS})")

    return [
        {"params": head_params,  "lr": LR_HEAD},
        {"params": block_params, "lr": LR_BLOCKS},
    ]


def run_epoch(
    model: Xception,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)

    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(1) == y).sum().item()
            n          += len(y)

    return total_loss / n, correct / n


def main() -> None:
    device = torch.device("cpu")

    # Load model
    model = Xception(BACKBONE_CONFIG)
    ckpt  = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
    state = extract_backbone_state_dict(ckpt)
    model.load_state_dict(state, strict=True)
    model.to(device)
    print(f"[model] loaded {CKPT_IN} — all 283 keys matched")

    param_groups = configure_param_groups(model)

    # Data
    train_items, val_items = build_splits(REAL_DIR, FAKE_DIR, VAL_FRAC, SEED)
    print(f"[data] train={len(train_items)}  val={len(val_items)}")

    train_ds = FrameDataset(train_items)
    val_ds   = FrameDataset(val_items)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    weights   = class_weights(train_items).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    best_val_loss = float("inf")
    print(f"\n{'Epoch':>5}  {'train_loss':>10}  {'val_loss':>8}  {'val_acc':>7}")
    print("-" * 40)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, _       = run_epoch(model, train_dl, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_dl,   criterion, None,      device)

        marker = " *" if val_loss < best_val_loss else ""
        print(f"{epoch:>5}  {tr_loss:>10.4f}  {val_loss:>8.4f}  {val_acc:>6.1%}{marker}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CKPT_OUT)

    print(f"\n[done] best val_loss={best_val_loss:.4f} — saved to {CKPT_OUT}")


if __name__ == "__main__":
    main()
