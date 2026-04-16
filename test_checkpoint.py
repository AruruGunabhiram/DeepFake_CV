import os
import sys
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")

if SRC not in sys.path:
    sys.path.insert(0, SRC)

from xception_ffpp import Xception, BACKBONE_CONFIG, extract_backbone_state_dict

def main():
    ckpt_path = os.path.join(ROOT, "weights", "xception_best.pth")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = extract_backbone_state_dict(ckpt)

    model = Xception(BACKBONE_CONFIG)

    missing, unexpected = model.load_state_dict(state_dict, strict=True)

    print("Checkpoint loaded successfully")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

if __name__ == "__main__":
    main()