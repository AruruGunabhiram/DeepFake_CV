import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import torch
from networks.xception import Xception

ckpt_path = os.path.join(ROOT, "weights", "xception_best.pth")

model = Xception(num_classes=2)
state = torch.load(ckpt_path, map_location="cpu")

print("Checkpoint type:", type(state))

if isinstance(state, dict):
    print("Top-level keys:", list(state.keys())[:20])

    if "state_dict" in state:
        state = state["state_dict"]
        print("Using nested key: state_dict")
    elif "model" in state:
        state = state["model"]
        print("Using nested key: model")

if isinstance(state, dict):
    cleaned = {}
    for k, v in state.items():
        cleaned[k.replace("module.", "")] = v
    state = cleaned

missing, unexpected = model.load_state_dict(state, strict=False)

print("\nMissing keys:", missing[:20])
print("Unexpected keys:", unexpected[:20])
print("\nCheckpoint load test completed.")