"""Step 4 - train the number MLP with the shared trainer.

Model/asl_landmark_app/src/train.py is generic over `config`: labels, paths,
cache and report destination all come from there. This file preloads this
model's config as `config` and runs that trainer unchanged, so the numbers
model gets the same augmentation, the same leave-one-dataset-out reporting and
the same leakage checks rather than a second, weaker implementation.

Usage (from Model/numberModel):
    python src/train.py --profile numbers
    python src/train.py --profile numbers --epochs 120
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config  # noqa: E402  (this model's config)

sys.modules["config"] = config

SHARED = config.SHARED_SRC / "train.py"
if not SHARED.is_file():
    raise SystemExit(f"shared trainer missing: {SHARED}\n"
                     "Model/asl_landmark_app/src must be present next to numberModel/.")

if __name__ == "__main__":
    runpy.run_path(str(SHARED), run_name="__main__")
