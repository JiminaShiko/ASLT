"""Step 6 - export the trained number MLP to ONNX, same code as the letter app.

Usage (from Model/numberModel):
    python src/export.py --profile numbers
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config  # noqa: E402  (this model's config)

sys.modules["config"] = config

SHARED = config.SHARED_SRC / "export.py"
if not SHARED.is_file():
    raise SystemExit(f"shared exporter missing: {SHARED}\n"
                     "Model/asl_landmark_app/src must be present next to numberModel/.")

if __name__ == "__main__":
    runpy.run_path(str(SHARED), run_name="__main__")
