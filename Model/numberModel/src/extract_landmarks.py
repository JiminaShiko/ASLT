"""Step 2 - every number image -> 21x3 landmarks, cached in this folder's cache/.

The extractor itself is Model/asl_landmark_app/src/extract_landmarks.py, which
is generic over `config` and over download_data.iter_letter_images. This file
registers the number versions of both in sys.modules and then runs that file
unchanged, so a fix to the detection ladder or the retry policy reaches both
models instead of living in two copies that can drift.

Usage (from Model/numberModel):
    python src/extract_landmarks.py
    python src/extract_landmarks.py --force
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config          # noqa: E402  (this model's config)
import download_data   # noqa: E402  (this model's digit-aware walker)

# The shared modules do `import config` / `from download_data import ...`; a
# preloaded sys.modules entry wins over their own sys.path insert.
sys.modules["config"] = config
sys.modules["download_data"] = download_data

SHARED = config.SHARED_SRC / "extract_landmarks.py"
if not SHARED.is_file():
    raise SystemExit(f"shared extractor missing: {SHARED}\n"
                     "Model/asl_landmark_app/src must be present next to numberModel/.")

if __name__ == "__main__":
    runpy.run_path(str(SHARED), run_name="__main__")
