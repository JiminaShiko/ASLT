"""Paths and label definitions for the ASL number model (0-9).

This model owns its cache, weights and reports, but not its own feature code:
the landmark normalisation, extraction, training and export live once, in
Model/asl_landmark_app/src. The three step scripts here preload this module as
`config` and then run the shared implementation, so the two models cannot
drift apart (see src/extract_landmarks.py and the note at the top of it).

Everything in this file exists because the shared code reads it by name.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # numberModel/
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
KAGGLEHUB_CACHE_DIR = ROOT / "datasets" / "kagglehub"
# Keep downloads inside the project, never a machine-global Kaggle cache.
os.environ["KAGGLEHUB_CACHE"] = str(KAGGLEHUB_CACHE_DIR)

# Where the shared, model-agnostic pipeline lives.
SHARED_SRC = ROOT.parent / "asl_landmark_app" / "src"

LANDMARKS_PARQUET = CACHE_DIR / "landmarks.parquet"
# Cache version; the loader refuses a cache written by a different extractor.
CACHE_VERSION = 3
EXTRACT_META_JSON = CACHE_DIR / "extract_meta.json"
DATASET_INDEX_PARQUET = CACHE_DIR / "dataset_index.parquet"
REPORT_MD = ROOT / "REPORT.md"

# One shipped profile, exactly like the letter app: one set of weights.
PROFILES: dict[str, dict] = {
    "numbers": {
        "prefix": "asl_numbers",
        "style_weight": 1.0,
        "drop_cells": False,
        "also_drop": "",
        "note": "every dataset and signer weighted equally",
    },
}
PROFILE_DEFAULT = os.environ.get("ASL_NUMBER_PROFILE", "numbers")


def profile(name: str | None = None) -> str:
    """Validate a profile name; falls back to PROFILE_DEFAULT."""
    name = name or PROFILE_DEFAULT
    if name not in PROFILES:
        raise SystemExit(
            f"unknown --profile {name!r}; choose from "
            f"{', '.join(sorted(PROFILES))}")
    return name


def _prefix(name: str | None = None) -> str:
    return PROFILES[profile(name)]["prefix"]


def model_path(name: str | None = None, must_exist: bool = False):
    p = MODELS_DIR / f"{_prefix(name)}.pt"
    if must_exist and not p.is_file():
        raise SystemExit(
            f"{p.name} is not trained yet. Build it with:\n"
            f"  python src/train.py --profile {profile(name)}\n"
            f"  python src/export.py --profile {profile(name)}\n"
            f"Available: {', '.join(sorted(x.name for x in MODELS_DIR.glob('*.pt'))) or 'none'}")
    return p


def onnx_path(name: str | None = None):
    return MODELS_DIR / f"{_prefix(name)}.onnx"


def meta_path(name: str | None = None):
    return MODELS_DIR / f"{_prefix(name)}.meta.json"


def profile_report(name: str | None = None):
    """Where a profile run writes its report; never REPORT.md (hand-written)."""
    return REPORTS_DIR / f"report_{profile(name)}.md"


# The shared trainer's own report writer is written around the 24-letter
# alphabet (it names K, M/N/P, its round-1 history). The numbers model supplies
# its own writer instead; imported lazily so `extract_landmarks.py`, which also
# loads this config, does not pay for pandas and matplotlib.
def write_report(*args, **kwargs):
    from report import write_report as _numbers_report

    return _numbers_report(*args, **kwargs)


WRITE_REPORT = write_report
# There was never a "round 1" for the digits, so the trainer must not print or
# store a round-1 comparison it cannot justify.
REPORT_ROUND1 = False


# MediaPipe hand model from Google's official storage bucket. The letter app
# usually already has it, and the downloader copies that copy instead of
# fetching 7 MB twice.
HAND_MODEL_NAME = "hand_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / HAND_MODEL_NAME
LETTER_APP_HAND_MODEL = ROOT.parent / "asl_landmark_app" / "models" / HAND_MODEL_NAME
HAND_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
]

# The model predicts only the public ASL digit classes, 0 through 9.
ALL_NUMBERS = [str(i) for i in range(10)]
LABELS = list(ALL_NUMBERS)
LABEL_SET = set(LABELS)
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}
INDEX_TO_LABEL = {i: label for label, i in LABEL_TO_INDEX.items()}

# Folders we must never treat as a number. `unknown` is real data (1500 frames
# of non-number gestures in the primary set) kept out of the class list: the
# numbers model types a digit or nothing, it has no OTHER class.
IGNORED_LABELS = {"unknown", "unknown_none", "space", "background", "nothing",
                  "del", "blank", "none", "letters"}
# Numbers are handshapes, not strokes, so there is no motion-only class here.
# Kept as an attribute because the shared code expects it to exist.
MOTION_LETTERS: set[str] = set()

# Holdouts smaller than this are reported but flagged, not used as a headline.
# The whole number corpus is ~15k images, so this is not the letter app's 2000.
HOLDOUT_MIN_FOR_HEADLINE = 500

NUM_HANDS = 1
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5

# NumberScore's low-resolution crops benefit from larger and contrast retries.
EXTRACT_MIN_SIDE = 640
EXTRACT_PAD_FRAC = 0.20
EXTRACT_CLAHE_RETRY = True
EXTRACT_CLAHE_CLIP_LIMIT = 2.0

WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
SCALE_EPS = 1e-6
CANONICAL_HANDEDNESS = "Right"
FINGERTIPS = [4, 8, 12, 16, 20]
FINGER_CHAINS = [
    (1, 2, 3, 4),      # thumb
    (5, 6, 7, 8),      # index
    (9, 10, 11, 12),   # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
]

# Feature code is imported from the shared pipeline rather than copied, so a
# feature change in the letter model reaches this one too.
if str(SHARED_SRC) not in sys.path:
    sys.path.append(str(SHARED_SRC))        # append: our config/download_data win
import normalize as _nz  # noqa: E402

FEATURE_BLOCKS = _nz.FEATURE_BLOCKS


def feature_dim() -> int:
    """Computed from normalize itself, so the two cannot disagree."""
    import numpy as np

    return int(_nz.features_from_normalized_batch(np.zeros((1, 21, 3))).shape[1])


# Where images live, how folders map to labels, and how they group into
# sessions. Key names (`letter_from`, `letter_folder`) are the shared
# extractor's vocabulary; here "letter" means "number label".
DATASETS = [
    {
        "id": "numberscore",
        "kind": "kaggle",
        "ref": "muhammadkhalid/sign-language-for-numbers",
        "role": "primary",
        "license": "CC0 - Public Domain",
        "why": (
            "11 balanced folders of 1500 images: 0-9 plus an `unknown` class of "
            "non-number gestures. One camera and one crop, so it is the volume "
            "the MLP learns from, not the accuracy claim."
        ),
        "roots": ["Sign Language for Numbers", ""],
        "letter_from": "top_folder",
        "session_from": "letter_folder",
    },
    {
        "id": "combined",
        "kind": "kaggle",
        "ref": "vignonantoine/combinedasldatasets",
        "role": "cross_dataset",
        "license": "ODbL (Database: Open Database, Contents: Database Contents)",
        "why": (
            "Real 400x400 photographs, ~95-120 per digit, shot on a different "
            "camera with a different background and crop from numberscore. Its "
            "26 letter folders are skipped by the label mapper."
        ),
        "roots": ["data", ""],
        "letter_from": "top_folder",
        "session_from": "letter_folder",
    },
    {
        "id": "deeppythonist",
        "kind": "kaggle",
        "ref": "deeppythonist/american-sign-language-dataset",
        "role": "holdout",
        "license": "MIT",
        "why": (
            "A genuinely separate train/test split (56 train + 14 test images "
            "per class, 36 classes). The only source here with an official "
            "held-out set and the clearest licence, so it is the holdout."
        ),
        "roots": ["ASL_Gestures_36_Classes", ""],
        "letter_from": "sub_folder",
        "session_from": "top_folder",
    },
    {
        "id": "kabilan03",
        "kind": "kaggle",
        "ref": "kabilan03/sign-language-dataset",
        "role": "cross_dataset",
        "license": "Unknown (no licence stated on the Kaggle page) - research use",
        "why": (
            "2062 images of 0-9 from 218 different students (Arda Mavi's set). "
            "100x100, low resolution, but many real signers - the closest thing "
            "to a signer-independent check for the digits."
        ),
        "roots": ["Sign Language Dataset", ""],
        "letter_from": "top_folder",
        "session_from": "letter_folder",
    },
]


META_DEFAULT = {
    "labels": LABELS,
    "normalization": {
        "origin_landmark": WRIST_INDEX,
        "scale_landmarks": [WRIST_INDEX, MIDDLE_MCP_INDEX],
        "scale_eps": SCALE_EPS,
        "canonical_handedness": CANONICAL_HANDEDNESS,
        "mirror_left_to_right": True,
    },
    "features": {
        "blocks": list(FEATURE_BLOCKS),
        "dim": feature_dim(),
        "coord_space": "2d_image_plane" if "xyz" not in FEATURE_BLOCKS else "3d",
        "fingertips": FINGERTIPS,
        "finger_chains": FINGER_CHAINS,
    },
    "mediapipe": {
        "num_hands": NUM_HANDS,
        "min_hand_detection_confidence": MIN_HAND_DETECTION_CONFIDENCE,
        "min_hand_presence_confidence": MIN_HAND_PRESENCE_CONFIDENCE,
        "running_mode_static": "vision.RunningMode.IMAGE",
        "running_mode_live": "vision.RunningMode.VIDEO",
        "api": "mediapipe.tasks.python.vision.HandLandmarker",
    },
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, CACHE_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
