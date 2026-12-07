"""The AI models behind the admin "AI Accuracy & Logs" page.

One entry per shipped model. This is the single place that knows a model's
display name, database key and weights, so the API, translation log and loaders
cannot drift apart. Runtime prediction records link to the normalized
``ai_models`` table; model version history is not stored.

Stored log rows keep ``translations.mode`` as the translation direction
(``sign_to_text`` / ``text_to_sign``), which other admin pages already rely on.
Which model produced a prediction is therefore read from
``(mode, input_type)`` - see ``model_for``.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "Model"

# One shared threshold for the whole product. Stored confidences are 0-100,
# models speak 0-1; use the helpers below instead of comparing by hand.
LOW_CONFIDENCE_THRESHOLD = 0.75

MODELS: tuple[dict, ...] = (
    {
        "model_key": "alphabet",
        "display_name": "ASL letters (landmark)",
        "input_type": "landmark",
        "mode": "sign_to_text",
        # asl_landmark_app/src/config.py: model_path("all") -> models/asl_all.pt
        "model_path": MODEL_DIR / "asl_landmark_app" / "models" / "asl_all.pt",
        # Rows this model wrote: photo uploads and the webcam session.
        "logged_input_types": ("photo", "webcam"),
    },
    {
        "model_key": "number",
        "display_name": "ASL numbers (landmark)",
        "input_type": "landmark",
        "mode": "sign_to_text",
        "model_path": MODEL_DIR / "numberModel" / "models" / "asl_numbers.pt",
        "meta_path": MODEL_DIR / "numberModel" / "models" / "asl_numbers.meta.json",
        # Live number sessions use "numbers"; static number uploads use a
        # distinct type so they cannot be mistaken for the letter photo model.
        "logged_input_types": ("numbers", "photo_numbers"),
    },
    {
        "model_key": "word",
        "display_name": "ASL words (video)",
        "input_type": "video",
        "mode": "sign_to_text",
        "model_path": MODEL_DIR / "videoModel" / "models" / "words_core20.pt",
        "logged_input_types": ("words",),
    },
)

MODELS_BY_KEY: dict[str, dict] = {model["model_key"]: model for model in MODELS}

def model_for(mode: str | None, input_type: str | None) -> dict | None:
    """The registry entry that produced a stored prediction, or None."""
    mode = (mode or "").strip().lower()
    input_type = (input_type or "").strip().lower()
    if not input_type:
        return None
    for model in MODELS:
        if mode == model["mode"] and input_type in model["logged_input_types"]:
            return model
    return None


def get_model(model_key: str | None) -> dict | None:
    return MODELS_BY_KEY.get((model_key or "").strip().lower())


def normalize_confidence(value) -> float | None:
    """Any stored confidence -> 0-1, or None. Accepts both 0-1 and 0-100 rows."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 1.0:
        number /= 100.0
    return round(min(1.0, max(0.0, number)), 4)


def confidence_percent(value) -> float | None:
    """Any stored confidence -> 0-100 for display."""
    ratio = normalize_confidence(value)
    return None if ratio is None else round(ratio * 100.0, 2)


def is_low_confidence(value) -> bool:
    ratio = normalize_confidence(value)
    return ratio is not None and ratio < LOW_CONFIDENCE_THRESHOLD
