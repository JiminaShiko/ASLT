"""Store completed translations so the admin AI log reflects real use.

Called from the translation endpoints after a result is produced. Logging is
best effort: a database problem must never break the learner's translation.

Confidence is stored on the 0-100 scale the admin page reads (models give 0-1).
Each completed translation also stores normalized prediction-item rows when
the model provides item-level outputs.
"""

from flask import current_app, session

from config.ai_models import confidence_percent, model_for
from config.database import get_db_connection

SIGN_TO_TEXT = "sign_to_text"
TEXT_TO_SIGN = "text_to_sign"
MAX_TEXT = 500


def _latency(value):
    if value is None:
        return None
    try:
        return max(0, min(3_600_000, int(value)))
    except (TypeError, ValueError):
        return None


def _source_type(mode, input_type, result_type):
    """Best-effort capture source; text-to-sign has no camera/media source."""
    mode = (mode or "").strip().lower()
    input_type = (input_type or "").strip().lower()
    result_type = (result_type or "").strip().lower()
    if mode != SIGN_TO_TEXT:
        return None
    if input_type == "webcam" or result_type == "live":
        return "webcam"
    if input_type in {"photo", "upload"} or result_type in {"photo", "video", "upload"}:
        return "upload"
    if result_type == "practice":
        return "practice"
    return None


def record_translation(mode, input_type, predicted_text=None, input_text=None,
                       confidence=None, result_type=None, latency_ms=None,
                       prediction_items=None):
    user_id = session.get("user_id")
    text = (predicted_text or "").strip()[:MAX_TEXT]
    if not user_id or not text:
        return
    model = model_for(mode, input_type)
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        model_id = None
        if model is not None:
            cursor.execute(
                "SELECT model_id FROM ai_models WHERE model_key = %s",
                (model["model_key"],),
            )
            model_row = cursor.fetchone()
            model_id = model_row[0] if model_row else None
        cursor.execute(
            "INSERT INTO translations (user_id, mode, input_type, input_text, "
            "predicted_text, result_type, confidence_score, model_id, "
            "latency_ms, source_type, created_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())",
            (
                user_id,
                mode,
                input_type,
                (input_text or "").strip()[:MAX_TEXT] or None,
                text,
                result_type,
                confidence_percent(confidence),
                model_id,
                _latency(latency_ms),
                _source_type(mode, input_type, result_type),
            ),
        )
        translation_id = cursor.lastrowid
        items = prediction_items
        if not isinstance(items, list) or not items:
            items = [{"label": text, "confidence": confidence}]
        for ordinal, item in enumerate(items[:500], start=1):
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or item.get("letter") or "").strip()[:100]
            if not label:
                continue
            item_confidence = confidence_percent(item.get("confidence"))
            cursor.execute(
                "INSERT INTO translation_prediction_items "
                "(translation_id,item_ordinal,predicted_label,confidence_score) "
                "VALUES (%s,%s,%s,%s)",
                (translation_id, ordinal, label, item_confidence),
            )
            item_id = cursor.lastrowid
            candidates = item.get("top") or item.get("candidates") or []
            for candidate_ordinal, candidate in enumerate(candidates[:3], start=1):
                if isinstance(candidate, dict):
                    candidate_label = str(candidate.get("label") or candidate.get("candidate_label") or candidate.get("text") or "").strip()[:100]
                    candidate_confidence = confidence_percent(candidate.get("confidence"))
                elif isinstance(candidate, (list, tuple)) and len(candidate) >= 2:
                    candidate_label = str(candidate[0]).strip()[:100]
                    candidate_confidence = confidence_percent(candidate[1])
                else:
                    continue
                if not candidate_label or candidate_confidence is None:
                    continue
                cursor.execute(
                    "INSERT INTO translation_prediction_candidates "
                    "(item_id,candidate_ordinal,candidate_label,confidence_score) "
                    "VALUES (%s,%s,%s,%s)",
                    (item_id, candidate_ordinal, candidate_label, candidate_confidence),
                )
        connection.commit()
        return translation_id
    except Exception:  # noqa: BLE001 - a log failure must not fail the translation
        current_app.logger.exception("Could not record a translation prediction")
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()
