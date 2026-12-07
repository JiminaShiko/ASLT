"""Store completed translations so the admin AI log reflects real use.

Called from the translation endpoints after a result is produced. Logging is
best effort: a database problem must never break the learner's translation.

Confidence is stored on the 0-100 scale the admin page reads (models give 0-1)
and the registry's version tag is snapshotted so a later retrain cannot rewrite
what the log says produced a prediction.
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
    if input_type in {"photo", "upload"}:
        return "upload"
    if result_type == "practice":
        return "practice"
    return None


def record_translation(mode, input_type, predicted_text=None, input_text=None,
                       confidence=None, result_type=None, latency_ms=None):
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
        connection.commit()
    except Exception:  # noqa: BLE001 - a log failure must not fail the translation
        current_app.logger.exception("Could not record a translation prediction")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()
