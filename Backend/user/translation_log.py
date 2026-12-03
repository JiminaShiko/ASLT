"""Store completed translations so the admin AI log reflects real use.

Called from the translation endpoints after a result is produced. Logging is
best effort: a database problem must never break the learner's translation.
"""

from flask import current_app, session

from config.database import get_db_connection

SIGN_TO_TEXT = "sign_to_text"
TEXT_TO_SIGN = "text_to_sign"
MAX_TEXT = 500


def _score(confidence):
    """Store confidence on the 0-100 scale the admin page reads (models give 0-1)."""
    if confidence is None:
        return None
    try:
        value = float(confidence)
    except (TypeError, ValueError):
        return None
    if value <= 1.0:
        value *= 100.0
    return round(min(100.0, max(0.0, value)), 2)


def record_translation(mode, input_type, predicted_text=None, input_text=None,
                       confidence=None, result_type=None):
    user_id = session.get("user_id")
    text = (predicted_text or "").strip()[:MAX_TEXT]
    if not user_id or not text:
        return
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO translations (user_id, mode, input_type, input_text, "
            "predicted_text, result_type, confidence_score, created_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())",
            (
                user_id,
                mode,
                input_type,
                (input_text or "").strip()[:MAX_TEXT] or None,
                text,
                result_type,
                _score(confidence),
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
