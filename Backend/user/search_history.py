from __future__ import annotations

import uuid
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_file, session
from werkzeug.utils import secure_filename

from config.database.db_connection import get_db_connection
from config.ai_models import get_model

history_bp = Blueprint("search_history_api", __name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
MEDIA_DIR = BACKEND_DIR / "uploads" / "search_history"
MAX_MEDIA_BYTES = 25 * 1024 * 1024
MAX_RESULT_CHARS = 500_000
HISTORY_TYPES = {"webcam_letters", "webcam_words", "webcam_numbers", "text", "upload"}
MEDIA_EXTENSIONS = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".webm": "video/webm",
    ".webp": "image/webp",
}


def _resolve_user_id(cursor) -> int | None:
    raw_user_id = session.get("user_id")
    if raw_user_id:
        try:
            return int(raw_user_id)
        except (TypeError, ValueError):
            return None

    email = session.get("user_email")
    if not email:
        return None
    cursor.execute("SELECT user_id FROM users WHERE email = %s LIMIT 1", (email,))
    row = cursor.fetchone()
    if not row:
        return None
    user_id = row.get("user_id") if isinstance(row, dict) else row[0]
    if user_id is None:
        return None
    session["user_id"] = int(user_id)
    return int(user_id)


def _session_identity_present() -> bool:
    return bool(session.get("user_id") or session.get("user_email"))


def _iso(value):
    return value.isoformat() if hasattr(value, "isoformat") else (str(value) if value else None)


def _history_row(row) -> dict:
    searched_at = row[5]
    return {
        "search_id": row[0],
        "search_keyword": row[1],
        "search_type": row[2],
        "search_result": row[3],
        "media_type": row[4],
        "searched_at": (
            searched_at.isoformat() if hasattr(searched_at, "isoformat")
            else str(searched_at) if searched_at else None
        ),
        "has_media": bool(row[6]),
        "translation_id": row[7],
        "model_key": row[8],
    }


@history_bp.get("/api/search-history")
def list_search_history():
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        user_id = _resolve_user_id(cursor)
        if user_id is None:
            return jsonify({"error": "Could not resolve the signed-in user."}), 401

        cursor.execute(
            """
            SELECT h.search_id, h.search_keyword, h.search_type, h.search_result,
                   h.media_type, h.searched_at, h.media_path, h.translation_id, m.model_key
            FROM search_history h
            LEFT JOIN ai_models m ON m.model_id=h.model_id
            WHERE h.user_id = %s
            ORDER BY h.searched_at DESC, h.search_id DESC
            LIMIT 100
            """,
            (user_id,),
        )
        items = [_history_row(row) for row in cursor.fetchall()]
        cursor.execute("SELECT COUNT(*) FROM search_history WHERE user_id = %s", (user_id,))
        return jsonify({"items": items, "total": cursor.fetchone()[0]})
    except Exception:
        current_app.logger.exception("Failed to load translation search history")
        return jsonify({"error": "Could not load translation history."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@history_bp.delete("/api/search-history")
@history_bp.delete("/api/search-history/<int:search_id>")
def delete_search_history(search_id: int | None = None):
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401

    excluded = []
    if search_id is None and request.get_data(cache=True):
        payload = request.get_json(silent=True)
        excluded = payload.get("exclude_ids") if isinstance(payload, dict) else None
        if (
            not isinstance(excluded, list)
            or len(excluded) > 1000
            or any(type(entry_id) is not int or not 0 < entry_id <= 9223372036854775807
                   for entry_id in excluded)
        ):
            return jsonify({"error": "Invalid history selection."}), 400

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        user_id = _resolve_user_id(cursor)
        if user_id is None:
            return jsonify({"error": "Could not resolve the signed-in user."}), 401

        where = "user_id = %s"
        params = (user_id,)
        if search_id is not None:
            where += " AND search_id = %s"
            params += (search_id,)
        elif excluded:
            placeholders = ", ".join("%s" for _ in excluded)
            where += f" AND search_id NOT IN ({placeholders})"
            params += tuple(excluded)

        cursor.execute(
            f"SELECT search_id, media_path FROM search_history WHERE {where} FOR UPDATE",
            params,
        )
        rows = cursor.fetchall()
        if not rows and search_id is not None:
            return jsonify({"error": "History entry not found."}), 404
        if not rows:
            return jsonify({"deleted": 0})

        # Exclude entries inserted after the locked read from this deletion.
        last_id = max(row[0] for row in rows)
        cursor.execute(
            f"DELETE FROM search_history WHERE {where} AND search_id <= %s",
            (*params, last_id),
        )
        deleted = cursor.rowcount
        conn.commit()
    except Exception:
        if conn:
            conn.rollback()
        current_app.logger.exception("Failed to delete translation search history")
        return jsonify({"error": "Could not delete translation history."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

    # Uploaded media is stored under a unique basename by create_search_history.
    # Remove files only after committing so a rolled-back entry remains usable.
    for _, filename in rows:
        if filename and Path(filename).name == filename and filename not in {".", ".."}:
            try:
                (MEDIA_DIR / filename).unlink(missing_ok=True)
            except OSError:
                current_app.logger.warning("Could not remove deleted history media", exc_info=True)
    return jsonify({"deleted": deleted})


@history_bp.post("/api/search-history")
def create_search_history():
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401

    if request.content_length and request.content_length > MAX_MEDIA_BYTES + 1024 * 1024:
        return jsonify({"error": "Media must be smaller than 25 MB."}), 413

    is_multipart = request.mimetype == "multipart/form-data"
    payload = request.form if is_multipart else (request.get_json(silent=True) or {})
    search_type = str(payload.get("search_type") or "").strip().lower()
    search_keyword = str(payload.get("search_keyword") or "").strip()
    search_result = payload.get("search_result")
    if not isinstance(search_result, str):
        return jsonify({"error": "search_result must be a string."}), 400
    search_result = search_result.strip()
    raw_translation_id = payload.get("translation_id")
    try:
        translation_id = int(raw_translation_id) if raw_translation_id not in (None, "") else None
        if translation_id is not None and translation_id <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "translation_id must be a positive integer."}), 400
    requested_model_key = str(payload.get("model_key") or "").strip().lower()
    if search_type not in HISTORY_TYPES:
        return jsonify({"error": "Invalid search_type."}), 400
    if not search_result:
        return jsonify({"error": "search_result cannot be empty."}), 400
    if len(search_keyword) > 4000 or len(search_result) > MAX_RESULT_CHARS:
        return jsonify({"error": "History content is too long."}), 413

    media = request.files.get("media") if is_multipart else None
    if search_type == "upload" and media is None:
        return jsonify({"error": "Upload history requires the original media file."}), 400
    if search_type != "upload" and media is not None:
        return jsonify({"error": "Media files are only accepted for upload history."}), 400

    media_path = None
    media_type = None
    saved_path = None
    media_extension = None
    if media is not None:
        original_name = secure_filename(media.filename or "")
        extension = Path(original_name).suffix.lower()
        content_type = MEDIA_EXTENSIONS.get(extension)
        if not content_type:
            return jsonify({"error": "Unsupported image or video file type."}), 400
        media_type = "video" if content_type.startswith("video/") else "image"
        media.stream.seek(0, 2)
        media_size = media.stream.tell()
        media.stream.seek(0)
        if media_size <= 0 or media_size > MAX_MEDIA_BYTES:
            return jsonify({"error": "Media must be smaller than 25 MB."}), 413

        media_extension = extension

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        user_id = _resolve_user_id(cursor)
        if user_id is None:
            return jsonify({"error": "Could not resolve the signed-in user."}), 401

        if translation_id is not None:
            cursor.execute(
                "SELECT translation_id FROM translations WHERE translation_id=%s AND user_id=%s",
                (translation_id, user_id),
            )
            if cursor.fetchone() is None:
                return jsonify({"error": "Linked prediction was not found."}), 404
        model_id = None
        if requested_model_key:
            if get_model(requested_model_key) is None:
                return jsonify({"error": "Unknown model key."}), 400
            cursor.execute("SELECT model_id FROM ai_models WHERE model_key=%s", (requested_model_key,))
            registered_model = cursor.fetchone()
            if registered_model is None:
                return jsonify({"error": "Unknown model key."}), 400
            model_id = registered_model[0]
        if model_id is None and translation_id is not None:
            cursor.execute("SELECT model_id FROM translations WHERE translation_id=%s", (translation_id,))
            linked = cursor.fetchone()
            model_id = linked[0] if linked else None

        if media is not None and media_extension:
            MEDIA_DIR.mkdir(parents=True, exist_ok=True)
            media_path = f"{uuid.uuid4().hex}{media_extension}"
            saved_path = MEDIA_DIR / media_path
            media.save(saved_path)

        cursor.execute(
            """
            INSERT INTO search_history
                (user_id, search_keyword, search_type, search_result,
                 media_path, media_type, searched_at, translation_id, model_id)
            VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, %s, %s)
            """,
            (
                user_id,
                search_keyword or None,
                search_type,
                search_result,
                media_path,
                media_type,
                translation_id,
                model_id,
            ),
        )
        conn.commit()
        return jsonify({"search_id": cursor.lastrowid}), 201
    except Exception:
        if conn:
            conn.rollback()
        if saved_path:
            saved_path.unlink(missing_ok=True)
        current_app.logger.exception("Failed to save translation search history")
        return jsonify({"error": "Could not save translation history."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@history_bp.get("/api/search-history/<int:search_id>/prediction")
def get_search_history_prediction(search_id: int):
    """Prediction item details plus model-level evaluation for a history item."""
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        user_id = _resolve_user_id(cursor)
        if user_id is None:
            return jsonify({"error": "Could not resolve the signed-in user."}), 401
        cursor.execute(
            "SELECT search_id,search_type,search_result,translation_id,model_id,searched_at "
            "FROM search_history WHERE search_id=%s AND user_id=%s",
            (search_id, user_id),
        )
        history_row = cursor.fetchone()
        if not history_row:
            return jsonify({"error": "History item not found."}), 404

        model_key = {
            "webcam_letters": "alphabet", "upload": "alphabet",
            "webcam_numbers": "number", "webcam_words": "word",
        }.get(history_row["search_type"])
        requested_model = str(request.args.get("model_key") or "").strip().lower()
        if requested_model and get_model(requested_model):
            model_key = requested_model
        if history_row["model_id"]:
            cursor.execute("SELECT model_key FROM ai_models WHERE model_id=%s", (history_row["model_id"],))
            stored_model = cursor.fetchone()
            if stored_model:
                model_key = stored_model["model_key"]
        translation_id = history_row["translation_id"]
        prediction_date = history_row["searched_at"]
        prediction_confidence = None
        model = None
        evaluation = None
        items = []
        if translation_id:
            cursor.execute(
                "SELECT m.model_id,m.model_key,m.display_name,m.input_type, "
                "t.confidence_score,t.created_at "
                "FROM translations t LEFT JOIN ai_models m ON m.model_id=t.model_id "
                "WHERE t.translation_id=%s AND t.user_id=%s",
                (translation_id, user_id),
            )
            model = cursor.fetchone()
            if model:
                prediction_date = model.get("created_at") or prediction_date
                prediction_confidence = model.get("confidence_score")
            if model and model["model_key"] and history_row["model_id"] is None:
                model_key = model["model_key"]
            cursor.execute(
                "SELECT item_id,item_ordinal,predicted_label,confidence_score "
                "FROM translation_prediction_items WHERE translation_id=%s "
                "ORDER BY item_ordinal",
                (translation_id,),
            )
            items = cursor.fetchall()
            for item in items:
                cursor.execute(
                    "SELECT candidate_ordinal,candidate_label,confidence_score "
                    "FROM translation_prediction_candidates WHERE item_id=%s "
                    "ORDER BY candidate_ordinal",
                    (item["item_id"],),
                )
                item["candidates"] = cursor.fetchall()

        if model_key:
            cursor.execute(
                "SELECT model_id,display_name,input_type FROM ai_models WHERE model_key=%s",
                (model_key,),
            )
            model = cursor.fetchone() or model
            cursor.execute(
                "SELECT a.accuracy_percentage,a.correct_predictions,a.total_samples, "
                "a.evaluated_at,p.protocol_name "
                "FROM model_accuracy a LEFT JOIN eval_protocols p ON p.protocol_id=a.protocol_id "
                "WHERE a.model_id=(SELECT model_id FROM ai_models WHERE model_key=%s) "
                "ORDER BY a.evaluated_at DESC,a.accuracy_id DESC LIMIT 1",
                (model_key,),
            )
            evaluation = cursor.fetchone()
        selected_label = str(request.args.get("label") or "").strip()[:100]
        class_evaluation = None
        if model and model.get("model_id") and selected_label:
            cursor.execute(
                "SELECT c.class_label,c.total_samples,c.correct_predictions, "
                "c.accuracy_percentage,c.evaluated_at,p.protocol_name "
                "FROM model_class_accuracies c JOIN eval_protocols p ON p.protocol_id=c.protocol_id "
                "WHERE c.model_id=%s AND LOWER(c.class_label)=LOWER(%s) "
                "ORDER BY c.evaluated_at DESC,c.class_accuracy_id DESC LIMIT 1",
                (model["model_id"], selected_label),
            )
            class_evaluation = cursor.fetchone()
        return jsonify({
            "item": {
                "search_id": search_id,
                "translation_id": translation_id,
                "search_result": history_row["search_result"],
                "model_key": model_key,
                "model": model,
                "date": _iso(prediction_date),
                "confidence_score": prediction_confidence,
                "evaluation": evaluation,
                "selected_label": selected_label,
                "class_evaluation": class_evaluation,
                "prediction_items": items,
                "item_accuracy_note": "Model evaluation accuracy is a dataset-level metric; individual correctness requires a verified true label.",
            }
        })
    except Exception:
        current_app.logger.exception("Failed to load model info for history item")
        return jsonify({"error": "Could not load prediction details."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@history_bp.get("/api/model-info/<model_key>")
def get_model_info(model_key: str):
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401
    if get_model(model_key) is None:
        return jsonify({"error": "Unknown model."}), 404
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT m.model_id,m.model_key,m.display_name,m.input_type "
            "FROM ai_models m WHERE m.model_key=%s AND m.is_active=1",
            (model_key,),
        )
        model = cursor.fetchone()
        if not model:
            return jsonify({"error": "Model information is not available."}), 404
        cursor.execute(
            "SELECT a.accuracy_percentage,a.correct_predictions,a.total_samples, "
            "a.evaluated_at,p.protocol_name "
            "FROM model_accuracy a LEFT JOIN eval_protocols p ON p.protocol_id=a.protocol_id "
            "WHERE a.model_id=%s ORDER BY a.evaluated_at DESC,a.accuracy_id DESC LIMIT 1",
            (model["model_id"],),
        )
        evaluation = cursor.fetchone()
        selected_label = str(request.args.get("label") or "").strip()[:100]
        class_evaluation = None
        if selected_label:
            cursor.execute(
                "SELECT c.class_label,c.total_samples,c.correct_predictions, "
                "c.accuracy_percentage,c.evaluated_at,p.protocol_name "
                "FROM model_class_accuracies c JOIN eval_protocols p ON p.protocol_id=c.protocol_id "
                "WHERE c.model_id=%s AND LOWER(c.class_label)=LOWER(%s) "
                "ORDER BY c.evaluated_at DESC,c.class_accuracy_id DESC LIMIT 1",
                (model["model_id"], selected_label),
            )
            class_evaluation = cursor.fetchone()
        return jsonify({
            "model": model,
            "evaluation": evaluation,
            "class_evaluation": class_evaluation,
            "selected_label": selected_label,
            "note": "Evaluation accuracy is measured on a test set; it is not the verified correctness of a single prediction.",
        })
    except Exception:
        current_app.logger.exception("Failed to load model information")
        return jsonify({"error": "Could not load model information."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@history_bp.get("/api/search-history/<int:search_id>/media")
def get_search_history_media(search_id: int):
    if not _session_identity_present():
        return jsonify({"error": "Authentication required."}), 401

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        user_id = _resolve_user_id(cursor)
        if user_id is None:
            return jsonify({"error": "Could not resolve the signed-in user."}), 401

        cursor.execute(
            """
            SELECT media_path, media_type
            FROM search_history
            WHERE search_id = %s AND user_id = %s
            LIMIT 1
            """,
            (search_id, user_id),
        )
        row = cursor.fetchone()
        if not row or not row[0]:
            return jsonify({"error": "History media not found."}), 404

        media_path = (MEDIA_DIR / Path(row[0]).name).resolve()
        if media_path.parent != MEDIA_DIR.resolve() or not media_path.is_file():
            return jsonify({"error": "History media not found."}), 404
        mimetype = MEDIA_EXTENSIONS.get(media_path.suffix.lower())
        if not mimetype:
            return jsonify({"error": "History media type is invalid."}), 415
        return send_file(media_path, mimetype=mimetype, conditional=True, max_age=0)
    except Exception:
        current_app.logger.exception("Failed to load translation history media")
        return jsonify({"error": "Could not load history media."}), 500
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()
