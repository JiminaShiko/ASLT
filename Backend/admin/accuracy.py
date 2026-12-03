"""Read-only model evaluations and translation prediction logs.

Feeds the admin "AI Accuracy & Logs" page. Both endpoints describe what is
already stored in `model_accuracy` and `translations`; nothing here trains or
edits a model.
"""

from flask import Blueprint, current_app, jsonify, request

from .user_management import _db, _paging, admin_required

admin_accuracy_bp = Blueprint("admin_accuracy", __name__, url_prefix="/api/admin")

# Display name -> the two ways the stored mode may be written.
MODES = {
    "Sign to Text": ("sign_to_text", "sign to text"),
    "Text to Sign": ("text_to_sign", "text to sign"),
}
DISPLAY_MODES = {
    "sign_to_text": "Sign to Text",
    "text_to_sign": "Text to Sign",
    "sign to text": "Sign to Text",
    "text to sign": "Text to Sign",
}
CONFIDENCE_FILTERS = {
    "uncertain": "t.confidence_score < {low}",
    "high": "t.confidence_score >= {low}",
    "all": "",
}
LOW_CONFIDENCE = 75


def _iso(value):
    return value.isoformat() if value is not None else None


def _number(value):
    return float(value) if value is not None else None


def _display_mode(value):
    if not value:
        return "Unknown"
    return DISPLAY_MODES.get(value.lower(), value)


@admin_accuracy_bp.get("/model-accuracy")
@admin_required
def model_accuracy():
    """Latest evaluation per model name/version, newest first."""
    try:
        with _db() as (_connection, cursor):
            cursor.execute(
                """
                SELECT a.model_name, a.model_version, a.total_samples,
                       a.correct_predictions, a.accuracy_percentage, a.evaluated_at
                FROM model_accuracy a
                JOIN (
                    SELECT MAX(accuracy_id) AS latest_id
                    FROM model_accuracy
                    GROUP BY model_name, COALESCE(model_version, '')
                ) latest ON latest.latest_id = a.accuracy_id
                ORDER BY a.model_name, a.model_version
                """
            )
            rows = cursor.fetchall()
    except Exception:  # noqa: BLE001 - reported as an error, never as empty data
        current_app.logger.exception("Failed to load model evaluations")
        return jsonify(detail="Could not load model evaluations."), 503

    return jsonify(
        items=[
            {
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "total_samples": row["total_samples"],
                "correct_predictions": row["correct_predictions"],
                "accuracy_percentage": _number(row["accuracy_percentage"]),
                "evaluated_at": _iso(row["evaluated_at"]),
            }
            for row in rows
        ]
    )


@admin_accuracy_bp.get("/translations")
@admin_required
def translations():
    paging = _paging(default_size=5, maximum=100)
    if paging is None:
        return jsonify(detail="Choose a valid page and page size."), 422
    page, page_size = paging

    mode = request.args.get("mode", "all")
    confidence = request.args.get("confidence", "all")
    search = request.args.get("q", "").strip().lower()
    if mode != "all" and mode not in MODES:
        return jsonify(detail="Choose a valid translation mode."), 422
    if confidence not in CONFIDENCE_FILTERS:
        return jsonify(detail="Choose a valid confidence filter."), 422

    filters = []
    params = []
    if mode != "all":
        filters.append("LOWER(t.mode) IN (%s, %s)")
        params.extend(MODES[mode])
    if search:
        filters.append(
            "LOCATE(%s, LOWER(CONCAT_WS(' ', t.translation_id, u.username, "
            "COALESCE(t.predicted_text, ''), COALESCE(t.input_type, ''), "
            "COALESCE(t.mode, '')))) > 0"
        )
        params.append(search)
    where = (" WHERE " + " AND ".join(filters)) if filters else ""
    low_clause = f"t.confidence_score < {LOW_CONFIDENCE}"

    band = CONFIDENCE_FILTERS[confidence].format(low=LOW_CONFIDENCE)
    page_where = where + (" AND " if where and band else " WHERE " if band else "") + band

    try:
        with _db() as (_connection, cursor):
            cursor.execute(
                "SELECT COUNT(*) AS total, "
                f"COUNT(CASE WHEN {low_clause} THEN 1 END) AS low_confident "
                f"FROM translations t LEFT JOIN users u ON u.user_id = t.user_id{where}",
                tuple(params),
            )
            counts = cursor.fetchone()
            cursor.execute(
                "SELECT t.translation_id, "
                "u.username AS user_name, "
                "t.mode, t.input_type, t.predicted_text, t.confidence_score, t.created_at "
                f"FROM translations t LEFT JOIN users u ON u.user_id = t.user_id{page_where} "
                "ORDER BY t.created_at DESC, t.translation_id DESC LIMIT %s OFFSET %s",
                (*params, page_size, (page - 1) * page_size),
            )
            rows = cursor.fetchall()
    except Exception:  # noqa: BLE001
        current_app.logger.exception("Failed to load translation predictions")
        return jsonify(detail="Could not load translation predictions."), 503

    return jsonify(
        items=[
            {
                "translation_id": row["translation_id"],
                "user_name": row["user_name"],
                "mode": _display_mode(row["mode"]),
                "input_type": row["input_type"],
                "predicted_text": row["predicted_text"],
                "confidence_score": _number(row["confidence_score"]),
                "created_at": _iso(row["created_at"]),
            }
            for row in rows
        ],
        total=counts["total"],
        low_confidence_total=counts["low_confident"],
    )
