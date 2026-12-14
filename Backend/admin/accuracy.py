"""Model evaluations and translation prediction logs for the admin portal.

Feeds the admin "AI Accuracy & Logs" page from what is already stored in
`model_accuracy` and `translations`, plus admin corrections in
`prediction_feedback`. Nothing here trains or edits a model.

Which model produced a prediction is read through config.ai_models.model_for()
from the stored (mode, input_type) pair: `translations.mode` keeps the
translation direction that the rest of the portal already counts.
"""

from datetime import datetime

from flask import Blueprint, current_app, jsonify, request, session

from config.ai_models import (
    LOW_CONFIDENCE_THRESHOLD,
    MODELS,
    get_model,
    model_for,
)
from config.database import get_db_connection
from config.database.ai_migrations import run_ai_logging_migrations

from .user_management import _db, _iso, _paging, admin_required

admin_accuracy_bp = Blueprint("admin_accuracy", __name__, url_prefix="/api/admin")

CONFIDENCE_FILTERS = ("all", "below_75", "gte_75")

# Stored confidences are 0-100 (decimal(5,2)), but older or hand-written rows may
# hold the model's own 0-1 score. Normalise once, in SQL, from one threshold.
CONFIDENCE_PERCENT_SQL = (
    "(CASE WHEN t.confidence_score <= 1 THEN t.confidence_score * 100 "
    "ELSE t.confidence_score END)"
)
LOW_THRESHOLD_PERCENT = LOW_CONFIDENCE_THRESHOLD * 100.0

MAX_SEARCH = 100
MAX_LABEL = 100
MAX_NOTES = 255


# --------------------------------------------------------------------------------------
# Schema (runs once at startup, like ensure_user_management_schema)
# --------------------------------------------------------------------------------------
def ensure_ai_logging_schema() -> None:
    """Apply the reviewable, idempotent AI SQL files during app startup."""
    try:
        run_ai_logging_migrations()
    except Exception as err:  # noqa: BLE001 - never stop the app from starting
        print(f"[AI Logs Migration Warning]: {err}")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _number(value):
    return float(value) if value is not None else None


def _display_for_row(row) -> tuple[str | None, str]:
    """(model_key, label) for a stored prediction."""
    model = model_for(row.get("mode"), row.get("input_type"))
    if model:
        return model["model_key"], model["display_name"]
    if (row.get("mode") or "").lower() == "text_to_sign":
        return None, "Text to Sign (dictionary)"
    return None, (row.get("mode") or "Unknown").replace("_", " ").title()


def _source_for_row(row) -> str:
    """Keep model-routing input types out of the user-facing source label."""
    input_type = str(row.get("input_type") or "—")
    return "photo" if input_type == "photo_numbers" else input_type


def _search_clause(search: str) -> tuple[str, list]:
    return (
        "LOCATE(%s, LOWER(CONCAT_WS(' ', t.translation_id, u.username, "
        "COALESCE(t.predicted_text, ''), COALESCE(t.input_text, '')))) > 0",
        [search],
    )


def _model_clause(model: dict) -> tuple[str, list]:
    placeholders = ", ".join(["%s"] * len(model["logged_input_types"]))
    return (
        f"(LOWER(t.mode) = %s AND LOWER(t.input_type) IN ({placeholders}))",
        [model["mode"], *model["logged_input_types"]],
    )


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
@admin_accuracy_bp.get("/ai/models")
@admin_required
def ai_models():
    return jsonify(
        items=[
            {
                "model_key": model["model_key"],
                "display_name": model["display_name"],
                "input_type": model["input_type"],
            }
            for model in MODELS
        ]
    )


# --------------------------------------------------------------------------------------
# Evaluations
# --------------------------------------------------------------------------------------
@admin_accuracy_bp.get("/ai/evaluations")
@admin_required
def ai_evaluations():
    """Latest stored evaluation per registry model; a missing one is an empty card."""
    try:
        with _db() as (_connection, cursor):
            cursor.execute(
                """
                SELECT a.accuracy_id,m.model_key,m.display_name,m.input_type,
                       p.protocol_name AS eval_protocol,a.total_samples,
                       a.correct_predictions,a.accuracy_percentage,a.evaluated_at
                FROM ai_models m
                LEFT JOIN model_accuracy a ON a.model_id=m.model_id
                LEFT JOIN eval_protocols p ON p.protocol_id=a.protocol_id
                ORDER BY a.evaluated_at IS NULL,a.evaluated_at DESC,a.accuracy_id DESC
                """
            )
            rows = cursor.fetchall()
    except Exception:  # noqa: BLE001 - reported, never as empty data
        current_app.logger.exception("Failed to load model evaluations")
        return jsonify(detail="Could not load model evaluations."), 503

    latest = {}
    for row in rows:
        if row["model_key"] and row["accuracy_id"] is not None:
            latest.setdefault(row["model_key"], row)

    items = []
    for model in MODELS:
        row = latest.get(model["model_key"])
        items.append(
            {
                "model_key": model["model_key"],
                "display_name": model["display_name"],
                "input_type": model["input_type"],
                "evaluated": row is not None,
                "eval_protocol": row["eval_protocol"] if row else None,
                "accuracy_percentage": _number(row["accuracy_percentage"]) if row else None,
                "total_samples": row["total_samples"] if row else None,
                "correct_predictions": row["correct_predictions"] if row else None,
                "evaluated_at": _iso(row["evaluated_at"]) if row else None,
            }
        )
    return jsonify(items=items)


# --------------------------------------------------------------------------------------
# Prediction logs
# --------------------------------------------------------------------------------------
@admin_accuracy_bp.get("/ai/prediction-logs")
@admin_required
def prediction_logs():
    paging = _paging(default_size=20, maximum=100)
    if paging is None:
        return jsonify(detail="Choose a valid page and page size."), 422
    page, page_size = paging

    confidence_filter = (request.args.get("confidence_filter") or "all").strip().lower()
    if confidence_filter not in CONFIDENCE_FILTERS:
        return jsonify(detail="Choose a valid confidence filter."), 422

    model_key = (request.args.get("model_key") or "").strip().lower()
    model = None
    if model_key and model_key != "all":
        model = get_model(model_key)
        if model is None:
            return jsonify(detail="Choose a model from the registry."), 422

    search = (request.args.get("q") or "").strip()[:MAX_SEARCH].lower()

    # Filters shared by the counts and the page (everything except the tab itself).
    where, params = [], []
    if model is not None:
        clause, clause_params = _model_clause(model)
        where.append(clause)
        params.extend(clause_params)
    if search:
        clause, clause_params = _search_clause(search)
        where.append(clause)
        params.extend(clause_params)
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if confidence_filter == "all":
        tab_sql, tab_params = "", []
        total_sql, total_params = "COUNT(*)", []
    else:
        operator = "<" if confidence_filter == "below_75" else ">="
        tab_sql = f" AND {CONFIDENCE_PERCENT_SQL} {operator} %s"
        tab_params = [LOW_THRESHOLD_PERCENT]
        # The visible total follows the tab; the low-confidence badge does not.
        total_sql = (
            f"COALESCE(SUM(CASE WHEN {CONFIDENCE_PERCENT_SQL} {operator} %s "
            "THEN 1 ELSE 0 END), 0)"
        )
        total_params = [LOW_THRESHOLD_PERCENT]

    try:
        with _db() as (_connection, cursor):
            cursor.execute(
                f"SELECT {total_sql} AS total, "
                f"COALESCE(SUM(CASE WHEN {CONFIDENCE_PERCENT_SQL} < %s THEN 1 ELSE 0 END), 0) "
                f"AS low_confident FROM translations t "
                f"LEFT JOIN users u ON u.user_id = t.user_id{where_sql}",
                (*total_params, LOW_THRESHOLD_PERCENT, *params),
            )
            counts = cursor.fetchone()
            cursor.execute(
                "SELECT t.translation_id, u.username AS user_name, t.mode, t.input_type, "
                "t.predicted_text, t.confidence_score, t.created_at "
                f"FROM translations t LEFT JOIN users u ON u.user_id = t.user_id"
                f"{where_sql}{tab_sql} "
                "ORDER BY t.created_at DESC, t.translation_id DESC LIMIT %s OFFSET %s",
                (*params, *tab_params, page_size, (page - 1) * page_size),
            )
            rows = cursor.fetchall()
    except Exception:  # noqa: BLE001
        current_app.logger.exception("Failed to load translation predictions")
        return jsonify(detail="Could not load translation predictions."), 503

    items = []
    for row in rows:
        row_model_key, label = _display_for_row(row)
        confidence = _number(row["confidence_score"])
        items.append(
            {
                "translation_id": row["translation_id"],
                "user_name": row["user_name"],
                "model_key": row_model_key,
                "model": label,
                "source": _source_for_row(row),
                "predicted_text": row["predicted_text"],
                "confidence_score": confidence,
                "is_low_confidence": confidence is not None
                and confidence < LOW_THRESHOLD_PERCENT,
                "created_at": _iso(row["created_at"]),
            }
        )

    return jsonify(
        items=items,
        # COUNT/SUM can be returned as Decimal by MySQL connectors; the admin
        # client validates these as JSON integers before rendering the table.
        total=int(counts["total"] or 0),
        low_confidence_count=int(counts["low_confident"] or 0),
        confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        page=page,
        page_size=page_size,
    )


@admin_accuracy_bp.get("/ai/prediction-logs/<int:translation_id>")
@admin_required
def prediction_detail(translation_id: int):
    try:
        with _db() as (_connection, cursor):
            # input_file_path is deliberately not selected: the admin page never
            # shows uploaded media.
            cursor.execute(
                """
                SELECT t.translation_id, t.mode, t.input_type, t.input_text,
                       t.predicted_text, t.result_type, t.confidence_score,
                       t.model_id, t.latency_ms, t.created_at, u.username,
                       m.model_key, m.display_name, m.input_type AS model_input_type
                FROM translations t LEFT JOIN users u ON u.user_id = t.user_id
                LEFT JOIN ai_models m ON m.model_id=t.model_id
                WHERE t.translation_id = %s
                """,
                (translation_id,),
            )
            row = cursor.fetchone()
            if not row:
                return jsonify(detail="Prediction not found."), 404

            cursor.execute(
                """
                SELECT f.feedback_id, f.actual_label, f.is_correct, f.source, f.notes,
                       f.created_at, u.username AS reviewed_by_name
                FROM prediction_feedback f
                LEFT JOIN users u ON u.user_id = f.reviewed_by
                WHERE f.translation_id = %s
                ORDER BY f.created_at DESC, f.feedback_id DESC
                """,
                (translation_id,),
            )
            feedback_rows = cursor.fetchall()
            cursor.execute(
                "SELECT item_id,item_ordinal,predicted_label,confidence_score "
                "FROM translation_prediction_items WHERE translation_id=%s "
                "ORDER BY item_ordinal",
                (translation_id,),
            )
            prediction_items = cursor.fetchall()
            if not prediction_items:
                stored_model_key = row.get("model_key") or _display_for_row(row)[0]
                output = str(row.get("predicted_text") or "").strip()
                if stored_model_key in {"alphabet", "number"}:
                    labels = [character for character in output if not character.isspace()]
                else:
                    labels = output.split()
                prediction_items = [
                    {
                        "item_id": None,
                        "item_ordinal": ordinal,
                        "predicted_label": label[:100],
                        "confidence_score": None,
                        "candidates": [],
                    }
                    for ordinal, label in enumerate(labels[:500], start=1)
                ]
            for item in prediction_items:
                if item["item_id"] is not None:
                    cursor.execute(
                        "SELECT candidate_ordinal,candidate_label,confidence_score "
                        "FROM translation_prediction_candidates WHERE item_id=%s "
                        "ORDER BY candidate_ordinal",
                        (item["item_id"],),
                    )
                    item["candidates"] = cursor.fetchall()
                else:
                    item["candidates"] = []
                if row["model_id"]:
                    cursor.execute(
                        "SELECT c.class_label,c.total_samples,c.correct_predictions, "
                        "c.accuracy_percentage,c.evaluated_at,p.protocol_name "
                        "FROM model_class_accuracies c JOIN eval_protocols p ON p.protocol_id=c.protocol_id "
                        "WHERE c.model_id=%s AND LOWER(c.class_label)=LOWER(%s) "
                        "ORDER BY c.evaluated_at DESC,c.class_accuracy_id DESC LIMIT 1",
                        (row["model_id"], item["predicted_label"]),
                    )
                    item["class_evaluation"] = cursor.fetchone()
                else:
                    item["class_evaluation"] = None
            evaluation = None
            if row["model_id"]:
                cursor.execute(
                    "SELECT a.accuracy_percentage,a.correct_predictions,a.total_samples, "
                    "a.evaluated_at,p.protocol_name FROM model_accuracy a "
                    "LEFT JOIN eval_protocols p ON p.protocol_id=a.protocol_id "
                    "WHERE a.model_id=%s ORDER BY a.evaluated_at DESC,a.accuracy_id DESC LIMIT 1",
                    (row["model_id"],),
                )
                evaluation = cursor.fetchone()
    except Exception:  # noqa: BLE001
        current_app.logger.exception("Failed to load a prediction")
        return jsonify(detail="Could not load this prediction."), 503

    return jsonify(
        item={
            "translation_id": row["translation_id"],
            "user_name": row["username"],
            "model_key": row.get("model_key") or _display_for_row(row)[0],
            "model": row.get("display_name") or _display_for_row(row)[1],
            "source": _source_for_row(row),
            "model_input_type": row.get("model_input_type") or (
                "dictionary" if (row.get("mode") or "").lower() == "text_to_sign" else None
            ),
            "predicted_text": row["predicted_text"],
            "input_text": row["input_text"],
            "confidence_score": _number(row["confidence_score"]),
            "latency_ms": row["latency_ms"],
            "created_at": _iso(row["created_at"]),
            "prediction_items": [
                {
                    "item_id": item["item_id"],
                    "ordinal": item["item_ordinal"],
                    "predicted_label": item["predicted_label"],
                    "confidence_score": _number(item["confidence_score"]),
                    "candidates": [
                        {"label": candidate["candidate_label"],
                         "confidence_score": _number(candidate["confidence_score"])}
                        for candidate in item["candidates"]
                    ],
                    "class_evaluation": ({
                        "class_label": item["class_evaluation"]["class_label"],
                        "accuracy_percentage": _number(item["class_evaluation"]["accuracy_percentage"]),
                        "correct_predictions": item["class_evaluation"]["correct_predictions"],
                        "total_samples": item["class_evaluation"]["total_samples"],
                        "protocol_name": item["class_evaluation"]["protocol_name"],
                        "evaluated_at": _iso(item["class_evaluation"]["evaluated_at"]),
                    } if item["class_evaluation"] else None),
                }
                for item in prediction_items
            ],
            "evaluation": ({
                "accuracy_percentage": _number(evaluation["accuracy_percentage"]),
                "correct_predictions": evaluation["correct_predictions"],
                "total_samples": evaluation["total_samples"],
                "evaluated_at": _iso(evaluation["evaluated_at"]),
                "protocol_name": evaluation["protocol_name"],
            } if evaluation else None),
            "feedback": [
                {
                    "feedback_id": item["feedback_id"],
                    "actual_label": item["actual_label"],
                    "is_correct": bool(item["is_correct"]),
                    "source": item["source"],
                    "notes": item["notes"],
                    "reviewed_by": item["reviewed_by_name"],
                    "created_at": _iso(item["created_at"]),
                }
                for item in feedback_rows
            ],
        }
    )


@admin_accuracy_bp.post("/ai/prediction-logs/<int:translation_id>/feedback")
@admin_required
def flag_prediction(translation_id: int):
    """Admin marks what the sign/word actually was."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(detail="Send a JSON body."), 422

    actual_label = data.get("actual_label")
    actual_label = actual_label.strip() if isinstance(actual_label, str) else ""
    if not actual_label or len(actual_label) > MAX_LABEL:
        return jsonify(detail=f"Enter the true label (1-{MAX_LABEL} characters)."), 422

    is_correct = data.get("is_correct", False)
    if not isinstance(is_correct, bool):
        return jsonify(detail="is_correct must be true or false."), 422

    notes = data.get("notes")
    notes = notes.strip() if isinstance(notes, str) and notes.strip() else None
    if notes and len(notes) > MAX_NOTES:
        return jsonify(detail=f"Notes can be at most {MAX_NOTES} characters."), 422

    admin_id = session["user_id"]
    try:
        with _db() as (connection, cursor):
            cursor.execute(
                "SELECT user_id, predicted_text FROM translations WHERE translation_id = %s",
                (translation_id,),
            )
            translation = cursor.fetchone()
            if not translation:
                return jsonify(detail="Prediction not found."), 404

            cursor.execute(
                """
                INSERT INTO prediction_feedback
                    (translation_id, actual_label, is_correct, source, reviewed_by, notes)
                VALUES (%s, %s, %s, 'admin', %s, %s)
                """,
                (translation_id, actual_label, 1 if is_correct else 0, admin_id, notes),
            )
            feedback_id = cursor.lastrowid

            # Same table the account actions use, so the flag also appears in that
            # learner's activity timeline.
            description = (
                f"Flagged prediction #{translation_id} as "
                f"{'correct' if is_correct else 'incorrect'} ({actual_label})"
            )[:255]
            cursor.execute(
                "INSERT INTO account_activity_log "
                "(user_id, admin_id, activity_type, description, created_at) "
                "VALUES (%s, %s, 'ai_prediction_flagged', %s, %s)",
                (translation["user_id"], admin_id, description, datetime.utcnow()),
            )
            connection.commit()
    except Exception:  # noqa: BLE001
        current_app.logger.exception("Failed to flag a prediction")
        return jsonify(detail="The prediction could not be flagged. Nothing was saved."), 503

    return (
        jsonify(
            item={
                "feedback_id": feedback_id,
                "translation_id": translation_id,
                "actual_label": actual_label,
                "is_correct": is_correct,
                "source": "admin",
                "notes": notes,
            }
        ),
        201,
    )
