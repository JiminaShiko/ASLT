from datetime import date, datetime, timedelta, timezone

from flask import Blueprint, current_app, jsonify, request, session

from config.database import get_db_connection

admin_overview_bp = Blueprint("admin_overview", __name__)

SIGN_HISTORY_TYPES = {"webcam_letters", "webcam_words", "webcam_numbers", "upload"}


def _iso(value):
    if isinstance(value, datetime) and value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat() if isinstance(value, date) else None


@admin_overview_bp.get("/api/admin/overview")
def admin_overview():
    if not session.get("user_email"):
        return jsonify({"message": "Authentication required."}), 401
    if session.get("user_role") != "admin":
        return jsonify({"message": "Administrator access required."}), 403

    raw_days = request.args.get("days", "7")
    try:
        days = int(raw_days)
    except ValueError:
        return jsonify({"message": "days must be 7 or 30"}), 422
    if days not in (7, 30):
        return jsonify({"message": "days must be 7 or 30"}), 422

    end = datetime.now(timezone.utc).date() + timedelta(days=1)
    start = end - timedelta(days=days)
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        # One round trip for the totals: each statement to the hosted
        # database costs ~80 ms, so four separate COUNTs added a quarter second.
        cursor.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM users) AS total_users,
                (SELECT COUNT(*) FROM search_history) AS total_translations,
                (SELECT COUNT(*) FROM user_sessions
                  WHERE revoked_at IS NULL AND expires_at > UTC_TIMESTAMP()) AS active_sessions,
                (SELECT COUNT(*) FROM feedbacks
                  WHERE kind = 'feedback') AS total_feedback
            """,
        )
        users, translations, active_sessions, total_feedback = cursor.fetchone()

        # The translation page saves completed sessions and uploads to search_history.
        cursor.execute(
            """
            SELECT DATE(searched_at), search_type, COUNT(*)
            FROM search_history
            WHERE searched_at >= %s AND searched_at < %s
            GROUP BY DATE(searched_at), search_type
            """,
            (start, end),
        )
        buckets = {start + timedelta(days=index): [0, 0, 0] for index in range(days)}
        for activity_date, search_type, count in cursor.fetchall():
            if activity_date not in buckets:
                continue
            if search_type in SIGN_HISTORY_TYPES:
                buckets[activity_date][0] += count
                if search_type == "upload":
                    buckets[activity_date][2] += count
            elif search_type == "text":
                buckets[activity_date][1] += count
        activity = [
            {
                "date": activity_date.isoformat(),
                "sign_to_text": values[0],
                "text_to_sign": values[1],
                "media_upload": values[2],
            }
            for activity_date, values in sorted(buckets.items())
        ]

        cursor.execute(
            """
            SELECT DATE(confirmed_at), payment_method, SUM(amount), COUNT(*)
            FROM donations
            WHERE status = 'confirmed'
              AND confirmed_at >= %s AND confirmed_at < %s
              AND ((payment_method = 'stripe' AND currency = 'USD')
                OR (payment_method = 'mm_qr' AND currency = 'MMK'))
            GROUP BY DATE(confirmed_at), payment_method
            """,
            (start, end),
        )
        income_by_date = {
            day: {"date": day.isoformat(), "stripe_usd_minor": 0, "mmk_minor": 0, "confirmed": 0}
            for day in buckets
        }
        for day, method, amount, count in cursor.fetchall():
            daily = income_by_date[day]
            key = "stripe_usd_minor" if method == "stripe" else "mmk_minor"
            daily[key] = int(amount * 100)
            daily["confirmed"] += count

        recent = {}
        for kind in ("feedback", "contact"):
            cursor.execute(
                """
                SELECT f.feedback_id, u.username, f.rating_score, f.subject,
                       f.message, f.status, f.created_at
                FROM feedbacks f
                LEFT JOIN users u ON u.user_id = f.user_id
                WHERE f.kind = %s AND f.status <> 'sending'
                ORDER BY f.created_at DESC, f.feedback_id DESC
                LIMIT 5
                """,
                (kind,),
            )
            recent[kind] = [
                {
                    "feedback_id": ident,
                    "user_name": username,
                    "rating_score": rating,
                    "subject": subject,
                    "message": message,
                    "status": status,
                    "created_at": _iso(created_at),
                }
                for ident, username, rating, subject, message, status, created_at in cursor.fetchall()
            ]
    except Exception:
        current_app.logger.exception("Failed to load admin overview")
        return jsonify({"message": "Could not load overview"}), 500
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()

    email = session["user_email"]
    admin_name = (
        session.get("display_name")
        or session.get("full_name")
        or session.get("username")
        or email.partition("@")[0]
    )
    return jsonify(
        {
            "admin_name": admin_name,
            "totals": {
                "users": users,
                "translations": translations,
                "active_sessions": active_sessions,
                "total_feedback": total_feedback,
            },
            "activity": activity,
            "donation_income": list(income_by_date.values()),
            "recent_feedback": recent["feedback"],
            "recent_messages": recent["contact"],
        }
    )
