"""Star-rated feedback: submitted by learners, answered by an administrator.

The shared `feedbacks` table also holds Contact Us mail (kind='contact'), which
is still emailed to the official inbox and also listed in the admin inbox with a
kind filter. A reply reaches the author as an in-app notification and is listed
on the author's feedback page, contact messages included.
"""
from datetime import datetime, timezone
from uuid import UUID, uuid4

from flask import Blueprint, g, jsonify, request, session

from config import realtime
from config.database.db_connection import get_db_connection

feedback_bp = Blueprint("feedback", __name__)

MESSAGE_MAX = 4000
REPLY_MAX = 3000
PENDING_STATUSES = ("pending", "new")
STATUS_FILTERS = {
    "pending": "AND f.status IN ('pending','new')",
    "answered": "AND f.status='answered'",
}
KIND_FILTERS = {
    "feedback": "AND f.kind='feedback'",
    "contact": "AND f.kind='contact'",
}


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def stamp(value):
    return value.isoformat() if isinstance(value, (datetime,)) else value


def ensure_feedback_schema():
    """Add the column that separates a star feedback from a contact message."""
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SHOW COLUMNS FROM feedbacks LIKE 'kind'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE feedbacks ADD COLUMN kind VARCHAR(16) NOT NULL DEFAULT 'feedback' "
                           "AFTER user_id")
            # Contact Us filled this table before the split; its rows have a subject and no stars.
            cursor.execute("UPDATE feedbacks SET kind='contact' "
                           "WHERE rating_score IS NULL AND subject IS NOT NULL")
        # Who wrote the single reply: rows answered before this column existed keep NULL.
        cursor.execute("SHOW COLUMNS FROM feedbacks LIKE 'replied_by_user_id'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE feedbacks ADD COLUMN replied_by_user_id INT NULL "
                           "AFTER admin_reply")
        conn.commit()
        cursor.close()
    except Exception as err:  # noqa: BLE001 - mirrors the other schema helpers: warn, don't crash
        print(f"[Feedback Schema Setup Warning]: {err}")
    finally:
        if conn and conn.is_connected():
            conn.close()


@feedback_bp.before_request
def identify():
    uid, email = session.get("user_id"), session.get("user_email")
    if not (uid or email):
        return jsonify(error="Please sign in."), 401
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            return jsonify(error="Please submit through Signrest."), 403
        expected = "admin" if request.path.startswith("/api/admin/") else "feedback"
        if request.headers.get("X-Signrest-Request") != expected:
            return jsonify(error="Please use the Signrest form."), 403
    connection = get_db_connection()
    try:
        with connection.cursor(dictionary=True) as cur:
            field, value = ("user_id", uid) if uid else ("email", email)
            cur.execute(f"SELECT user_id, username, email, role FROM users WHERE {field}=%s AND status='active'",
                        (value,))
            g.account = cur.fetchone()
    finally:
        connection.close()
    if not g.account:
        return jsonify(error="This account cannot use feedback."), 403
    if request.path.startswith("/api/admin/") and g.account["role"] != "admin":
        return jsonify(error="Administrator access required."), 403


@feedback_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "private, no-store"
    return response


def announce(cur, kind, title, message, reference_id, recipients):
    """Insert a notification per recipient; return pushes to send after the commit."""
    when = now()
    pushes = []
    for user_id in dict.fromkeys(user_id for user_id in recipients if user_id):
        cur.execute("""INSERT INTO notifications
                    (recipient_id,type,title,message,reference_id,has_voucher,is_read,created_at)
                    VALUES (%s,%s,%s,%s,%s,0,0,%s)""",
                    (user_id, kind, title, message, reference_id, when))
        pushes.append((user_id, {
            "notification_id": cur.lastrowid, "type": kind, "title": title, "message": message,
            "reference_id": reference_id, "has_voucher": 0, "is_read": 0,
            "created_at": when.isoformat(),
        }))
    return pushes


def deliver(pushes):
    """Live alerts leave only after the rows are committed."""
    for user_id, notification in pushes:
        realtime.publish_notification([user_id], notification)


def reply_author(username, email):
    """A readable name for the administrator who wrote the reply."""
    return (username or "").strip() or (email or "").partition("@")[0]


def admin_ids(cur):
    cur.execute("SELECT user_id FROM users WHERE role='admin' AND status='active'")
    return [row["user_id"] for row in cur.fetchall()]


@feedback_bp.get("/api/feedback")
def mine():
    """Everything this account sent the team, with any reply from the team.

    Star feedback and Contact Us messages share the table, and the Contact Us page
    promises that an answer also appears on the feedback page, so both are listed.
    A reply is the team's, so the administrator who wrote it is not identified here.
    """
    kind = request.args.get("kind", "")
    where = [KIND_FILTERS.get(kind, "")]
    params = [g.account["user_id"]]
    dates = []
    for name, clause in (("created_from", "AND f.created_at >= %s"),
                         ("created_before", "AND f.created_at < %s")):
        value = request.args.get(name)
        if value is None:
            continue
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if moment.tzinfo is None:
                raise ValueError
            moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
        except (ValueError, OverflowError):
            return jsonify(error="Choose a valid submission date."), 400
        where.append(clause)
        dates.append(moment)
        params.append(moment.isoformat(sep=" "))
    if len(dates) == 2 and dates[0] >= dates[1]:
        return jsonify(error="The start date must be on or before the end date."), 400

    raw_page = request.args.get("page")
    requested_page = request.args.get("page", type=int)
    if raw_page is not None and (requested_page is None or requested_page < 1):
        return jsonify(error="Choose a valid feedback page."), 400

    page_size = 6 if requested_page is not None else 30
    current_page = page_count = 1
    filters = f"WHERE f.user_id=%s AND f.status<>'sending' {' '.join(where)}"
    connection = get_db_connection()
    try:
        with connection.cursor(dictionary=True) as cur:
            if requested_page is not None:
                cur.execute(f"SELECT COUNT(*) AS total FROM feedbacks f {filters}", tuple(params))
                total = cur.fetchone()["total"]
                page_count = max(1, (total + page_size - 1) // page_size)
                current_page = min(requested_page, page_count)
            offset = (current_page - 1) * page_size
            cur.execute(f"""SELECT f.feedback_id,f.kind,f.subject,f.message,f.rating_score,f.status,
                        f.admin_reply,f.created_at,f.updated_at FROM feedbacks f
                        {filters} ORDER BY f.created_at DESC, f.feedback_id DESC LIMIT %s OFFSET %s""",
                        (*params, page_size, offset))
            rows = cur.fetchall()
    finally:
        connection.close()
    return jsonify(feedback=[{
        "feedback_id": row["feedback_id"],
        "kind": row["kind"] or "feedback",
        "subject": row["subject"] or "",
        "message": row["message"] or "",
        "rating": row["rating_score"],
        "status": row["status"] or "pending",
        "reply": row["admin_reply"] or "",
        "created_at": stamp(row["created_at"]),
        "replied_at": stamp(row["updated_at"]) if row["admin_reply"] else None,
    } for row in rows], page=current_page, page_count=page_count)


@feedback_bp.post("/api/feedback")
def submit():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message")
    message = message.strip() if isinstance(message, str) else ""
    try:
        rating = int(str(payload.get("rating") or 0))
    except (TypeError, ValueError):
        rating = 0
    if not 1 <= len(message) <= MESSAGE_MAX:
        return jsonify(error=f"Write a message of up to {MESSAGE_MAX} characters."), 400
    if rating not in (1, 2, 3, 4, 5):
        return jsonify(error="Choose a rating from one to five stars."), 400
    try:
        token = str(UUID(str(payload.get("token") or "")))
    except ValueError:
        token = str(uuid4())

    connection = get_db_connection()
    pushes, ident, admins = [], None, []
    try:
        with connection.cursor(dictionary=True) as cur:
            # A retry after a dropped response reuses its token instead of posting twice.
            cur.execute("SELECT feedback_id FROM feedbacks WHERE user_id=%s AND contact_token=%s",
                        (g.account["user_id"], token))
            existing = cur.fetchone()
            if existing:
                return jsonify(feedback_id=existing["feedback_id"], created=False)
            cur.execute("""INSERT INTO feedbacks
                        (user_id,kind,message,rating_score,status,contact_token,created_at,updated_at)
                        VALUES (%s,'feedback',%s,%s,'pending',%s,UTC_TIMESTAMP(),UTC_TIMESTAMP())""",
                        (g.account["user_id"], message, rating, token))
            ident = cur.lastrowid
            admins = admin_ids(cur)
            pushes = announce(cur, "feedback_new", "New feedback received",
                              f"{rating} out of 5 · {message[:140]}", ident, admins)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    deliver(pushes)
    # Admins only: another administrator's open review list reloads on this event.
    realtime.publish_feedback_changed(admins, {"feedback_id": ident, "kind": "feedback",
                                               "action": "created"})
    return jsonify(feedback_id=ident, created=True), 201


@feedback_bp.get("/api/admin/feedback")
def review_list():
    status = request.args.get("status", "pending")
    where = STATUS_FILTERS.get(status, "")
    kind = request.args.get("kind", "all")
    kind_where = KIND_FILTERS.get(kind, "")
    limit = min(100, max(1, request.args.get("limit", 100, type=int)))
    before = request.args.get("before", type=int)
    entry = request.args.get("entry", type=int)
    query = request.args.get("q", "").strip()
    created_from = request.args.get("created_from")
    created_before = request.args.get("created_before")
    date_where = ""
    date_params = []
    if created_from is not None or created_before is not None:
        try:
            start, end = (datetime.fromisoformat((value or "").replace("Z", "+00:00"))
                          for value in (created_from, created_before))
            if start.tzinfo is None or end.tzinfo is None or start >= end:
                raise ValueError
            date_params = [value.astimezone(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")
                           for value in (start, end)]
        except (ValueError, OverflowError):
            return jsonify(error="Choose a valid submission date."), 400
        date_where = "AND f.created_at >= %s AND f.created_at < %s"
    anchor_join = ""
    page_where = ""
    params = []
    if before:
        anchor_join = "JOIN feedbacks anchor ON anchor.feedback_id=%s"
        page_where = """AND (
            f.created_at < anchor.created_at
            OR (f.created_at IS NULL AND anchor.created_at IS NOT NULL)
            OR ((f.created_at = anchor.created_at OR
                 (f.created_at IS NULL AND anchor.created_at IS NULL))
                AND f.feedback_id < anchor.feedback_id))"""
        params.append(before)
    entry_where = ""
    if entry:
        entry_where = "AND f.feedback_id=%s"
        params.append(entry)
    search_where = ""
    search_params = []
    if query:
        search_where = """AND (
            INSTR(LOWER(COALESCE(NULLIF(u.username,''), NULLIF(u.email,''), 'Supporter')), LOWER(%s)) > 0
            OR INSTR(LOWER(COALESCE(u.email,'')), LOWER(%s)) > 0
            OR INSTR(LOWER(COALESCE(f.subject,'')), LOWER(%s)) > 0
            OR INSTR(LOWER(COALESCE(f.message,'')), LOWER(%s)) > 0
            OR INSTR(LOWER(COALESCE(f.admin_reply,'')), LOWER(%s)) > 0)"""
        search_params = [query] * 5
    scope_params = date_params + search_params
    connection = get_db_connection()
    try:
        with connection.cursor(dictionary=True) as cur:
            cur.execute(f"""SELECT f.feedback_id,f.user_id,f.kind,f.subject,f.message,f.rating_score,f.status,
                        f.admin_reply,f.replied_by_user_id,f.created_at,f.updated_at,
                        u.username,u.email,u.profile_photo,
                        r.username AS reply_by_name,r.email AS reply_by_email
                        FROM feedbacks f LEFT JOIN users u ON u.user_id=f.user_id
                        LEFT JOIN users r ON r.user_id=f.replied_by_user_id
                        {anchor_join}
                        WHERE f.status<>'sending' {where} {kind_where} {page_where} {entry_where}
                        {date_where} {search_where}
                        ORDER BY f.created_at DESC, f.feedback_id DESC LIMIT %s""",
                        (*params, *scope_params, limit + 1))
            rows = cur.fetchall()
            cur.execute(f"""SELECT SUM(CASE WHEN f.status IN ('pending','new') THEN 1 ELSE 0 END) AS pending,
                        SUM(CASE WHEN f.status='answered' THEN 1 ELSE 0 END) AS answered,
                        COUNT(*) AS total FROM feedbacks f LEFT JOIN users u ON u.user_id=f.user_id
                        WHERE f.status<>'sending' {kind_where} {date_where} {search_where}""", tuple(scope_params))
            counts = cur.fetchone() or {}
    finally:
        connection.close()
    next_before = rows[limit - 1]["feedback_id"] if len(rows) > limit else None
    return jsonify(items=[{
        "feedback_id": row["feedback_id"],
        "kind": row["kind"] or "feedback",
        "subject": row["subject"] or "",
        "message": row["message"] or "",
        "rating": row["rating_score"],
        "status": row["status"] or "pending",
        "reply": row["admin_reply"] or "",
        "reply_by": reply_author(row["reply_by_name"], row["reply_by_email"]) if row["admin_reply"] else "",
        "reply_by_me": bool(row["admin_reply"] and row["replied_by_user_id"] == g.account["user_id"]),
        "user_name": row["username"] or (row["email"] or "Supporter").partition("@")[0],
        "user_email": row["email"] or "",
        "user_photo": row["profile_photo"] or "",
        "created_at": stamp(row["created_at"]),
        "updated_at": stamp(row["updated_at"]),
    } for row in rows[:limit]], next_before=next_before, counts={
        "pending": int(counts.get("pending") or 0),
        "answered": int(counts.get("answered") or 0),
        "all": int(counts.get("total") or 0),
    })


@feedback_bp.post("/api/admin/feedback/<int:ident>/reply")
def reply(ident):
    payload = request.get_json(silent=True) or {}
    text = payload.get("reply")
    text = text.strip() if isinstance(text, str) else ""
    if not 1 <= len(text) <= REPLY_MAX:
        return jsonify(error=f"Write a reply of up to {REPLY_MAX} characters."), 400

    connection = get_db_connection()
    pushes, admins = [], []
    try:
        with connection.cursor(dictionary=True) as cur:
            # FOR UPDATE so two administrators replying at once cannot both win.
            cur.execute("SELECT feedback_id,user_id,kind,admin_reply FROM feedbacks "
                        "WHERE feedback_id=%s FOR UPDATE", (ident,))
            row = cur.fetchone()
            if not row:
                return jsonify(error="This message no longer exists."), 404
            if (row["admin_reply"] or "").strip():
                # A reply is final: the learner already has it in their notifications.
                return jsonify(error="This message has already been answered. A reply can't be changed."), 409
            cur.execute("""UPDATE feedbacks
                        SET admin_reply=%s,replied_by_user_id=%s,status='answered',updated_at=UTC_TIMESTAMP()
                        WHERE feedback_id=%s""", (text, g.account["user_id"], ident))
            title = ("Signrest replied to your message" if row["kind"] == "contact"
                     else "Signrest replied to your feedback")
            pushes = announce(cur, "feedback_reply", title, text, ident, [row["user_id"]])
            admins = admin_ids(cur)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    deliver(pushes)
    # The learner hears about the reply through their own notification; this event only
    # refreshes the admin lists, so it never reaches a learner's channel.
    realtime.publish_feedback_changed(admins, {"feedback_id": ident, "kind": row["kind"],
                                               "action": "answered"})
    return jsonify(feedback_id=ident, status="answered", admin_reply=text)
