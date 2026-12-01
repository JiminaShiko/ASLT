"""MM QR donation and notification endpoints. Stripe is a frontend preview."""
import io
import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from uuid import uuid4

from flask import Blueprint, current_app, g, jsonify, redirect, request, send_file, session
from mysql.connector import IntegrityError
from werkzeug.exceptions import BadRequest, Conflict, Forbidden, HTTPException, NotFound

from config.database.db_connection import get_db_connection
from config.mailer.mail_service import send_email
from user.donation_files import (VOUCHER_DEFAULT_MESSAGE, discard_proof, proof_download, read_proof,
                                 store_proof, voucher_pdf)

donations_bp = Blueprint("donations", __name__)
DEMO_MMK_PER_USD = Decimal("3000")
PROVIDERS = {"KBZPay", "WavePay", "CBPay", "AYAPay", "Other"}


@contextmanager
def database():
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    try:
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


@donations_bp.before_request
def identify():
    uid, email = session.get("user_id"), session.get("user_email")
    if not (uid or email):
        return jsonify(error="Please sign in."), 401
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            raise Forbidden("Please submit through Signrest.")
        if request.path.startswith("/api/admin/") and request.headers.get("X-Signrest-Request") != "admin":
            raise Forbidden("Please use the admin dashboard.")
        request.max_content_length = 33 * 1024 * 1024
    with database() as cur:
        field, value = ("user_id", uid) if uid else ("email", email)
        cur.execute(f"SELECT user_id, username, email, role FROM users WHERE {field}=%s AND status='active'", (value,))
        g.account = cur.fetchone()
    if not g.account or (request.path.startswith("/api/admin/") and g.account["role"] != "admin"):
        raise Forbidden("This account cannot access this page.")


@donations_bp.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@donations_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "private, no-store"
    return response


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def note(value, limit):
    if not isinstance(value, str) or len(value.strip()) > limit:
        raise BadRequest(f"Use at most {limit} characters.")
    return value.strip()


def ensure_donation_schema():
    """Add the voucher thank-you column when the hosted table predates it."""
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SHOW COLUMNS FROM donations LIKE 'message'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE donations ADD COLUMN message VARCHAR(255) NULL")
        conn.commit()
        cursor.close()
    except Exception as err:  # noqa: BLE001 - mirrors ensure_login_columns: warn, don't crash the app
        print(f"[Donation Schema Setup Warning]: {err}")
    finally:
        if conn and conn.is_connected():
            conn.close()


def files_of(row):
    files = row["evidence_files"] or []
    return json.loads(files) if isinstance(files, (str, bytes, bytearray)) else files


def donation(cur, ident, lock=False):
    cur.execute("SELECT d.*, u.email, u.username FROM donations d JOIN users u ON u.user_id=d.user_id "
                "WHERE d.donation_id=%s" + (" FOR UPDATE" if lock else ""), (ident,))
    row = cur.fetchone()
    if not row or (g.account["role"] != "admin" and row["user_id"] != g.account["user_id"]):
        raise NotFound("Donation not found.")
    return row


def notify(cur, ident, kind, title, message, recipient=None, voucher=False):
    fields = "notifications (recipient_id, type, title, message, reference_id, has_voucher, is_read, created_at)"
    values = (kind, title, message, ident, int(voucher), now())
    if recipient is None:
        cur.execute(f"INSERT INTO {fields} SELECT user_id,%s,%s,%s,%s,%s,0,%s FROM users "
                    "WHERE role='admin' AND status='active'", values)
    else:
        cur.execute(f"INSERT INTO {fields} VALUES (%s,%s,%s,%s,%s,%s,0,%s)", (recipient, *values))


@donations_bp.get("/api/donations")
@donations_bp.get("/api/admin/donations")
def list_donations():
    admin = request.path.startswith("/api/admin/")
    sql = ("SELECT d.donation_id,d.status,d.amount,d.currency,d.created_at,d.voucher_no,u.username "
           "FROM donations d JOIN users u ON u.user_id=d.user_id")
    with database() as cur:
        cur.execute(sql + ("" if admin else " WHERE d.user_id=%s") + " ORDER BY d.donation_id DESC",
                    () if admin else (g.account["user_id"],))
        return jsonify(donations=cur.fetchall(), name=g.account["username"] or g.account["email"],
                       email=g.account["email"])


@donations_bp.get("/api/donations/<int:ident>")
def get_donation(ident):
    with database() as cur:
        row = donation(cur, ident)
    files = files_of(row)
    row["receipt_image"] = bool(row["receipt_image"])
    row["evidence_files"] = [{"name": item["name"]} for item in files]
    return jsonify(row)


@contextmanager
def staged_uploads():
    keys = []
    try:
        yield keys
    except Exception:
        for key in keys:
            try:
                discard_proof(key)
            except Exception:
                current_app.logger.exception("Could not remove uncommitted donation proof")
        raise


@donations_bp.post("/api/donations")
def submit():
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    provider = request.form.get("provider")
    amount_text = request.form.get("amount", "").strip()
    reference = note(request.form.get("reference", ""), 255).upper()
    message = note(request.form.get("note", ""), 255)
    if provider not in PROVIDERS or not reference:
        raise BadRequest("Choose a payment app and enter the transaction reference.")
    if not re.fullmatch(r"[0-9]{1,10}", amount_text) or int(amount_text) <= 0:
        raise BadRequest("Enter a positive whole MMK amount up to 9,999,999,999.")
    amount = Decimal(amount_text)
    equivalent = (amount / DEMO_MMK_PER_USD).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    receipt = request.files.get("receipt")
    if not receipt:
        raise BadRequest("Attach the payment screenshot.")
    proof = read_proof(receipt, False)
    with staged_uploads() as keys:
        keys.append(store_proof(proof))
        with database() as cur:
            try:
                cur.execute("""INSERT INTO donations
                    (user_id,payment_method,mm_provider,amount,currency,amount_usd_equiv,transaction_ref,
                     receipt_image,donor_note,status,created_at) VALUES (%s,'mm_qr',%s,%s,'MMK',%s,%s,%s,%s,'pending',%s)""",
                            (g.account["user_id"], provider, amount, equivalent, reference, keys[0], message, now()))
            except IntegrityError as error:
                if error.errno == 1062:
                    raise Conflict("This transaction reference has already been submitted.") from error
                raise
            ident = cur.lastrowid
            notify(cur, ident, "donation_pending", "MM QR payment awaiting review",
                   f"{amount:,} MMK from {g.account['username'] or 'a learner'}.")
    return jsonify(donation_id=ident, status="pending"), 201


def evidence_allowed(row):
    if row["user_id"] != g.account["user_id"]:
        raise NotFound("Donation not found.")
    if row["status"] != "awaiting_evidence" or row["evidence_submitted_at"]:
        raise Conflict("The evidence form for this donation is closed.")


@donations_bp.post("/api/donations/<int:ident>/evidence")
def add_evidence(ident):
    with database() as cur:
        evidence_allowed(donation(cur, ident))
    message = note(request.form.get("note", ""), 4000)
    files = [f for f in request.files.getlist("files") if f.filename]
    if len(files) > 4 or not (message or files):
        raise BadRequest("Add a note or up to four evidence files.")
    proofs = [(read_proof(f, True), f.filename.rsplit("/", 1)[-1][:180]) for f in files]
    with staged_uploads() as keys:
        records = []
        for proof, name in proofs:
            keys.append(store_proof(proof))
            records.append({"key": keys[-1], "name": name})
        with database() as cur:
            evidence_allowed(donation(cur, ident, lock=True))
            cur.execute("""UPDATE donations SET status='evidence_received', evidence_note=%s,
                        evidence_files=%s,evidence_submitted_at=%s WHERE donation_id=%s""",
                        (message, json.dumps(records), now(), ident))
            notify(cur, ident, "donation_evidence", "New payment evidence", f"Donation #{ident} is ready for final review.")
    return jsonify(status="evidence_received")


@donations_bp.get("/api/donations/<int:ident>/proof/<int:slot>")
def download_proof(ident, slot):
    with database() as cur:
        row = donation(cur, ident)
    keys = [row["receipt_image"], *(f["key"] for f in files_of(row))]
    if slot >= len(keys) or not keys[slot] or not keys[slot].startswith("signrest/donation-proofs/"):
        raise NotFound("Proof file unavailable.")
    preview = slot == 0 and request.args.get("preview") == "1" and keys[0].lower().endswith((".jpg", ".jpeg", ".png"))
    return redirect(proof_download(keys[slot], attachment=not preview))


@donations_bp.get("/api/donations/<int:ident>/voucher")
def view_voucher(ident):
    with database() as cur:
        row = donation(cur, ident)
    if row["status"] != "confirmed" or not row["voucher_no"]:
        raise NotFound("The voucher is available after confirmation.")
    return send_file(io.BytesIO(voucher_pdf(row)), mimetype="application/pdf",
                     download_name="Signrest-donation-voucher.pdf")


def decision_message(row):
    if row["status"] == "confirmed":
        thanks = (row.get("message") or "").strip() or VOUCHER_DEFAULT_MESSAGE
        return "Donation confirmed", thanks
    if row["status"] == "awaiting_evidence":
        return "More payment evidence requested", row["evidence_request_reason"]
    return "Donation review complete", row["review_note"]


def deliver_decision(row):
    title, message = decision_message(row)
    base = (os.getenv("SIGNREST_PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL") or "http://127.0.0.1:5000").rstrip("/")
    link = f"{base}/home?page=donation&donation={row['donation_id']}"
    action = "Add evidence" if row["status"] == "awaiting_evidence" else "View donation"
    try:
        attachment = None
        if row["status"] == "confirmed":
            attachment = ("Signrest-donation-voucher.pdf", voucher_pdf(row))
        ok, _ = send_email(row["email"], "Signrest · " + title,
                           f"<h2>{escape(title)}</h2><p>{escape(message)}</p>"
                           f'<p><a href="{escape(link, quote=True)}">{action}</a></p>',
                           f"{message}\n{action}: {link}", pdf_attachment=attachment)
        return ok
    except Exception:
        current_app.logger.exception("Donation email could not be delivered")
        return False


@donations_bp.post("/api/admin/donations/<int:ident>/review")
def review(ident):
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        raise BadRequest("Invalid review request.")
    action = body.get("action")
    reason = note(body.get("reason", ""), 255 if action == "reject" else 500)
    thanks = note(body.get("message", ""), 255) if action == "confirm" else ""
    if action not in ("confirm", "request_evidence", "reject") or (action != "confirm" and not reason):
        raise BadRequest("Choose a review action and supply a reason when required.")
    with database() as cur:
        row = donation(cur, ident, lock=True)
        allowed = {"pending": ("confirm", "request_evidence"), "evidence_received": ("confirm", "reject")}
        if row["payment_method"] != "mm_qr" or action not in allowed.get(row["status"], ()):
            raise Conflict("This donation has already been reviewed or needs a different action.")
        admin = g.account["user_id"]
        when = now()
        if action == "request_evidence":
            cur.execute("""UPDATE donations SET status='awaiting_evidence',evidence_requested_by=%s,
                        evidence_requested_at=%s,evidence_request_reason=%s WHERE donation_id=%s""",
                        (admin, when, reason, ident))
        elif action == "confirm":
            voucher = "SR-" + uuid4().hex[:20].upper()
            cur.execute("""UPDATE donations SET status='confirmed',confirmed_at=%s,reviewed_at=%s,
                        reviewed_by=%s,voucher_no=%s,message=%s WHERE donation_id=%s""",
                        (when, when, admin, voucher, thanks or VOUCHER_DEFAULT_MESSAGE, ident))
        else:
            cur.execute("""UPDATE donations SET status='rejected',reviewed_by=%s,reviewed_at=%s,review_note=%s
                        WHERE donation_id=%s""", (admin, when, reason, ident))
        row = donation(cur, ident)
        title, message = decision_message(row)
        notify(cur, ident, "donation_" + row["status"], title, message, row["user_id"], action == "confirm")
    return jsonify(status=row["status"], email_sent=deliver_decision(row))


@donations_bp.post("/api/admin/donations/<int:ident>/email")
def resend(ident):
    with database() as cur:
        row = donation(cur, ident)
    if row["status"] not in ("awaiting_evidence", "confirmed", "rejected"):
        raise Conflict("There is no review email for this status.")
    return jsonify(email_sent=deliver_decision(row))


@donations_bp.get("/api/notifications")
def inbox():
    with database() as cur:
        cur.execute("""SELECT notification_id,type,title,message,reference_id,has_voucher,is_read,created_at
                    FROM notifications WHERE recipient_id=%s ORDER BY notification_id DESC""", (g.account["user_id"],))
        return jsonify(notifications=cur.fetchall())


@donations_bp.get("/api/notifications/unread")
def unread():
    with database() as cur:
        cur.execute("SELECT COUNT(*) AS total FROM notifications WHERE recipient_id=%s AND is_read=0",
                    (g.account["user_id"],))
        return jsonify(count=cur.fetchone()["total"])


@donations_bp.post("/api/notifications/<int:ident>/read")
def mark_read(ident):
    with database() as cur:
        cur.execute("UPDATE notifications SET is_read=1 WHERE notification_id=%s AND recipient_id=%s",
                    (ident, g.account["user_id"]))
    return jsonify(ok=True)
