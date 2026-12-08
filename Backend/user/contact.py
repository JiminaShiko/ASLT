"""Authenticated contact messages stored with feedback and delivered by SMTP."""
import json
from uuid import UUID

from flask import Blueprint, jsonify, render_template_string, request, session
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import realtime
from config.database import get_db_connection
from config.mailer.mail_service import send_email
from user.donation_files import read_proof
from user.feedback import admin_ids, announce, deliver

contact_bp = Blueprint("contact", __name__)

CONTACT_EMAIL = """
<!doctype html>
<html lang="en">
<body style="margin:0;background:#e7ecdf;color:#263d2a;font-family:Arial,sans-serif">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#e7ecdf">
    <tr><td align="center" style="padding:28px 12px">
      <table role="presentation" width="100%" cellspacing="0" cellpadding="0"
             style="max-width:580px;background:#fffdf4;border:1px solid #bfcbb5;border-radius:12px;overflow:hidden">
        <tr><td style="background:#2f5039;color:#fffdf4;padding:22px 24px">
          <p style="margin:0 0 5px;font-size:12px;font-weight:bold;letter-spacing:2px">SIGNREST</p>
          <h1 style="margin:0;font:normal 27px Georgia,serif">New contact message</h1>
        </td></tr>
        <tr><td style="padding:24px;word-wrap:break-word;word-break:break-word">
          <p style="margin:0 0 7px;color:#54644f;font-size:13px"><strong>From</strong> {{ sender }}</p>
          <h2 style="margin:0 0 17px;font:normal 23px Georgia,serif">{{ subject }}</h2>
          <p style="margin:0;padding:16px;background:#f1f3e7;border-left:3px solid #6f8a65;font-size:15px;line-height:1.55">{% for line in message_lines %}{{ line }}{% if not loop.last %}<br>{% endif %}{% endfor %}</p>
          {% if filenames %}
          <p style="margin:20px 0 6px;font-size:13px"><strong>Attachments</strong></p>
          <ul style="margin:0;padding-left:20px;font-size:14px;line-height:1.6">
            {% for filename in filenames %}<li>{{ filename }}</li>{% endfor %}
          </ul>
          {% endif %}
        </td></tr>
        <tr><td style="padding:14px 24px;border-top:1px solid #dce3d5;color:#54644f;font-size:13px">
          Reply to this email to respond to the sender.
        </td></tr>
      </table>
    </td></tr>
  </table>
</body>
</html>
"""


@contact_bp.post("/api/contact")
def contact():
    uid = session.get("user_id")
    if not uid:
        return jsonify(error="Please sign in to contact Signrest."), 401
    if request.headers.get("X-Signrest-Request") != "contact":
        return jsonify(error="Use the contact form to send your message."), 403
    request.max_content_length = 13 * 1024 * 1024
    try:
        subject = request.form.get("subject", "").strip()
        message = request.form.get("message", "").strip()
        token = str(UUID(request.form.get("token", "")))
        if not 1 <= len(subject) <= 150 or not 1 <= len(message) <= 5000 or any(c in subject for c in "\r\n"):
            raise BadRequest("Enter a subject and a message within the limits.")
        files = [f for f in request.files.getlist("files") if f.filename]
        if len(files) > 3:
            raise BadRequest("Choose up to three attachments.")
        attachments = []
        for file in files:
            data, ext = read_proof(file, True)
            filename = secure_filename(file.filename or "").rsplit(".", 1)[0][:90] or "attachment"
            attachments.append((f"{filename}.{ext}", data, {"jpg":"image/jpeg","png":"image/png","pdf":"application/pdf"}[ext]))
        if sum(len(item[1]) for item in attachments) > 12 * 1024 * 1024:
            raise BadRequest("Attachments must total 12 MB or less.")
    except RequestEntityTooLarge:
        return jsonify(error="Attachments must total 12 MB or less."), 413
    except BadRequest as error:
        return jsonify(error=error.description), 400
    except ValueError:
        return jsonify(error="Please reopen the form and try again."), 400

    connection = get_db_connection()
    pushes, admins, feedback_id = [], [], None
    try:
        with connection.cursor(dictionary=True) as cur:
            cur.execute("SELECT email FROM users WHERE user_id=%s AND status='active'", (uid,))
            sender = cur.fetchone()
            if not sender:
                return jsonify(error="This account cannot send messages."), 403
            cur.execute("""INSERT INTO feedbacks
                (user_id,kind,subject,message,attachment_names,contact_token,status,created_at,updated_at)
                VALUES (%s,'contact',%s,%s,%s,%s,'sending',UTC_TIMESTAMP(),UTC_TIMESTAMP())
                ON DUPLICATE KEY UPDATE feedback_id=feedback_id""",
                (uid, subject, message, json.dumps([a[0] for a in attachments]), token))
            cur.execute("SELECT feedback_id,status FROM feedbacks WHERE user_id=%s AND contact_token=%s FOR UPDATE",
                        (uid, token))
            row = cur.fetchone()
            if row["status"] == "sending":
                email = sender["email"]
                plain = f"From {email}\nSubject: {subject}\n\n{message}"
                html_body = render_template_string(
                    CONTACT_EMAIL, sender=email, subject=subject, message_lines=message.splitlines(),
                    filenames=[filename for filename, _, _ in attachments],
                )
                ok, _ = send_email("signrest.official@gmail.com", "Signrest contact · " + subject,
                                   html_body, plain, attachments=attachments, reply_to=email)
                if not ok:
                    connection.rollback()
                    return jsonify(error="Email delivery failed. Your draft is ready to retry."), 503
                cur.execute("UPDATE feedbacks SET status='pending',updated_at=UTC_TIMESTAMP() WHERE feedback_id=%s",
                            (row["feedback_id"],))
                # Contact mail used to reach the team by email only; the admin inbox and
                # its live list need the same row the star feedback path creates.
                admins = admin_ids(cur)
                pushes = announce(cur, "contact_new", "New contact message",
                                  f"{email} · {subject}"[:180], row["feedback_id"], admins)
            connection.commit()
            feedback_id = row["feedback_id"]
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    deliver(pushes)
    realtime.publish_feedback_changed(admins, {"feedback_id": feedback_id, "kind": "contact",
                                               "action": "created"})
    return jsonify(feedback_id=feedback_id)
