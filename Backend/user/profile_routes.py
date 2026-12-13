import os
import re
import time
import secrets
from datetime import datetime, timedelta, timezone
from flask import Blueprint, request, jsonify, session, send_from_directory
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config.cloudinary import upload_to_cloudinary
from config.database import get_db_connection
from config.mailer import send_otp_email
from login_signup_pages.login_process import LOCKOUT_HOURS, MAX_LOGIN_ATTEMPTS

user_profile_bp = Blueprint("user_profile_bp", __name__)

EMAIL_REGEX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
OTP_TTL_SECONDS = 600  # 10 minutes


def _current_user_id():
    return session.get("user_id")


def _upload_folder():
    base_dir = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "Front-end",
            "assets",
            "uploads",
            "profiles",
        )
    )
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def _format_user_row(row):
    return {
        "user_id": row["user_id"],
        "username": row["username"] or "",
        "email": row["email"] or "",
        "profile_photo": row["profile_photo"] or "/assets/images/default_avatar.png",
        "role": row["role"],
        "status": row["status"],
    }


@user_profile_bp.route("/assets/uploads/profiles/<path:filename>")
def serve_profile_photo(filename):
    return send_from_directory(_upload_folder(), filename)


@user_profile_bp.route("/api/profile", methods=["GET"])
def get_profile():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Not authenticated."}), 401

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cur:
            cur.execute(
                """
                SELECT user_id, username, email, profile_photo, role, status
                FROM users
                WHERE user_id = %s
                LIMIT 1
                """,
                (user_id,),
            )
            row = cur.fetchone()
            if not row:
                return jsonify({"error": "User not found."}), 404
            return jsonify({"user": _format_user_row(row)})
    finally:
        conn.close()


def _verify_current_password(cur, user_id, password):
    cur.execute(
        """SELECT password_hash, failed_login_attempts, locked_until FROM users
           WHERE user_id = %s FOR UPDATE""",
        (user_id,),
    )
    user = cur.fetchone()
    if not user:
        return "User profile not found.", 404

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    locked_until = user["locked_until"]
    if locked_until and now < locked_until:
        return "Too many attempts. Use Forgot password to reset it or try again later.", 423

    attempts = 0 if locked_until else user["failed_login_attempts"] or 0
    if not check_password_hash(str(user["password_hash"] or ""), password):
        attempts += 1
        lock_until = now + timedelta(hours=LOCKOUT_HOURS) if attempts >= MAX_LOGIN_ATTEMPTS else None
        cur.execute(
            "UPDATE users SET failed_login_attempts = %s, locked_until = %s WHERE user_id = %s",
            (attempts, lock_until, user_id),
        )
        if lock_until:
            return "Current password is incorrect. Use Forgot password to reset it or try again later.", 423
        return "Current password is incorrect.", 401

    if attempts or locked_until:
        cur.execute(
            "UPDATE users SET failed_login_attempts = 0, locked_until = NULL WHERE user_id = %s",
            (user_id,),
        )
    return None


@user_profile_bp.route("/api/profile/check-current-password", methods=["POST"])
def check_current_password():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"success": False, "message": "Authentication required."}), 401

    data = request.get_json(silent=True)
    password = data.get("current_password") if isinstance(data, dict) else None
    if not isinstance(password, str) or not password:
        return jsonify({"success": False, "message": "Enter your current password."}), 400

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cur:
            error = _verify_current_password(cur, user_id, password)
            conn.commit()
        if error:
            message, status = error
            return jsonify({"success": False, "message": message}), status
        return jsonify({"success": True}), 200
    finally:
        conn.close()


@user_profile_bp.route("/api/profile/change-password", methods=["POST"])
def change_user_password():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"success": False, "message": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    current_password = data.get("current_password")
    new_password = data.get("new_password")
    confirm_password = data.get("confirm_password")
    if (not isinstance(current_password, str) or not current_password
            or not isinstance(new_password, str) or not new_password
            or not isinstance(confirm_password, str) or not confirm_password):
        return jsonify({"success": False, "message": "Please complete all password fields."}), 400
    if len(new_password) < 8:
        return jsonify({"success": False, "message": "New password must contain at least 8 characters."}), 400
    if not re.search(r"[A-Z]", new_password):
        return jsonify({"success": False, "message": "New password must contain at least one uppercase letter."}), 400
    if not re.search(r"[0-9]", new_password):
        return jsonify({"success": False, "message": "New password must contain at least one number."}), 400
    if not re.search(r"[^A-Za-z0-9]", new_password):
        return jsonify({"success": False, "message": "New password must contain at least one special character."}), 400
    if new_password != confirm_password:
        return jsonify({"success": False, "message": "New password and confirmation do not match."}), 400
    if current_password == new_password:
        return jsonify({"success": False, "message": "Your new password must be different from your current password."}), 400

    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor(dictionary=True) as cur:
            error = _verify_current_password(cur, user_id, current_password)
            if error:
                conn.commit()
                message, status = error
                return jsonify({"success": False, "message": message, "field": "current_password"}), status
            cur.execute(
                "UPDATE users SET password_hash = %s, updated_at = %s WHERE user_id = %s",
                (generate_password_hash(new_password), datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"), user_id),
            )
            conn.commit()
        return jsonify({"success": True, "message": "Password updated successfully."}), 200
    except Exception:
        if conn:
            conn.rollback()
        return jsonify({"success": False, "message": "Could not update password."}), 500
    finally:
        if conn:
            conn.close()


@user_profile_bp.route("/api/profile/update", methods=["POST"])
def update_profile():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Not authenticated."}), 401

    username = (request.form.get("username") or "").strip()
    new_email = (request.form.get("email") or "").strip().lower()
    photo_file = request.files.get("profile_photo")

    if not username:
        return jsonify({"error": "Name cannot be empty."}), 400
    if len(username) > 100:
        return jsonify({"error": "Name must be 100 characters or fewer."}), 400
    if not new_email or not EMAIL_REGEX.match(new_email) or len(new_email) > 255:
        return jsonify({"error": "Please enter a valid email address."}), 400

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cur:
            cur.execute(
                "SELECT user_id, username, email, profile_photo, role, status FROM users WHERE user_id = %s LIMIT 1",
                (user_id,),
            )
            current_user = cur.fetchone()
            if not current_user:
                return jsonify({"error": "User not found."}), 404

            # Check duplicate username for other users
            cur.execute(
                "SELECT user_id FROM users WHERE username = %s AND user_id <> %s LIMIT 1",
                (username, user_id),
            )
            if cur.fetchone():
                return jsonify({"error": "That name is already taken by another account."}), 409

            # Check duplicate email for other users (her own current email is allowed)
            current_email = (current_user["email"] or "").strip().lower()
            email_changed = new_email != current_email
            if email_changed:
                cur.execute(
                    "SELECT user_id FROM users WHERE LOWER(email) = %s AND user_id <> %s LIMIT 1",
                    (new_email, user_id),
                )
                if cur.fetchone():
                    return jsonify({"error": "This email is already registered to another account."}), 409

            # Handle optional profile photo upload
            photo_url = current_user["profile_photo"]
            if photo_file and photo_file.filename:
                safe_name = secure_filename(photo_file.filename)
                ext = os.path.splitext(safe_name)[1].lower()
                if ext not in ALLOWED_IMAGE_EXTS:
                    return jsonify({"error": "Unsupported image format. Use PNG, JPG, WEBP, or GIF."}), 400
                try:
                    photo_url = upload_to_cloudinary(photo_file.stream, folder="profiles", filename=safe_name,
                                                     resource_type="image")
                except (OSError, RuntimeError, ValueError):
                    return jsonify({"error": "Could not upload your profile photo. Please try again."}), 503

            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                """
                UPDATE users
                SET username = %s, profile_photo = %s, updated_at = %s
                WHERE user_id = %s
                """,
                (username, photo_url, now, user_id),
            )
            conn.commit()
            session["username"] = username
            session["profile_photo"] = photo_url

            cur.execute(
                "SELECT user_id, username, email, profile_photo, role, status FROM users WHERE user_id = %s LIMIT 1",
                (user_id,),
            )
            updated_row = cur.fetchone()

            if email_changed:
                otp_code = f"{secrets.randbelow(1000000):06d}"
                session.pop("profile_email_otp", None)
                mail_sent, mail_message = send_otp_email(
                    to_email=new_email,
                    otp_code=otp_code,
                    purpose="profile_update",
                    recipient_name=username,
                )
                if not mail_sent:
                    return jsonify({
                        "error": f"Could not send verification email: {mail_message}"
                    }), 500

                session["profile_email_otp"] = {
                    "user_id": user_id,
                    "new_email": new_email,
                    "code": otp_code,
                    "expires_at": time.time() + OTP_TTL_SECONDS,
                }

                return jsonify({
                    "otp_required": True,
                    "message": f"Verification code sent to {new_email}.",
                    "user": _format_user_row(updated_row),
                })

            return jsonify({
                "otp_required": False,
                "user": _format_user_row(updated_row),
            })
    finally:
        conn.close()


@user_profile_bp.route("/api/profile/verify-email-otp", methods=["POST"])
def verify_profile_email_otp():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Not authenticated."}), 401

    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    code = (payload.get("otp") or "").strip()

    pending = session.get("profile_email_otp")
    if not pending or pending.get("user_id") != user_id:
        return jsonify({"error": "No pending email verification found. Please save your email again."}), 400

    if time.time() > pending.get("expires_at", 0):
        session.pop("profile_email_otp", None)
        return jsonify({"error": "The OTP has expired. Click Resend OTP to get a new code."}), 400

    if email != pending.get("new_email") or code != pending.get("code"):
        return jsonify({"error": "Incorrect verification code. Please check your email and try again."}), 400

    conn = get_db_connection()
    try:
        with conn.cursor(dictionary=True) as cur:
            # Re-verify uniqueness right before committing
            cur.execute(
                "SELECT user_id FROM users WHERE LOWER(email) = %s AND user_id <> %s LIMIT 1",
                (email, user_id),
            )
            if cur.fetchone():
                return jsonify({"error": "This email is already registered to another account."}), 409

            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                "UPDATE users SET email = %s, updated_at = %s WHERE user_id = %s",
                (email, now, user_id),
            )
            conn.commit()
            session.pop("profile_email_otp", None)
            session["user_email"] = email

            cur.execute(
                "SELECT user_id, username, email, profile_photo, role, status FROM users WHERE user_id = %s LIMIT 1",
                (user_id,),
            )
            updated_row = cur.fetchone()
            return jsonify({"user": _format_user_row(updated_row)})
    finally:
        conn.close()
