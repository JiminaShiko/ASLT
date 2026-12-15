import random
from datetime import datetime

from flask import request, session


def account_disabled_message(status: str | None) -> str | None:
    status = (status or "").lower()
    if status == "banned":
        return "Sorry, you're banned from our community. For more concern, contact to admin via mail."
    if status == "inactive":
        return "This account has been deactivated. Please contact an administrator."
    return None


def queue_auth_error(message: str, mode: str) -> str:
    mode = "signup" if mode == "signup" else "login"
    session["auth_error_message"] = message
    session["auth_error_mode"] = mode
    return f"/{mode}"


def generate_otp(length: int = 6) -> str:
    return "".join(str(random.SystemRandom().randint(0, 9)) for _ in range(length))


def record_login_history(cursor, user_id: int, login_status: str, login_time: datetime) -> None:
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    ip_addr = (forwarded_for.split(",")[0].strip() or request.remote_addr or "")[:45]
    user_agent = (request.headers.get("User-Agent") or "")[:255]
    cursor.execute(
        """
        INSERT INTO login_history (
            user_id, login_time, login_status, device_info, ip_address
        )
        VALUES (%s, %s, %s, %s, %s)
        """,
        (user_id, login_time, login_status, user_agent, ip_addr),
    )


def resolve_user_id(cursor) -> int | None:
    user_id = session.get("user_id")
    if user_id:
        return int(user_id)
    user_email = session.get("user_email")
    if not user_email:
        return None
    cursor.execute("SELECT user_id FROM users WHERE email = %s", (user_email,))
    row = cursor.fetchone()
    if row:
        session["user_id"] = row[0]
        return int(row[0])
    return None