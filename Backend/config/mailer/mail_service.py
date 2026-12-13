import os
import smtplib
from email.mime.application import MIMEApplication
from email.message import EmailMessage
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from html import escape
from pathlib import Path
from config.environment import load_environment

load_environment()


def _get_required_env(key: str) -> str:
    """Read a required environment variable or raise."""
    val = os.getenv(key, "").strip().strip('"').strip("'")
    if not val:
        raise ValueError(f"Missing required environment variable: {key}")
    return val


def send_email(
    to_email: str,
    subject: str,
    html_body: str,
    plain_body: str = "",
    inline_images: dict[str, Path] | None = None,
    pdf_attachment: tuple[str, bytes] | None = None,
    attachments: list[tuple[str, bytes, str]] | None = None,
    reply_to: str | None = None,
) -> tuple[bool, str]:
    """Send one SMTP email using host/credential settings from the environment."""
    try:
        smtp_host = _get_required_env("MAIL_SERVER")
        smtp_port = int(_get_required_env("MAIL_PORT"))
        smtp_user = _get_required_env("MAIL_USERNAME")
        smtp_pass = _get_required_env("MAIL_PASSWORD").replace(" ", "")
        sender_name = _get_required_env("MAIL_SENDER_NAME")
        use_tls_env = os.getenv("MAIL_USE_TLS", "").strip().lower()
        use_tls = (use_tls_env == "true") or (smtp_port == 587 and use_tls_env != "false")
    except ValueError as env_err:
        print(f"[Mailer Config Error]: {env_err}")
        return False, str(env_err)

    msg_root = MIMEMultipart("mixed" if pdf_attachment or attachments else "related")
    msg_root["Subject"] = subject
    msg_root["From"] = formataddr((sender_name, smtp_user))
    msg_root["To"] = to_email
    if reply_to:
        msg_root["Reply-To"] = reply_to

    msg_alternative = MIMEMultipart("alternative")
    msg_root.attach(msg_alternative)

    if plain_body:
        msg_alternative.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg_alternative.attach(MIMEText(html_body, "html", "utf-8"))

    if inline_images:
        for cid_name, img_path in inline_images.items():
            if img_path and img_path.is_file():
                with open(img_path, "rb") as f:
                    img_part = MIMEImage(f.read())
                    img_part.add_header("Content-ID", f"<{cid_name}>")
                    img_part.add_header("Content-Disposition", "inline", filename=img_path.name)
                    msg_root.attach(img_part)

    for filename, data, mime in attachments or []:
        main, sub = mime.split("/", 1)
        part = EmailMessage()
        part.set_content(data, maintype=main, subtype=sub)
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg_root.attach(part)

    if pdf_attachment:
        filename, data = pdf_attachment
        part = MIMEApplication(data, _subtype="pdf")
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg_root.attach(part)

    try:
        if smtp_port == 465 and not use_tls:
            server = smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20)
        else:
            server = smtplib.SMTP(smtp_host, smtp_port, timeout=20)
            server.ehlo()
            if use_tls:
                server.starttls()
                server.ehlo()

        with server:
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, [to_email], msg_root.as_string())

        print(f"[Mailer Success]: Email sent to {to_email}")
        return True, "Email sent successfully."
    except Exception as err:
        print(f"[Mailer Error] ({smtp_host}:{smtp_port} as {smtp_user}): {err}")
        return False, f"Failed to send email: {err}"


def send_otp_email(
    to_email: str,
    otp_code: str,
    purpose: str = "signup",
    recipient_name: str | None = None,
) -> tuple[bool, str]:
    """Send a minimal email with the code type, recipient, and selectable code."""
    recipient = (recipient_name or "").strip() or to_email
    normalized_purpose = (purpose or "signup").strip().lower()

    if normalized_purpose == "resend":
        label = "Resent OTP"
        subject = "Signrest — Your Resent OTP Code"
    elif normalized_purpose == "profile_update":
        label = "Email Verification OTP"
        subject = "Signrest — Verify Your Email Address"
    elif normalized_purpose in ("reset_password", "forgot_password"):
        label = "Password Reset OTP"
        subject = "Signrest — Password Reset OTP"
    elif normalized_purpose == "login":
        label = "Login OTP"
        subject = "Signrest — Login Verification OTP"
    else:
        label = "Sign Up OTP"
        subject = "Welcome to Signrest — Your Sign Up OTP"

    html_body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(label)}</title>
</head>
<body style="margin:0;background:#ffffff;color:#294633;font-family:Nunito,'Trebuchet MS',Arial,sans-serif">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" bgcolor="#ffffff">
    <tr><td align="center" style="padding:26px 16px">
      <h1 style="margin:0 0 8px;color:#3c5c40;font-family:Nunito,'Arial Rounded MT Bold','Trebuchet MS',sans-serif;font-size:24px;font-weight:900;letter-spacing:-.55px;line-height:1.25">{escape(label)}</h1>
      <p style="margin:0 0 14px;font-size:15px;font-weight:700;color:#606b50;overflow-wrap:anywhere">To: <strong style="color:#36543d">{escape(recipient)}</strong></p>
      <p style="margin:0;color:#27442f;font-family:Nunito,'Arial Rounded MT Bold','Trebuchet MS',sans-serif;font-size:36px;font-weight:900;letter-spacing:5px;line-height:1.2">{escape(otp_code)}</p>
    </td></tr>
  </table>
</body>
</html>"""
    return send_email(
        to_email=to_email,
        subject=subject,
        html_body=html_body,
        plain_body=f"{label}\nTo: {recipient}\n{otp_code}",
    )
