import unittest
from unittest.mock import patch

from flask import Flask

from config.mailer.mail_service import send_otp_email as send_otp_email_message
from login_signup_pages.profile_process import profile_bp as profile_setup_bp
from user.profile_routes import user_profile_bp


class FakeCursor:
    def __init__(self):
        self.row = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, _params=None):
        if "SELECT user_id, username, email, profile_photo, role, status" in query:
            self.row = {
                "user_id": 42,
                "username": "User",
                "email": "old@example.test",
                "profile_photo": None,
                "role": "user",
                "status": "active",
            }
        elif query.lstrip().startswith("SELECT"):
            self.row = None

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self):
        self.cursor_instance = FakeCursor()
        self.committed = False
        self.closed = False

    def cursor(self, **_kwargs):
        return self.cursor_instance

    def commit(self):
        self.committed = True

    def close(self):
        self.closed = True


class UserProfileRoutesTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        self.app.register_blueprint(profile_setup_bp)
        self.app.register_blueprint(user_profile_bp)
        self.client = self.app.test_client()

    def authenticate(self):
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 42

    def test_profile_api_routes_register_alongside_profile_setup(self):
        paths = {rule.rule for rule in self.app.url_map.iter_rules()}

        self.assertIn("/api/profile/setup", paths)
        self.assertIn("/api/profile", paths)
        self.assertIn("/api/profile/update", paths)
        self.assertIn("/api/profile/verify-email-otp", paths)

    @patch("user.profile_routes.send_otp_email", return_value=(False, "mail unavailable"))
    @patch("user.profile_routes.get_db_connection")
    def test_failed_otp_delivery_is_reported_without_pending_otp(
        self, get_connection, send_otp_email
    ):
        connection = FakeConnection()
        get_connection.return_value = connection
        self.authenticate()

        response = self.client.post(
            "/api/profile/update",
            data={"username": "Updated User", "email": "new@example.test"},
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.get_json()["error"],
            "Could not send verification email: mail unavailable",
        )
        send_otp_email.assert_called_once()
        self.assertEqual(send_otp_email.call_args.kwargs["purpose"], "profile_update")
        self.assertTrue(connection.closed)
        with self.client.session_transaction() as browser_session:
            self.assertNotIn("profile_email_otp", browser_session)
            self.assertEqual(browser_session["username"], "Updated User")

    @patch("config.mailer.mail_service.send_email", return_value=(True, "sent"))
    def test_profile_update_otp_uses_email_verification_template(self, send_email):
        send_otp_email_message(
            to_email="new@example.test",
            otp_code="123456",
            purpose="profile_update",
        )

        message = send_email.call_args.kwargs
        self.assertEqual(message["subject"], "Signrest — Verify Your Email Address")
        self.assertIn("Email Verification OTP", message["html_body"])


if __name__ == "__main__":
    unittest.main()
