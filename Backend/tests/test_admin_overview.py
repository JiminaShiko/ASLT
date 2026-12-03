import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import patch

from flask import Flask

from admin.overview import admin_overview_bp


class FakeCursor:
    def __init__(self, activity_date, with_donations=True):
        self.activity_date = activity_date
        self.with_donations = with_donations
        self.result = None
        self.closed = False
        self.calls = []

    def execute(self, query, params=None):
        self.calls.append((query, params))
        if "AS total_users" in query:
            self.result = (4, 8, 2, 1)
        elif "GROUP BY DATE(searched_at), search_type" in query:
            self.result = [
                (self.activity_date, "webcam_letters", 2),
                (self.activity_date, "upload", 1),
                (self.activity_date, "text", 2),
            ]
        elif "FROM donations" in query:
            self.result = [
                (self.activity_date, "stripe", Decimal("13.57"), 2),
                (self.activity_date, "mm_qr", Decimal("25600.00"), 1),
            ] if self.with_donations else []
        elif "FROM feedbacks f" in query:
            self.result = [
                (
                    9, "Sam", 5, None, "Helpful", "pending", datetime(2026, 11, 20, 12, 0),
                )
            ] if params == ("feedback",) else [
                (10, "Alex", None, "Payment question", "Could you help?", "pending", datetime(2026, 11, 21, 12, 0))
            ]
        else:
            raise AssertionError("Unexpected query: " + query)

    def fetchone(self):
        return self.result

    def fetchall(self):
        return self.result

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, with_donations=True):
        today = datetime.now(timezone.utc).date()
        self.cursor_instance = FakeCursor(today - timedelta(days=6), with_donations)
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


class AdminOverviewTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        self.app.register_blueprint(admin_overview_bp)
        self.client = self.app.test_client()

    def test_requires_an_admin_session(self):
        response = self.client.get("/api/admin/overview")
        self.assertEqual(response.status_code, 401)

        with self.client.session_transaction() as browser_session:
            browser_session["user_email"] = "user@example.test"
            browser_session["user_role"] = "user"
        response = self.client.get("/api/admin/overview")
        self.assertEqual(response.status_code, 403)

    @patch("admin.overview.get_db_connection")
    def test_returns_expected_overview_payload(self, get_connection):
        connection = FakeConnection()
        get_connection.return_value = connection
        with self.client.session_transaction() as browser_session:
            browser_session["user_email"] = "admin@example.test"
            browser_session["user_role"] = "admin"
            browser_session["username"] = "Admin"

        response = self.client.get("/api/admin/overview?days=7")

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["admin_name"], "Admin")
        self.assertEqual(
            data["totals"],
            {
                "users": 4,
                "translations": 8,
                "active_sessions": 2,
                "pending_feedback": 1,
            },
        )
        self.assertEqual(len(data["activity"]), 7)
        self.assertEqual(data["activity"][0]["sign_to_text"], 3)
        self.assertEqual(data["activity"][0]["text_to_sign"], 2)
        self.assertEqual(data["activity"][1]["sign_to_text"], 0)
        income = data["donation_income"]
        self.assertEqual([day["date"] for day in income], [day["date"] for day in data["activity"]])
        self.assertEqual(income[0], {
            "date": data["activity"][0]["date"], "stripe_usd_minor": 1357, "mmk_minor": 2560000, "confirmed": 3,
        })
        self.assertEqual(income[1], {
            "date": data["activity"][1]["date"], "stripe_usd_minor": 0, "mmk_minor": 0, "confirmed": 0,
        })
        self.assertNotIn("login_activity", data)
        self.assertEqual([row["user_name"] for row in data["recent_feedback"]], ["Sam"])
        self.assertEqual([row["subject"] for row in data["recent_messages"]], ["Payment question"])
        recent_queries = [
            (query, params) for query, params in connection.cursor_instance.calls if "FROM feedbacks f" in query
        ]
        self.assertEqual([params for _, params in recent_queries], [("feedback",), ("contact",)])
        self.assertTrue(all("f.kind = %s" in query and "LIMIT 5" in query for query, _ in recent_queries))
        self.assertTrue(
            any(
                "kind = 'feedback' AND status IN" in query and params == ("pending", "new")
                for query, params in connection.cursor_instance.calls
            )
        )
        self.assertIn("COUNT(*) FROM search_history", connection.cursor_instance.calls[0][0])
        donation_query, bounds = next(
            (query, params) for query, params in connection.cursor_instance.calls if "FROM donations" in query
        )
        self.assertIn("status = 'confirmed'", donation_query)
        self.assertIn("confirmed_at >= %s AND confirmed_at < %s", donation_query)
        self.assertIn("payment_method = 'stripe' AND currency = 'USD'", donation_query)
        self.assertIn("payment_method = 'mm_qr' AND currency = 'MMK'", donation_query)
        self.assertEqual((bounds[1] - bounds[0]).days, 7)
        self.assertTrue(connection.cursor_instance.closed)
        self.assertTrue(connection.closed)

    @patch("admin.overview.get_db_connection")
    def test_zero_fills_donation_income_when_no_donations_are_confirmed(self, get_connection):
        get_connection.return_value = FakeConnection(with_donations=False)
        with self.client.session_transaction() as browser_session:
            browser_session["user_email"] = "admin@example.test"
            browser_session["user_role"] = "admin"

        response = self.client.get("/api/admin/overview?days=30")

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(len(data["donation_income"]), 30)
        self.assertTrue(
            all(day["stripe_usd_minor"] == day["mmk_minor"] == day["confirmed"] == 0
                for day in data["donation_income"])
        )

    @patch("admin.overview.get_db_connection")
    def test_database_failure_returns_error_instead_of_empty_data(self, get_connection):
        get_connection.side_effect = RuntimeError("database unavailable")
        with self.client.session_transaction() as browser_session:
            browser_session["user_email"] = "admin@example.test"
            browser_session["user_role"] = "admin"

        response = self.client.get("/api/admin/overview")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"message": "Could not load overview"})


if __name__ == "__main__":
    unittest.main()
