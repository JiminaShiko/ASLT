import unittest
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

from flask import Flask, g

from admin.accuracy import admin_accuracy_bp
from user.translation_log import record_translation


class FakeCursor:
    """Returns queued results, one per execute(), and records every query."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []
        self.result = None
        self.lastrowid = 42
        self.closed = False

    def execute(self, query, params=None):
        self.calls.append((query, params))
        self.result = self.results.pop(0) if self.results else None

    def fetchone(self):
        if isinstance(self.result, list):
            return self.result[0] if self.result else None
        return self.result

    def fetchall(self):
        return self.result or []

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor):
        self.cursor_instance = cursor

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        pass

    def close(self):
        pass


def fake_db(cursor):
    @contextmanager
    def _db():
        yield FakeConnection(cursor), cursor

    return _db


# One row of the registry join the evaluations endpoint now reads.
EVALUATIONS = [
    {
        "accuracy_id": 1,
        "model_key": "alphabet",
        "display_name": "ASL letters (landmark)",
        "input_type": "landmark",
        "eval_protocol": "leave-one-dataset-out",
        "total_samples": 124663,
        "correct_predictions": 85641,
        "accuracy_percentage": Decimal("68.70"),
        "evaluated_at": datetime(2026, 11, 21, 11, 18, 27),
    }
]
PREDICTIONS = [
    {
        "translation_id": 12,
        "user_name": "alex",
        "mode": "sign_to_text",
        "input_type": "webcam",
        "predicted_text": "HELLO",
        "confidence_score": Decimal("72.40"),
        "model_version": "asl_all",
        "created_at": datetime(2026, 12, 3, 9, 30),
    }
]


class AdminAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        self.app.register_blueprint(admin_accuracy_bp)
        self.client = self.app.test_client()

        @self.app.before_request
        def trusted_account():
            g.signrest_account = {"role": "admin", "status": "active"}

    def sign_in(self, role="admin"):
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 1
            browser_session["user_email"] = "admin@example.test"
            browser_session["user_role"] = role

    def test_requires_a_signed_in_admin(self):
        for path in ("/api/admin/ai/models", "/api/admin/ai/evaluations",
                     "/api/admin/ai/prediction-logs"):
            self.assertEqual(self.client.get(path).status_code, 401, path)

    def test_non_admin_is_forbidden(self):
        self.sign_in("user")
        self.assertEqual(self.client.get("/api/admin/ai/evaluations").status_code, 403)
        self.assertEqual(self.client.get("/api/admin/ai/prediction-logs").status_code, 403)

    def test_models_come_from_the_registry(self):
        self.sign_in()
        response = self.client.get("/api/admin/ai/models")
        self.assertEqual(response.status_code, 200)
        items = response.get_json()["items"]
        self.assertEqual([item["model_key"] for item in items], ["alphabet", "number", "word"])
        self.assertEqual(items[0]["display_name"], "ASL letters (landmark)")
        self.assertEqual(items[2]["input_type"], "video")

    def test_evaluations_fill_missing_models_with_an_empty_card(self):
        self.sign_in()
        cursor = FakeCursor([EVALUATIONS])
        with patch("admin.accuracy._db", fake_db(cursor)):
            response = self.client.get("/api/admin/ai/evaluations")

        self.assertEqual(response.status_code, 200)
        items = {item["model_key"]: item for item in response.get_json()["items"]}
        self.assertEqual(set(items), {"alphabet", "number", "word"})
        self.assertEqual(items["alphabet"]["accuracy_percentage"], 68.7)
        self.assertEqual(items["alphabet"]["correct_predictions"], 85641)
        self.assertEqual(items["alphabet"]["eval_protocol"], "leave-one-dataset-out")
        self.assertEqual(items["alphabet"]["evaluated_at"], "2026-11-21T11:18:27Z")
        # No stored evaluation for numbers/words: null counts, not a failure.
        self.assertFalse(items["number"]["evaluated"])
        self.assertIsNone(items["number"]["accuracy_percentage"])
        self.assertIsNone(items["number"]["total_samples"])

    def test_prediction_logs_apply_filters_and_report_counts(self):
        self.sign_in()
        cursor = FakeCursor([
            {"total": 9, "low_confident": 4},
            PREDICTIONS,
        ])
        with patch("admin.accuracy._db", fake_db(cursor)):
            response = self.client.get(
                "/api/admin/ai/prediction-logs?page=2&page_size=5&q=hello"
                "&model_key=alphabet&confidence_filter=below_75"
            )

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["total"], 9)
        self.assertEqual(data["low_confidence_count"], 4)
        self.assertEqual(data["confidence_threshold"], 0.75)
        item = data["items"][0]
        self.assertEqual(item["model"], "ASL letters (landmark)")
        self.assertEqual(item["translation_id"], 12)
        self.assertEqual(item["confidence_score"], 72.4)
        self.assertTrue(item["is_low_confidence"])

        _, count_params = cursor.calls[0]
        # Tab threshold (total), badge threshold, then the shared filters.
        self.assertEqual(count_params[:2], (75.0, 75.0))
        self.assertIn("sign_to_text", count_params)
        self.assertIn("photo", count_params)
        self.assertIn("webcam", count_params)
        self.assertEqual(count_params[-1], "hello")

        page_query, page_params = cursor.calls[1]
        self.assertIn("CASE WHEN t.confidence_score <= 1", page_query)
        self.assertEqual(page_params[-3:], (75.0, 5, 5))

    def test_prediction_logs_reject_unknown_filters(self):
        self.sign_in()
        self.assertEqual(
            self.client.get("/api/admin/ai/prediction-logs?model_key=sideways").status_code, 422
        )
        self.assertEqual(
            self.client.get("/api/admin/ai/prediction-logs?confidence_filter=maybe").status_code,
            422,
        )
        self.assertEqual(
            self.client.get("/api/admin/ai/prediction-logs?page=0").status_code, 422
        )

    def test_database_failure_is_an_error_not_empty_data(self):
        self.sign_in()
        with patch("admin.accuracy._db", side_effect=RuntimeError("database down")):
            response = self.client.get("/api/admin/ai/evaluations")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["detail"], "Could not load model evaluations.")

    def test_prediction_detail_includes_feedback_but_not_media_paths(self):
        self.sign_in()
        cursor = FakeCursor([
            {
                "translation_id": 12, "mode": "sign_to_text", "input_type": "photo",
                "input_text": None, "predicted_text": "HELLO", "result_type": "photo",
                "confidence_score": Decimal("72.40"), "model_id": 1,
                "latency_ms": 640, "created_at": datetime(2026, 12, 3, 9, 30),
                "username": "alex",
            },
            [{"feedback_id": 3, "actual_label": "THANK YOU", "is_correct": 0,
              "source": "admin", "notes": None, "created_at": datetime(2026, 12, 4, 8, 0),
              "reviewed_by_name": "Ayden"}],
            [],  # no stored prediction-item rows: the fallback splits the text
        ])
        with patch("admin.accuracy._db", fake_db(cursor)):
            response = self.client.get("/api/admin/ai/prediction-logs/12")

        self.assertEqual(response.status_code, 200)
        item = response.get_json()["item"]
        self.assertEqual(item["model_key"], "alphabet")
        self.assertEqual(item["latency_ms"], 640)
        self.assertEqual(item["feedback"][0]["actual_label"], "THANK YOU")
        self.assertNotIn("input_file_path", cursor.calls[0][0])

    def test_prediction_detail_is_404_when_missing(self):
        self.sign_in()
        with patch("admin.accuracy._db", fake_db(FakeCursor([None]))):
            response = self.client.get("/api/admin/ai/prediction-logs/999")
        self.assertEqual(response.status_code, 404)

    def test_admin_can_flag_a_prediction(self):
        self.sign_in()
        cursor = FakeCursor([{"user_id": 7, "predicted_text": "HELLO"}, None, None])
        with patch("admin.accuracy._db", fake_db(cursor)):
            response = self.client.post(
                "/api/admin/ai/prediction-logs/12/feedback",
                json={"actual_label": "THANK YOU", "is_correct": False, "notes": "wrong handshape"},
                headers={"X-Signrest-Request": "admin"},
            )

        self.assertEqual(response.status_code, 201)
        self.assertIn("INSERT INTO prediction_feedback", cursor.calls[1][0])
        self.assertEqual(cursor.calls[1][1], (12, "THANK YOU", 0, 1, "wrong handshape"))
        self.assertIn("account_activity_log", cursor.calls[2][0])

    def test_flag_validation(self):
        self.sign_in()
        headers = {"X-Signrest-Request": "admin"}
        self.assertEqual(
            self.client.post("/api/admin/ai/prediction-logs/12/feedback",
                             json={"actual_label": "  "}, headers=headers).status_code, 422
        )
        self.assertEqual(
            self.client.post("/api/admin/ai/prediction-logs/12/feedback",
                             json={"actual_label": "X", "is_correct": "yes"},
                             headers=headers).status_code, 422
        )
        # State-changing calls need the admin header the portal sends.
        self.assertEqual(
            self.client.post("/api/admin/ai/prediction-logs/12/feedback",
                             json={"actual_label": "X"}).status_code, 403
        )


class RecordingTranslationTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        self.client = self.app.test_client()

        @self.app.post("/record")
        def record():
            record_translation(
                mode="sign_to_text",
                input_type="webcam",
                predicted_text="HELLO",
                confidence=0.874,
                latency_ms=640,
            )
            return {"ok": True}

    def sign_in(self):
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 7

    def test_signed_out_predictions_are_not_recorded(self):
        connection = FakeConnection(FakeCursor([]))
        with patch("user.translation_log.get_db_connection", return_value=connection):
            self.client.post("/record")
        self.assertEqual(connection.cursor_instance.calls, [])

    def test_prediction_is_stored_with_confidence_version_and_latency(self):
        self.sign_in()
        cursor = FakeCursor([])
        connection = FakeConnection(cursor)
        with patch("user.translation_log.get_db_connection", return_value=connection):
            response = self.client.post("/record")

        self.assertEqual(response.status_code, 200)
        select_query, _select_params = cursor.calls[0]
        self.assertIn("SELECT model_id FROM ai_models", select_query)
        insert_query, params = cursor.calls[1]
        self.assertIn("INSERT INTO translations", insert_query)
        self.assertEqual(params[0], 7)
        self.assertEqual(params[4], "HELLO")
        self.assertEqual(params[6], 87.4)
        self.assertIsNone(params[7])  # no registry row in this fake database
        self.assertEqual(params[8], 640)
        self.assertEqual(params[9], "webcam")

    def test_database_failure_never_breaks_the_translation(self):
        self.sign_in()
        with patch("user.translation_log.get_db_connection",
                   side_effect=RuntimeError("database down")):
            response = self.client.post("/record")
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
