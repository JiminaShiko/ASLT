import io
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from flask import Flask

from user.search_history import history_bp


class FakeCursor:
    def __init__(self):
        self.calls = []
        self.rows = []
        self.lastrowid = 17
        self.media_path = None
        self.closed = False

    def execute(self, query: str, params: Any = None):
        self.calls.append((query, params))
        if "SELECT h.search_id, h.search_keyword" in query:
            self.rows = [
                (17, "hello", "text", '{"items":[]}', None, None, None, None, "alphabet")
            ]
        elif "SELECT COUNT(*) FROM search_history" in query:
            self.rows = [(1,)]
        elif "INSERT INTO search_history" in query:
            self.media_path = params[4]
        elif "SELECT media_path, media_type" in query:
            self.rows = [(self.media_path, "image")]

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self):
        self.cursor_instance = FakeCursor()
        self.closed = False
        self.committed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.committed = True

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class SearchHistoryTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        self.app.register_blueprint(history_bp)
        self.client = self.app.test_client()

    def authenticate(self, user_id=42):
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = user_id
            browser_session["user_email"] = "user@example.test"

    def test_history_requires_authentication(self):
        response = self.client.get("/api/search-history")
        self.assertEqual(response.status_code, 401)

    def test_deletion_requires_authentication(self):
        for path in ("/api/search-history", "/api/search-history/17"):
            self.assertEqual(self.client.delete(path).status_code, 401)

    @patch("user.search_history.get_db_connection")
    def test_delete_one_scopes_to_the_user_and_removes_its_media(self, get_connection):
        self.authenticate()
        conn = get_connection.return_value
        cursor = conn.cursor.return_value
        cursor.fetchall.return_value = [(17, "entry.png")]
        cursor.rowcount = 1

        with tempfile.TemporaryDirectory() as directory:
            media_dir = Path(directory)
            attachment = media_dir / "entry.png"
            attachment.touch()
            conn.commit.side_effect = lambda: self.assertTrue(attachment.is_file())
            with patch("user.search_history.MEDIA_DIR", media_dir):
                response = self.client.delete("/api/search-history/17")
            self.assertFalse(attachment.exists())

        self.assertEqual(response.get_json(), {"deleted": 1})
        select, delete = cursor.execute.call_args_list
        self.assertIn("user_id = %s AND search_id = %s", select.args[0])
        self.assertIn("user_id = %s AND search_id = %s", delete.args[0])
        self.assertEqual(select.args[1], (42, 17))
        self.assertEqual(delete.args[1], (42, 17, 17))

    @patch("user.search_history.get_db_connection")
    def test_delete_all_has_no_display_limit_and_is_account_scoped(self, get_connection):
        self.authenticate()
        cursor = get_connection.return_value.cursor.return_value
        cursor.fetchall.return_value = [(entry_id, None) for entry_id in range(1, 122)]
        cursor.rowcount = 121

        response = self.client.delete("/api/search-history")
        self.assertEqual(response.get_json(), {"deleted": 121})
        select, delete = cursor.execute.call_args_list
        self.assertNotIn("LIMIT", select.args[0])
        self.assertEqual(select.args[1], (42,))
        self.assertIn("WHERE user_id = %s", delete.args[0])
        self.assertEqual(delete.args[1], (42, 121))

    @patch("user.search_history.get_db_connection")
    def test_bulk_delete_preserves_unchecked_entries(self, get_connection):
        self.authenticate()
        cursor = get_connection.return_value.cursor.return_value
        cursor.fetchall.return_value = [(17, None), (19, None)]
        cursor.rowcount = 2

        response = self.client.delete("/api/search-history", json={"exclude_ids": [18, 20]})
        self.assertEqual(response.get_json(), {"deleted": 2})
        select, delete = cursor.execute.call_args_list
        for call in (select, delete):
            self.assertIn("user_id = %s AND search_id NOT IN (%s, %s)", call.args[0])
        self.assertEqual(select.args[1], (42, 18, 20))
        self.assertEqual(delete.args[1], (42, 18, 20, 19))

    @patch("user.search_history.get_db_connection")
    def test_malformed_selection_cannot_delete_all_history(self, get_connection):
        self.authenticate()
        for body in ({}, {"exclude_ids": ["18"]}, {"exclude_ids": [False]}):
            self.assertEqual(self.client.delete("/api/search-history", json=body).status_code, 400)
        get_connection.assert_not_called()

    @patch("user.search_history.get_db_connection")
    def test_missing_or_other_users_entry_cannot_be_deleted(self, get_connection):
        self.authenticate()
        conn = get_connection.return_value
        cursor = conn.cursor.return_value
        cursor.fetchall.return_value = []
        self.assertEqual(self.client.delete("/api/search-history/18").status_code, 404)
        cursor.execute.assert_called_once()
        conn.commit.assert_not_called()

    @patch("user.search_history.get_db_connection")
    def test_list_returns_only_signed_in_users_records(self, get_connection):
        connection = FakeConnection()
        get_connection.return_value = connection
        self.authenticate()

        response = self.client.get("/api/search-history")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["items"][0]["search_keyword"], "hello")
        self.assertEqual(response.get_json()["total"], 1)
        query, params = connection.cursor_instance.calls[0]
        self.assertIn("WHERE h.user_id = %s", query)
        self.assertEqual(params, (42,))
        self.assertTrue(connection.closed)

    @patch("user.search_history.get_db_connection")
    def test_create_history_uses_session_user_and_returns_saved_entry(self, get_connection):
        connection = FakeConnection()
        get_connection.return_value = connection
        self.authenticate()

        response = self.client.post(
            "/api/search-history",
            json={
                "search_type": "webcam_letters",
                "search_keyword": "",
                "search_result": "hello",
                "user_id": 999,
            },
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.get_json(), {"search_id": 17})
        insert = connection.cursor_instance.calls[-1]
        self.assertIn("INSERT INTO search_history", insert[0])
        self.assertEqual(insert[1][0], 42)
        self.assertEqual(insert[1][2], "webcam_letters")
        self.assertTrue(connection.committed)
        self.assertTrue(connection.closed)

    @patch("user.search_history.get_db_connection")
    def test_upload_history_stores_media_and_returns_owner_scoped_media(self, get_connection):
        connection = FakeConnection()
        get_connection.return_value = connection
        self.authenticate()

        with tempfile.TemporaryDirectory() as temp_dir:
            media_dir = Path(temp_dir)
            with patch("user.search_history.MEDIA_DIR", media_dir):
                response = self.client.post(
                    "/api/search-history",
                    data={
                        "search_type": "upload",
                        "search_keyword": "sign.png",
                        "search_result": "hello",
                        "media": (io.BytesIO(b"image-bytes"), "sign.png", "image/png"),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 201)
                stored_file = next(media_dir.iterdir())
                self.assertEqual(stored_file.read_bytes(), b"image-bytes")

                media_response = self.client.get(
                    "/api/search-history/17/media"
                )
                self.assertEqual(media_response.status_code, 200)
                self.assertEqual(media_response.data, b"image-bytes")
                media_response.close()

        insert = connection.cursor_instance.calls[0]
        self.assertEqual(insert[1][0], 42)
        self.assertEqual(insert[1][2], "upload")

    def test_rejects_unknown_history_type(self):
        self.authenticate()
        response = self.client.post(
            "/api/search-history",
            json={"search_type": "other", "search_result": "hello"},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
