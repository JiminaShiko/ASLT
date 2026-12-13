"""Exercise star feedback, admin review and the reply notification flow."""
import unittest
from typing import Any, cast
from unittest.mock import patch

from flask import Flask
from werkzeug.test import TestResponse

from user.feedback import feedback_bp
from test_quiz_workflow import Connection


def response_json(response: TestResponse) -> dict[str, Any]:
    payload = response.get_json()
    if not isinstance(payload, dict):
        raise AssertionError("Expected a JSON object response")
    return cast(dict[str, Any], payload)


class FeedbackConnection(Connection):
    def __init__(self):
        super().__init__()
        self.db.executescript("""
            ALTER TABLE users ADD COLUMN email TEXT;
            UPDATE users SET email='learner@example.test' WHERE user_id=1;
            UPDATE users SET email='admin@example.test' WHERE user_id=99;
            CREATE TABLE feedbacks (
                feedback_id INTEGER PRIMARY KEY, user_id INTEGER, kind TEXT NOT NULL DEFAULT 'feedback',
                message TEXT, rating_score INTEGER, status TEXT DEFAULT 'pending', admin_reply TEXT,
                replied_by_user_id INTEGER,
                created_at TEXT, updated_at TEXT, subject TEXT, attachment_names TEXT, contact_token TEXT,
                UNIQUE(user_id, contact_token));
            CREATE TABLE notifications (notification_id INTEGER PRIMARY KEY, recipient_id INTEGER,
                type TEXT, title TEXT, message TEXT, reference_id INTEGER, has_voucher INTEGER,
                is_read INTEGER, created_at TEXT);
        """)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.connection = FeedbackConnection()
        self.addCleanup(self.connection.db.close)
        patch("user.feedback.get_db_connection", return_value=self.connection).start()
        self.addCleanup(patch.stopall)
        self.publish = patch("user.feedback.realtime.publish_notification").start()
        self.publish_feedback = patch("user.feedback.realtime.publish_feedback_changed").start()
        app = Flask(__name__)
        app.secret_key = "test"
        app.register_blueprint(feedback_bp)
        self.client = app.test_client()

    def login(self, uid):
        with self.client.session_transaction() as sess:
            sess.clear()
            sess["user_id"] = uid

    def send(self, message="The lessons are lovely", rating=5, token="6e2f7c24-1f5f-4b6e-9d20-2f9f1b6c8a11", uid=1):
        self.login(uid)
        return self.client.post("/api/feedback", json=dict(message=message, rating=rating, token=token),
                                headers={"X-Signrest-Request": "feedback"})

    def rows(self, sql, params=()):
        return self.connection.db.execute(sql, params).fetchall()

    def test_requires_sign_in_and_the_form_header(self):
        anonymous = self.client.post("/api/feedback", json=dict(message="Hi", rating=4))
        self.assertEqual(anonymous.status_code, 401)
        self.login(1)
        response = self.client.post("/api/feedback", json=dict(message="Hi", rating=4))
        self.assertEqual(response.status_code, 403)

    def test_validates_rating_and_message(self):
        self.assertEqual(self.send(rating=0).status_code, 400)
        self.assertEqual(self.send(rating=6).status_code, 400)
        self.assertEqual(self.send(message="   ").status_code, 400)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM feedbacks")[0][0], 0)

    def test_submission_reaches_the_admin_inbox(self):
        response = self.send()
        self.assertEqual(response.status_code, 201)
        self.assertTrue(response_json(response)["created"])
        stored = self.rows("SELECT kind,message,rating_score,status FROM feedbacks")[0]
        self.assertEqual(tuple(stored), ("feedback", "The lessons are lovely", 5, "pending"))
        notices = self.rows("SELECT recipient_id,type,reference_id FROM notifications")
        self.assertEqual([tuple(row) for row in notices], [(99, "feedback_new", 1)])
        self.publish.assert_called_once()
        self.assertEqual(self.publish.call_args.args[0], [99])

    def test_retry_with_the_same_token_posts_once(self):
        first = self.send()
        second = self.send()
        self.assertEqual(response_json(second)["feedback_id"], response_json(first)["feedback_id"])
        self.assertFalse(response_json(second)["created"])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM feedbacks")[0][0], 1)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM notifications")[0][0], 1)

    def test_admin_lists_pending_feedback(self):
        self.send(message="Please add dark mode to quizzes", rating=4)
        self.login(99)
        response = self.client.get("/api/admin/feedback?status=pending")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response_json(response)["items"]), 1)
        item = response_json(response)["items"][0]
        self.assertEqual((item["rating"], item["user_name"]), (4, "learner"))
        self.assertEqual(response_json(response)["counts"], {"pending": 1, "answered": 0, "all": 1})

    def test_admin_loads_older_entries_without_duplicates_and_searches_beyond_the_first_page(self):
        self.connection.db.executemany(
            """INSERT INTO feedbacks (feedback_id,user_id,kind,message,rating_score,status,created_at)
               VALUES (?,1,?,?,5,'pending',?)""",
            [
                (1, "feedback", "Old entry with no timestamp", None),
                (2, "feedback", "Older lesson suggestion", "2026-12-01 09:00:00"),
                (3, "feedback", "Another lesson suggestion", "2026-12-02 09:00:00"),
                (4, "feedback", "Latest lesson suggestion", "2026-12-02 09:00:00"),
                (5, "contact", "Older contact message", "2026-12-02 09:00:00"),
            ],
        )
        self.login(99)
        url = "/api/admin/feedback?kind=feedback&limit=2"
        first = response_json(self.client.get(url))
        self.assertEqual([item["feedback_id"] for item in first["items"]], [4, 3])
        self.assertEqual(first["next_before"], 3)
        self.connection.db.execute(
            """INSERT INTO feedbacks (user_id,kind,message,status,created_at)
               VALUES (1,'feedback','New arrival','pending','2026-12-03 09:00:00')"""
        )
        older = response_json(self.client.get(f"{url}&before={first['next_before']}"))
        self.assertEqual([item["feedback_id"] for item in older["items"]], [2, 1])
        self.assertIsNone(older["next_before"])

        search = response_json(self.client.get(f"{url}&q=OLDER"))
        self.assertEqual([item["feedback_id"] for item in search["items"]], [2])
        linked = response_json(self.client.get("/api/admin/feedback?status=all&entry=1"))
        self.assertEqual([item["feedback_id"] for item in linked["items"]], [1])

    def test_admin_filters_by_local_submission_date_and_pages_through_matching_entries(self):
        self.connection.db.executemany(
            """INSERT INTO feedbacks (user_id,kind,message,status,created_at)
               VALUES (1,?,?,?,?)""",
            [
                ("contact", "Before the date", "pending", "2026-12-01 17:29:59"),
                ("contact", "First entry", "pending", "2026-12-01 17:30:00"),
                *(("contact", "Matching entry", "pending", "2026-12-02 09:00:00") for _ in range(5)),
                ("contact", "Answered entry", "answered", "2026-12-02 09:00:00"),
                ("feedback", "Other section", "pending", "2026-12-02 09:00:00"),
                ("contact", "After the date", "pending", "2026-12-02 17:30:00"),
            ],
        )
        self.login(99)
        date_range = {
            "created_from": "2026-12-02T00:00:00+06:30",
            "created_before": "2026-12-03T00:00:00+06:30",
            "kind": "contact",
            "limit": 5,
        }
        first = response_json(self.client.get("/api/admin/feedback", query_string=date_range))
        self.assertEqual([item["feedback_id"] for item in first["items"]], [7, 6, 5, 4, 3])
        self.assertEqual(first["counts"], {"pending": 6, "answered": 1, "all": 7})
        second = response_json(self.client.get(
            "/api/admin/feedback",
            query_string={**date_range, "before": first["next_before"]}))
        self.assertEqual([item["feedback_id"] for item in second["items"]], [2])
        self.assertIsNone(second["next_before"])
        matches = response_json(self.client.get(
            "/api/admin/feedback", query_string={**date_range, "q": "first"}))
        self.assertEqual(matches["counts"]["pending"], 1)
        self.assertEqual(matches["items"][0]["message"], "First entry")

    def test_user_filters_history_by_kind_and_open_ended_dates(self):
        self.connection.db.executemany(
            """INSERT INTO feedbacks (user_id,kind,message,status,created_at)
               VALUES (1,?,?,?,?)""",
            [
                ("contact", "Before the window", "pending", "2026-12-01 17:29:59"),
                ("contact", "First inside", "pending", "2026-12-01 17:30:00"),
                ("contact", "Second inside", "pending", "2026-12-02 09:00:00"),
                ("feedback", "Other section", "pending", "2026-12-02 09:00:00"),
                ("contact", "Later entry", "pending", "2026-12-03 00:00:00"),
            ],
        )
        self.login(1)
        from_only = response_json(self.client.get("/api/feedback", query_string={
            "kind": "contact", "created_from": "2026-12-02T00:00:00+06:30"}))["feedback"]
        self.assertEqual([item["message"] for item in from_only],
                         ["Later entry", "Second inside", "First inside"])
        self.assertTrue(all(item["kind"] == "contact" for item in from_only))
        before_only = response_json(self.client.get("/api/feedback", query_string={
            "created_before": "2026-12-02T09:00:00+00:00"}))["feedback"]
        self.assertEqual([item["message"] for item in before_only], ["First inside", "Before the window"])
        self.assertEqual(self.client.get("/api/feedback?created_from=nope").status_code, 400)
        reversed_range = self.client.get("/api/feedback", query_string={
            "created_from": "2026-12-03T00:00:00Z", "created_before": "2026-12-02T00:00:00Z"})
        self.assertEqual(reversed_range.status_code, 400)

    def test_user_history_paginates_with_filters_and_stable_order(self):
        self.connection.db.executemany(
            "INSERT INTO feedbacks (user_id,kind,message,created_at) VALUES (?,?,?,'2026-12-01 12:00:00')",
            [(1, "feedback", str(i)) for i in range(8)]
            + [(1, "contact", "Contact question"), (99, "feedback", "Another account")],
        )
        self.login(1)
        first = response_json(self.client.get("/api/feedback?kind=feedback&page=1"))
        last = response_json(self.client.get("/api/feedback?kind=feedback&page=9"))
        self.assertEqual((first["page"], first["page_count"]), (1, 2))
        self.assertEqual([row["message"] for row in first["feedback"]], ["7", "6", "5", "4", "3", "2"])
        self.assertEqual(last["page"], 2)
        self.assertEqual([row["message"] for row in last["feedback"]], ["1", "0"])
        self.assertEqual(self.client.get("/api/feedback?page=0").status_code, 400)

    def test_reply_notifies_the_author_and_moves_the_row(self):
        ident = response_json(self.send())["feedback_id"]
        self.login(99)
        response = self.client.post(f"/api/admin/feedback/{ident}/reply", json=dict(reply="Thank you, noted!"),
                                    headers={"X-Signrest-Request": "admin"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(tuple(self.rows("SELECT status,admin_reply FROM feedbacks")[0]),
                         ("answered", "Thank you, noted!"))
        notice = self.rows("SELECT recipient_id,type,message FROM notifications ORDER BY notification_id DESC")[0]
        self.assertEqual(tuple(notice), (1, "feedback_reply", "Thank you, noted!"))
        self.login(1)
        mine = response_json(self.client.get("/api/feedback"))["feedback"][0]
        self.assertEqual((mine["status"], mine["reply"]), ("answered", "Thank you, noted!"))

    def test_a_reply_can_only_be_sent_once(self):
        ident = response_json(self.send())["feedback_id"]
        self.login(99)
        first = self.client.post(f"/api/admin/feedback/{ident}/reply",
                                 json=dict(reply="First and final"),
                                 headers={"X-Signrest-Request": "admin"})
        self.assertEqual(first.status_code, 200)
        second = self.client.post(f"/api/admin/feedback/{ident}/reply", json=dict(reply="Edited later"),
                                  headers={"X-Signrest-Request": "admin"})
        self.assertEqual(second.status_code, 409)
        self.assertEqual(tuple(self.rows("SELECT status,admin_reply FROM feedbacks")[0]),
                         ("answered", "First and final"))
        # The author is told exactly once.
        self.assertEqual(self.rows("SELECT COUNT(*) FROM notifications WHERE type='feedback_reply'")[0][0], 1)

    def test_reply_attribution_stays_admin_only(self):
        ident = response_json(self.send())["feedback_id"]
        self.login(99)
        self.client.post(f"/api/admin/feedback/{ident}/reply", json=dict(reply="Answered"),
                         headers={"X-Signrest-Request": "admin"})
        self.assertEqual(self.rows("SELECT replied_by_user_id FROM feedbacks")[0][0], 99)
        mine = response_json(self.client.get("/api/admin/feedback?status=answered"))["items"][0]
        self.assertEqual((mine["reply_by"], mine["reply_by_me"]), ("admin", True))

        self.connection.db.execute("INSERT INTO users (user_id,role,status,email) "
                                   "VALUES (98,'admin','active','second@example.test')")
        self.connection.db.commit()
        self.login(98)
        other = response_json(self.client.get("/api/admin/feedback?status=answered"))["items"][0]
        self.assertEqual((other["reply_by"], other["reply_by_me"]), ("admin", False))

        self.login(1)
        learner = response_json(self.client.get("/api/feedback"))["feedback"][0]
        # The learner's page says "Signrest team", so no administrator name is returned.
        self.assertNotIn("reply_by", learner)

    def test_admin_lists_contact_messages_with_a_kind_filter(self):
        self.send()
        self.connection.db.execute(
            """INSERT INTO feedbacks (user_id,kind,subject,message,rating_score,status,created_at,updated_at)
               VALUES (1,'contact','QR help','The code expired',NULL,'pending','2026-12-01 09:00:00','2026-12-01 09:00:00')""")
        self.connection.db.commit()
        self.login(99)
        everything = response_json(self.client.get("/api/admin/feedback?status=all"))
        self.assertEqual(len(everything["items"]), 2)
        self.assertEqual({item["kind"] for item in everything["items"]}, {"feedback", "contact"})
        self.assertEqual(everything["counts"], {"pending": 2, "answered": 0, "all": 2})
        contacts = response_json(self.client.get("/api/admin/feedback?status=all&kind=contact"))
        self.assertEqual(len(contacts["items"]), 1)
        self.assertEqual((contacts["items"][0]["kind"], contacts["items"][0]["subject"]),
                         ("contact", "QR help"))
        self.assertEqual(contacts["counts"], {"pending": 1, "answered": 0, "all": 1})
        feedback = response_json(self.client.get("/api/admin/feedback?status=all&kind=feedback"))
        self.assertEqual([item["kind"] for item in feedback["items"]], ["feedback"])
        reply = self.client.post(f"/api/admin/feedback/{contacts['items'][0]['feedback_id']}/reply",
                                 json=dict(reply="A fresh code is on its way"),
                                 headers={"X-Signrest-Request": "admin"})
        self.assertEqual(reply.status_code, 200)
        notice = self.rows("SELECT type,title FROM notifications ORDER BY notification_id DESC")[0]
        self.assertEqual(tuple(notice), ("feedback_reply", "Signrest replied to your message"))
        # The Contact Us page promises the answer also appears on the feedback page.
        self.login(1)
        mine = response_json(self.client.get("/api/feedback"))["feedback"]
        self.assertEqual({item["kind"] for item in mine}, {"feedback", "contact"})
        contact = next(item for item in mine if item["kind"] == "contact")
        self.assertEqual((contact["subject"], contact["rating"], contact["status"], contact["reply"]),
                         ("QR help", None, "answered", "A fresh code is on its way"))
        self.assertNotIn("reply_by", contact)

    def test_only_admins_reply(self):
        ident = response_json(self.send())["feedback_id"]
        self.login(1)
        response = self.client.post(f"/api/admin/feedback/{ident}/reply", json=dict(reply="Mine"),
                                    headers={"X-Signrest-Request": "admin"})
        self.assertEqual(response.status_code, 403)
        self.login(99)
        empty = self.client.post(f"/api/admin/feedback/{ident}/reply", json=dict(reply="  "),
                                 headers={"X-Signrest-Request": "admin"})
        self.assertEqual(empty.status_code, 400)


if __name__ == "__main__":
    unittest.main()
