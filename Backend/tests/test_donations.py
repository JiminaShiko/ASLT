"""Exercise the MM QR review lifecycle with local records and isolated delivery services."""
import io
import sqlite3
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, cast
from unittest.mock import patch

from flask import Flask
from mysql.connector import IntegrityError
from PIL import Image
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from werkzeug.test import TestResponse

from user.donations import STRIPE_RETURN_PATH, delete_expired_notifications, donations_bp
from user.learning import learning_bp
from test_quiz_workflow import Connection, Cursor


def response_json(response: TestResponse) -> dict[str, Any]:
    payload = response.get_json()
    if not isinstance(payload, dict):
        raise AssertionError("Expected a JSON object response")
    return cast(dict[str, Any], payload)


class DonationCursor(Cursor):
    def execute(self, sql, params=()):
        values = tuple(str(value) if isinstance(value, Decimal) else value for value in params)
        try:
            super().execute(sql, values)
        except sqlite3.IntegrityError as error:
            raise IntegrityError(errno=1062) from error


class DonationConnection(Connection):
    def cursor(self, dictionary=False):
        return DonationCursor(self.db, dictionary)


def image_file():
    stream = io.BytesIO()
    Image.new("RGB", (16, 12)).save(stream, format="PNG")
    stream.seek(0)
    return stream, "receipt.png"


def pdf_file():
    stream = io.BytesIO()
    pdf = Canvas(stream)
    pdf.drawString(20, 100, "Sample evidence")
    pdf.save()
    stream.seek(0)
    return stream, "evidence.pdf"


class DonationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.conn = DonationConnection()
        self.addCleanup(self.conn.db.close)
        self.conn.db.executescript("""
            ALTER TABLE users ADD COLUMN email TEXT;
            ALTER TABLE users ADD COLUMN donation_tree_types TEXT;
            ALTER TABLE users ADD COLUMN profile_border_effect_id INTEGER;
            CREATE TABLE profile_border_effects (effect_id INTEGER PRIMARY KEY, stickers TEXT);
            UPDATE users SET email='sample@example.test',username='Sample' WHERE user_id=1;
            DROP TABLE donations;
            CREATE TABLE donations (
                donation_id INTEGER PRIMARY KEY, voucher_no TEXT UNIQUE, user_id INTEGER,
                payment_method TEXT, mm_provider TEXT, amount NUMERIC, currency TEXT, amount_usd_equiv NUMERIC,
                transaction_ref TEXT UNIQUE, receipt_image TEXT, donor_note TEXT, status TEXT, reviewed_by INTEGER,
                review_note TEXT, message TEXT, created_at TEXT, confirmed_at TEXT, evidence_request_reason TEXT,
                evidence_requested_by INTEGER,evidence_requested_at TEXT,evidence_note TEXT,
                evidence_submitted_at TEXT,reviewed_at TEXT,evidence_files TEXT);
            CREATE TABLE notifications (notification_id INTEGER PRIMARY KEY,recipient_id INTEGER,type TEXT,title TEXT,
                message TEXT,reference_id INTEGER,has_voucher INTEGER,is_read INTEGER,created_at TEXT);
        """)
        for target in ("user.donations.get_db_connection", "user.learning.get_db_connection"):
            self.patch(target, return_value=self.conn)
        self.patch("user.learning.ensure_learning_progress_table")
        self.store = self.patch("user.donations.store_proof", return_value="signrest/donation-proofs/mock.png")
        self.discard = self.patch("user.donations.discard_proof")
        self.mail = self.patch("user.donations.send_email", return_value=(True, ""))
        self.patch("user.donations.realtime.publish_notification")
        self.patch("user.donations.realtime.publish_donation_changed")
        app = Flask(__name__)
        app.config.update(TESTING=True, SECRET_KEY="test")
        app.register_blueprint(donations_bp)
        app.register_blueprint(learning_bp)
        self.client = app.test_client()

    def patch(self, name, **kwargs):
        mock = patch(name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    def login(self, uid):
        with self.client.session_transaction() as sess:
            sess.clear()
            sess["user_id"] = uid

    def submit(self, reference="sample-1", **overrides):
        self.login(1)
        fields = dict(provider="WavePay", reference=reference, amount="15000", receipt=image_file())
        fields.update(overrides)
        return self.client.post("/api/donations", data=fields)

    def review(self, decision, reason="", message=""):
        self.login(99)
        return self.client.post("/api/admin/donations/1/review",
                                json=dict(action=decision, reason=reason, message=message),
                                headers={"X-Signrest-Request": "admin"})

    def inbox(self):
        return response_json(self.client.get("/api/notifications"))["notifications"]

    def test_evidence_confirmation_and_voucher(self):
        self.assertEqual(self.submit().status_code, 201)
        self.assertEqual(self.client.get("/api/donations/1/voucher").status_code, 404)
        self.assertIsNone(response_json(self.client.get("/api/learning/rank"))["donation_rank"])
        self.assertEqual(self.review("request_evidence", "Please show the transaction date.").status_code, 200)
        self.assertEqual(self.inbox()[0]["type"], "donation_pending")
        self.assertIn("donation=1", self.mail.call_args.args[3])
        self.login(1)
        self.assertEqual(self.inbox()[0]["type"], "donation_awaiting_evidence")
        self.assertEqual(self.client.post("/api/donations/1/evidence", data={"files":[image_file() for _ in range(5)]}).status_code, 400)
        self.assertEqual(self.client.post("/api/donations/1/evidence", data={"files":pdf_file(),"note":"See attached."}).status_code, 200)
        self.assertEqual(self.client.post("/api/donations/1/evidence", data={"note":"again"}).status_code, 409)
        self.assertTrue(response_json(self.review(
            "confirm", message="Thanks for supporting Signrest!"))["email_sent"])
        self.assertEqual(self.inbox()[0]["type"], "donation_evidence")
        self.assertEqual(self.review("confirm").status_code, 409)
        self.assertEqual(self.mail.call_count, 2)
        self.login(1)
        voucher = self.client.get("/api/donations/1/voucher")
        self.assertEqual(voucher.status_code, 200)
        self.assertEqual(voucher.mimetype, "application/pdf")
        self.assertIn("Thanks for supporting Signrest!", PdfReader(io.BytesIO(voucher.data)).pages[0].extract_text())
        self.assertEqual(self.client.get("/api/donations/certificate/1").status_code, 404)
        self.assertEqual(self.mail.call_args.kwargs["pdf_attachment"][0], "Signrest-donation-voucher.pdf")
        self.assertEqual(self.inbox()[0]["message"], "Thanks for supporting Signrest!")
        self.assertEqual(self.inbox()[0]["has_voucher"], 1)
        self.assertEqual(response_json(self.client.get("/api/learning/rank"))["donation_rank"], 1)

    def test_paid_stripe_return_issues_one_voucher(self):
        checkout_id = "cs_test_voucher123"
        stripe_client = self.patch("user.donations.stripe_client")
        stripe_client.return_value.checkout.Session.retrieve.return_value = {
            "id": checkout_id, "payment_status": "paid", "currency": "usd",
            "amount_total": 1500, "metadata": {"user_id": "1"},
        }
        self.login(1)
        url = f"{STRIPE_RETURN_PATH}?session_id={checkout_id}"
        for _ in range(2):
            response = self.client.get(url)
            self.assertEqual(response.location, "/home?page=donation&donation=1&stripe=success")
        donation = response_json(self.client.get("/api/donations/1"))
        self.assertRegex(donation["voucher_no"], r"^SR-[A-F0-9]{20}$")
        self.assertEqual(response_json(self.client.get("/api/donations"))["donations"][0]["payment_method"], "stripe")
        voucher = self.client.get("/api/donations/1/voucher")
        self.assertEqual(voucher.status_code, 200)
        self.assertIn("15 USD", PdfReader(io.BytesIO(voucher.data)).pages[0].extract_text())
        self.assertEqual(self.inbox()[0]["has_voucher"], 1)
        self.assertEqual(self.mail.call_args.kwargs["pdf_attachment"][0], "Signrest-donation-voucher.pdf")
        self.mail.assert_called_once()

    def test_tree_certificate_shows_the_ten_donation_total(self):
        for day in range(1, 11):
            stamp = f"2026-12-{day:02d} 10:00:00"
            self.conn.db.execute(
                "INSERT INTO donations(donation_id,user_id,payment_method,amount,currency,status,"
                "created_at,confirmed_at) VALUES (?,1,'mm_qr',15000,'MMK','confirmed',?,?)",
                (100 + day, stamp, stamp),
            )
        self.login(1)
        data = response_json(self.client.get("/api/donations"))
        self.assertEqual(len(data["certificates"]), 1)
        tree = data["certificates"][0]
        self.assertEqual((tree["index"], tree["count"]), (1, 10))
        self.assertEqual(tree["total_label"], "150,000 MMK")
        certificate = self.client.get("/api/donations/certificate/1")
        self.assertEqual(certificate.mimetype, "application/pdf")
        self.assertIn("Signrest-tree-1-certificate.pdf",
                      certificate.headers["Content-Disposition"])
        text = PdfReader(io.BytesIO(certificate.data)).pages[0].extract_text()
        self.assertIn("Grove Milestone Certificate", text)
        self.assertIn("1st Tree completed", text)
        self.assertNotIn("10 confirmed donations", text)
        self.assertIn("Sample", text)
        self.assertIn("150,000 MMK", text)
        self.assertEqual(self.client.get("/api/donations/110/voucher").status_code, 200)
        self.assertEqual(self.client.get("/api/donations/certificate/2").status_code, 404)
        self.login(99)
        response = self.client.post("/api/admin/donations/110/email",
                                    headers={"X-Signrest-Request": "admin"})
        self.assertTrue(response_json(response)["email_sent"])
        self.assertEqual(self.mail.call_args.kwargs["pdf_attachment"][0], "Signrest-donation-voucher.pdf")
        self.assertEqual(self.mail.call_args.kwargs["attachments"][0][0], "Signrest-tree-1-certificate.pdf")

    def test_rejection_is_final_email_can_retry(self):
        self.submit()
        self.assertEqual(self.review("reject", "Missing details").status_code, 409)
        self.review("request_evidence", "Missing details")
        self.login(1)
        self.client.post("/api/donations/1/evidence", data={"note":"Review date 25/11"})
        self.mail.return_value = False, "Delivery error"
        self.assertEqual(response_json(self.review("reject", "Receipt could not be verified.")),
                         {"status":"rejected","email_sent":False})
        self.mail.return_value = True, ""
        response = self.client.post("/api/admin/donations/1/email", headers={"X-Signrest-Request":"admin"})
        self.assertTrue(response_json(response)["email_sent"])
        self.assertEqual(self.review("confirm").status_code, 409)
        self.login(1)
        self.assertEqual(self.inbox()[0]["message"], "Receipt could not be verified.")
        self.assertEqual(self.client.post("/api/donations/1/evidence", data={"note":"again"}).status_code, 409)
        self.assertIsNone(response_json(self.client.get("/api/learning/rank"))["donation_rank"])

    def test_week_old_notifications_expire_for_all_recipients(self):
        current = datetime(2026, 12, 1, 12)
        cutoff = current - timedelta(days=7)
        self.patch("user.donations.now", return_value=current)
        self.conn.db.executemany(
            "INSERT INTO notifications(notification_id,recipient_id,is_read,created_at) VALUES (?,?,?,?)",
            [(1, 1, 0, cutoff), (2, 1, 0, cutoff + timedelta(seconds=1)),
             (3, 2, 1, cutoff - timedelta(seconds=1)), (4, 2, 0, current)],
        )
        self.login(1)
        self.assertEqual([n["notification_id"] for n in self.inbox()], [2])
        self.assertEqual(response_json(self.client.get("/api/notifications/unread"))["count"], 1)
        delete_expired_notifications()
        remaining = self.conn.db.execute("SELECT notification_id FROM notifications ORDER BY notification_id")
        self.assertEqual([row[0] for row in remaining], [2, 4])

    def test_mark_selected_read_preserves_notifications_and_other_inboxes(self):
        url = "/api/notifications/read"
        self.assertEqual(self.client.post(url, json={"ids": [1]}).status_code, 401)
        self.conn.db.executemany(
            "INSERT INTO notifications(notification_id,recipient_id,is_read,created_at) VALUES (?,?,0,?)",
            [(ident, recipient, datetime.now()) for ident, recipient in ((1, 1), (2, 1), (3, 2), (4, 1))],
        )
        self.login(1)
        self.assertEqual(self.client.post(url, json={"ids": [True]}).status_code, 400)
        self.assertEqual(self.client.post(url, json={"ids": [1, 2, 2, 3]}).status_code, 200)
        self.assertEqual({item["notification_id"]: item["is_read"] for item in self.inbox()}, {1: 1, 2: 1, 4: 0})
        self.assertEqual(response_json(self.client.get("/api/notifications/unread"))["count"], 1)
        self.login(2)
        self.assertEqual(self.inbox()[0]["is_read"], 0)

    def test_notification_deletion_only_affects_signed_in_recipients_inbox(self):
        self.assertEqual(self.client.post("/api/notifications/delete", json={"ids":[1]}).status_code, 401)
        self.assertEqual(self.submit().status_code, 201)
        self.review("confirm")
        admin_notice = self.inbox()[0]["notification_id"]
        self.login(1)
        donor_notice = self.inbox()[0]["notification_id"]
        self.assertEqual(self.client.post("/api/notifications/delete", json={"ids":[True]}).status_code, 400)
        response = self.client.post("/api/notifications/delete", json={"ids":[donor_notice, admin_notice]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.inbox(), [])
        self.assertEqual(response_json(self.client.get("/api/notifications/unread"))["count"], 0)
        self.assertEqual(self.client.get("/api/donations/1/voucher").status_code, 200)
        self.login(99)
        self.assertEqual(self.inbox()[0]["notification_id"], admin_notice)

    def test_clear_all_and_read_all_cover_every_owned_notification(self):
        self.assertEqual(self.client.post("/api/notifications/clear-all").status_code, 401)
        self.assertEqual(self.submit().status_code, 201)
        self.review("confirm")
        self.login(99)
        self.assertEqual(self.client.post("/api/notifications/read-all").status_code, 200)
        self.assertTrue(all(notice["is_read"] for notice in self.inbox()))
        self.login(1)
        self.assertEqual(self.inbox()[0]["is_read"], 0)
        self.assertTrue(response_json(self.client.post("/api/notifications/clear-all"))["ok"])
        self.assertEqual(self.inbox(), [])
        self.login(99)
        self.assertTrue(self.inbox(), "another account's notifications must survive")

    def test_validation_permissions_and_duplicate_reference(self):
        self.assertEqual(self.client.get("/api/donations").status_code, 401)
        self.assertEqual(self.submit(amount="0").status_code, 400)
        self.assertEqual(self.submit(receipt=(io.BytesIO(b"invalid"), "bad.jpg")).status_code, 400)
        self.assertEqual(self.submit().status_code, 201)
        self.assertEqual(self.submit("SAMPLE-1").status_code, 409)
        self.discard.assert_called_once()
        self.assertEqual(self.client.get("/api/admin/donations").status_code, 403)
        self.login(2)
        for suffix in ("", "/proof/0", "/voucher"):
            self.assertEqual(self.client.get("/api/donations/1" + suffix).status_code, 404)
        self.assertEqual(self.inbox(), [])
        self.client.post("/api/notifications/1/read")
        self.login(99)
        self.assertEqual(self.inbox()[0]["is_read"], 0)
        self.assertEqual(response_json(self.client.get("/api/notifications/unread"))["count"], 1)
        self.client.post("/api/notifications/1/read")
        self.assertEqual(self.inbox()[0]["is_read"], 1)
        self.assertEqual(response_json(self.client.get("/api/notifications/unread"))["count"], 0)
        self.assertEqual(self.client.post("/api/admin/donations/1/review",json={"action":"confirm"}).status_code, 403)

    def test_leaderboard_includes_inactive_excludes_banned_and_caps_giving(self):
        self.conn.db.executemany("INSERT INTO users(user_id,role,status,username) VALUES (?,'user','inactive',?)",
                                 [(uid, f"Learner {uid}") for uid in range(3, 25)])
        self.conn.db.execute("UPDATE users SET status='banned',username='Banned' WHERE user_id=2")
        self.submit(amount="900000")
        self.review("confirm")
        self.login(1)
        self.assertEqual(response_json(self.client.get("/api/learning/rank"))["donation_rank"], 1)
        self.login(24)
        self.conn.db.execute(
            "INSERT INTO profile_border_effects VALUES (1, ?)",
            ('[{"url":"/assets/images/signrest-favicon.png","x":15,"y":20,"size":25,"flip_y":true,"rotation":45}]',),
        )
        self.conn.db.execute("UPDATE users SET profile_border_effect_id=1 WHERE user_id=1")
        result = response_json(self.client.get("/api/leaderboard"))
        self.assertEqual(result["learning"]["top"][0]["profile_border"]["stickers"][0]["rotation"], 45)
        self.assertTrue(result["donation"]["top"][0]["profile_border"]["stickers"][0]["flip_y"])
        self.assertEqual(len(result["leaders"]), 20)
        self.assertEqual(result["personal_rank"], 23)
        self.assertNotIn("Banned", [row["username"] for row in result["leaders"]])
        self.assertEqual(result["learning"]["me"], {"rank": 23, "in_top": False,
                                                      "username": "Learner 24", "photo": None,
                                                      "special_tag": "", "trees": 0, "profile_border": None})
        self.assertIsNone(result["donation"]["me"])
        self.assertEqual(len(result["donation"]["top"]), 1)
        # The boards carry the collected-tree count that the leaderboard shows instead of points.
        self.assertIn("trees", result["learning"]["top"][0])
        self.assertEqual(result["donation"]["top"][0]["trees"], 0)

    def test_tree_grows_with_confirmed_donations_and_claim_resets_it(self):
        self.submit()
        tree = response_json(self.client.get("/api/donations"))["tree"]
        self.assertEqual(tree["stage"], 0)
        self.assertFalse(tree["claimable"])
        self.assertTrue(tree["seed_required"])
        seeded = self.client.post("/api/donations/tree/seed", json={"tree_type": "blue-hydrangea", "cycle": 0})
        self.assertEqual(response_json(seeded)["tree"]["tree_type"], "blue-hydrangea")
        self.review("confirm")
        self.login(1)
        self.assertEqual(response_json(self.client.get("/api/donations/tree"))["tree"]["stage"], 1)
        self.assertEqual(self.client.post("/api/donations/tree/claim").status_code, 400)
        self.conn.db.execute("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')")
        self.conn.db.executemany("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')",
                                 [() for _ in range(7)])
        growing = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual((growing["stage"], growing["stages"], growing["claimable"]), (9, 10, False))
        self.assertEqual(self.client.get("/api/donations/certificate/1").status_code, 404)
        self.conn.db.execute("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')")
        grown = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual((grown["stage"], grown["stages"], grown["claimable"]), (10, 10, True))
        self.assertEqual(self.client.get("/api/donations/certificate/1").status_code, 200)
        claimed = self.client.post("/api/donations/tree/claim")
        self.assertEqual(claimed.status_code, 200)
        self.assertEqual(response_json(claimed)["claimed_tag"], "Seedling Patron")
        after = response_json(claimed)["tree"]
        self.assertEqual(after["stage"], 0)
        self.assertEqual(after["trees_collected"], 1)
        self.assertEqual(after["special_tag"], "Seedling Patron")
        self.assertEqual(after["collected_tree_types"], ["blue-hydrangea"])
        self.assertTrue(after["seed_required"])
        self.assertEqual(self.client.post("/api/donations/tree/seed",
                                          json={"tree_type": "willow", "cycle": 0}).status_code, 409)

    def test_next_seed_can_be_selected_and_changed_before_growth(self):
        self.conn.db.executemany("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')",
                                 [() for _ in range(10)])
        self.login(1)
        claimed = response_json(self.client.post("/api/donations/tree/claim"))["tree"]
        self.assertEqual((claimed["stage"], claimed["tree_type"]), (0, None))
        for species in ("oak", "japanese-maple", "christmas-fir", "willow", "blue-hydrangea", "pink-hydrangea"):
            saved = self.client.post("/api/donations/tree/seed",
                                     json={"tree_type": species, "cycle": 1})
            self.assertEqual(saved.status_code, 200)
            saved_tree = response_json(saved)["tree"]
            self.assertEqual((saved_tree["stage"], saved_tree["tree_type"]), (0, species))
        after = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual(after["tree_type"], "pink-hydrangea")
        self.assertEqual(after["collected_tree_types"], ["oak"])

        self.conn.db.executemany("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')",
                                 [() for _ in range(10)])
        completed = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual((completed["tree_type"], completed["stage"]), ("pink-hydrangea", 10))
        collected = response_json(self.client.post("/api/donations/tree/claim"))["tree"]
        self.assertEqual(collected["collected_tree_types"], ["oak", "pink-hydrangea"])

    def test_existing_oak_cannot_be_replaced_and_overflow_waits_for_next_seed(self):
        self.conn.db.executemany("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')",
                                 [() for _ in range(12)])
        self.login(1)
        tree = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual((tree["tree_type"], tree["stage"]), ("oak", 10))
        self.assertEqual(self.client.post("/api/donations/tree/seed",
                                          json={"tree_type": "blue-hydrangea", "cycle": 0}).status_code, 409)
        after = response_json(self.client.post("/api/donations/tree/claim"))["tree"]
        self.assertEqual(after["collected_tree_types"], ["oak"])
        self.assertEqual((after["stage"], after["saved_growth"]), (0, 2))
        picked = response_json(self.client.post(
            "/api/donations/tree/seed",
            json={"tree_type": "blue-hydrangea", "cycle": 1}))["tree"]
        self.assertEqual((picked["tree_type"], picked["stage"]), ("blue-hydrangea", 2))

    def test_confirmation_before_seed_saves_progress(self):
        self.assertEqual(self.submit().status_code, 201)
        self.assertEqual(self.review("confirm").status_code, 200)
        self.login(1)
        state = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertTrue(state["seed_required"])
        self.assertEqual((state["stage"], state["saved_growth"]), (0, 1))
        picked = response_json(self.client.post(
            "/api/donations/tree/seed",
            json={"tree_type": "blue-hydrangea", "cycle": 0}))["tree"]
        self.assertEqual((picked["tree_type"], picked["stage"]), ("blue-hydrangea", 1))

    def test_saved_maple_and_fir_still_grow_and_collect(self):
        self.conn.db.execute(
            "UPDATE users SET trees_claimed=1, donation_tree_types=? WHERE user_id=1",
            ('{"0":"christmas-fir","1":"japanese-maple"}',),
        )
        self.conn.db.executemany("INSERT INTO donations (user_id, status) VALUES (1, 'confirmed')",
                                 [() for _ in range(20)])
        self.login(1)
        tree = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual((tree["tree_type"], tree["stage"]), ("japanese-maple", 10))
        self.assertEqual(tree["collected_tree_types"], ["christmas-fir"])
        collected = response_json(self.client.post("/api/donations/tree/claim"))["tree"]
        self.assertEqual(collected["collected_tree_types"], ["christmas-fir", "japanese-maple"])

    def test_leveled_tags_match_collected_trees_on_profile_and_leaderboard(self):
        self.conn.db.execute(
            "UPDATE users SET trees_claimed=3, special_tag='Forest Keeper' WHERE user_id=1"
        )
        self.conn.db.executemany(
            "INSERT INTO donations (user_id, status, amount_usd_equiv) VALUES (1, 'confirmed', 1)",
            [() for _ in range(40)],
        )
        self.login(1)
        tree = response_json(self.client.get("/api/donations/tree"))["tree"]
        self.assertEqual(len(tree["tag_milestones"]), 11)
        self.assertEqual(tree["tag_details"], {"name": "Forest Keeper", "level": 1, "trees": 3})
        self.assertEqual(tree["next_tag_details"]["level"], 2)
        self.assertEqual(tree["tag_milestones"][-1],
                         {"name": "Ancient Grove Keeper", "level": 3, "trees": 11})
        leaderboard = response_json(self.client.get("/api/leaderboard"))
        self.assertEqual(leaderboard["donation"]["top"][0]["tag_details"], tree["tag_details"])
        after = response_json(self.client.post("/api/donations/tree/claim"))["tree"]
        self.assertEqual(after["tag_details"], {"name": "Forest Keeper", "level": 2, "trees": 4})

    def test_alert_is_sent_only_after_commit(self):
        events = []
        commit = self.conn.commit

        def record_commit():
            commit()
            events.append("commit")

        self.conn.commit = record_commit
        with patch("user.donations.realtime.publish_notification",
                   side_effect=lambda recipients, notification: events.append(
                       ("publish", recipients, notification["type"]))):
            self.assertEqual(self.submit().status_code, 201)
        self.assertEqual(events[0], "commit")
        self.assertEqual(events[-1], ("publish", [99], "donation_pending"))

    def test_donation_event_reaches_admins_and_donor_after_commit(self):
        events = []
        commit = self.conn.commit

        def record_commit():
            commit()
            events.append("commit")

        self.conn.commit = record_commit
        with patch("user.donations.realtime.publish_notification"), \
                patch("user.donations.realtime.publish_donation_changed",
                      side_effect=lambda recipients, donation: events.append(
                          ("donation", recipients, donation["status"]))):
            self.assertEqual(self.submit().status_code, 201)
            self.review("request_evidence", "Please show the transaction date.")
        self.assertEqual(events[0], "commit")
        self.assertIn(("donation", [99, 1], "pending"), events)
        self.assertEqual(events[-1], ("donation", [99, 1], "awaiting_evidence"),
                         "the donor and every admin must hear about the review after it commits")
