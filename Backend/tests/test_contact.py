import io
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from flask import Flask
from PIL import Image
from user.contact import contact_bp


class ContactTests(unittest.TestCase):
    send_email: MagicMock

    def setUp(self):
        app = Flask(__name__)
        app.config.update(TESTING=True, SECRET_KEY="test")
        app.register_blueprint(contact_bp)
        self.client = app.test_client()
        self.connection = MagicMock()
        self.cursor = self.connection.cursor.return_value.__enter__.return_value
        for target, value in [("get_db_connection",self.connection), ("send_email",(True,""))]:
            item = patch("user.contact." + target, return_value=value)
            setattr(self, target, item.start())
            self.addCleanup(item.stop)

    def post(self, **extra):
        return self.client.post("/api/contact", data=dict(subject="Learning", message="An example", token=str(uuid4()), **extra),
                                headers={"X-Signrest-Request":"contact"})

    def login(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1

    def records(self, status):
        self.cursor.fetchone.side_effect = [{"email":"learner@example.test"},{"feedback_id":42,"status":status}]

    def test_sends_image_and_tracks_message(self):
        self.login()
        self.records("sending")
        data = io.BytesIO()
        Image.new("RGB",(2,2)).save(data,"PNG")
        data.seek(0)
        result = self.post(files=(data,"picture.png"))
        self.assertEqual(result.json, {"feedback_id":42})
        self.assertEqual(self.send_email.call_args.args[0],"signrest.official@gmail.com")
        args = self.send_email.call_args.kwargs
        self.assertEqual(args["reply_to"],"learner@example.test")
        self.assertEqual(args["attachments"][0][2],"image/png")
        self.connection.commit.assert_called_once()

    def test_retry_after_delivery(self):
        self.login()
        self.records("pending")
        self.assertEqual(self.post().status_code,200)
        self.send_email.assert_not_called()

    def test_smtp_failure(self):
        self.login()
        self.records("sending")
        self.send_email.return_value = False,"offline"
        self.assertEqual(self.post().status_code,503)
        self.connection.rollback.assert_called_once()

    def test_auth_and_validation(self):
        self.assertEqual(self.post().status_code,401)
        self.login()
        self.assertEqual(self.post(files=(io.BytesIO(b"invalid"),"fake.png")).status_code,400)
        self.send_email.assert_not_called()
