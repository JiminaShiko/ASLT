import unittest

from quiz_schema import QUESTION_COLUMNS, apply_quiz_schema
from admin.quiz_router import ApiError, _validate_managed_quiz


class Cursor:
    def __init__(self, existing):
        self.existing = existing
        self.statements = []
        self.closed = False

    def execute(self, statement, params=None):
        self.statements.append(" ".join(statement.split()))

    def fetchall(self):
        return [(column,) for column in self.existing]

    def close(self):
        self.closed = True


class Connection:
    def __init__(self, existing):
        self.cur = Cursor(existing)
        self.committed = False

    def cursor(self):
        return self.cur

    def commit(self):
        self.committed = True


class QuizSchemaTests(unittest.TestCase):
    def test_existing_columns_are_preserved_and_missing_columns_added(self):
        conn = Connection(["question_id", "question_kind"])
        apply_quiz_schema(conn)
        alters = [sql for sql in conn.cur.statements if sql.startswith("ALTER TABLE")]
        self.assertEqual(len(alters), len(QUESTION_COLUMNS) - 1)
        self.assertFalse(any("DROP" in sql for sql in conn.cur.statements))
        self.assertTrue(conn.committed)
        self.assertTrue(conn.cur.closed)

    def test_publish_requires_ten_questions(self):
        with self.assertRaises(ApiError):
            _validate_managed_quiz({"title": "Test", "status": "active", "questions": []})

    def test_multiple_choice_accepts_mixed_media_options(self):
        question = {"kind": "multiple_choice", "text": "Choose a sign", "media_type": "text",
                    "options": [{"type": "text", "value": "hello"},
                                {"type": "image", "value": "https://example.com/sign.png"},
                                {"type": "video", "value": "https://example.com/sign.mp4"},
                                {"type": "text", "value": "bye"}], "correct": 1}
        quiz = _validate_managed_quiz({"title": "Practice", "questions": [question]})
        self.assertEqual(quiz["questions"][0]["correct"], 1)
        self.assertEqual(quiz["questions"][0]["options"][2]["type"], "video")

    def test_multiple_images_are_valid_for_prompts_and_options(self):
        prompt_images = ["https://example.com/1.png", "https://example.com/4.png", "https://example.com/2.png"]
        option_images = ["https://example.com/sign-a-1.png", "https://example.com/sign-a-2.png"]
        question = {"kind": "multiple_choice", "text": "What number is shown?", "media_type": "image",
                    "media_url": prompt_images, "correct": 0,
                    "options": [{"type": "image", "value": option_images},
                                {"type": "text", "value": "142"},
                                {"type": "text", "value": "124"},
                                {"type": "text", "value": "214"}]}
        quiz = _validate_managed_quiz({"title": "Numbers", "questions": [question]})
        self.assertEqual(quiz["questions"][0]["media_url"], prompt_images)
        self.assertEqual(quiz["questions"][0]["options"][0]["value"], option_images)

    def test_single_image_prompt_remains_supported(self):
        question = {"kind": "multiple_choice", "text": "Choose", "media_type": "image",
                    "media_url": "https://example.com/sign.png", "correct": 0,
                    "options": [{"type": "text", "value": value} for value in ["A", "B", "C", "D"]]}
        quiz = _validate_managed_quiz({"title": "Existing format", "questions": [question]})
        self.assertEqual(quiz["questions"][0]["media_url"], question["media_url"])

    def test_multiple_image_urls_must_each_be_valid(self):
        question = {"kind": "multiple_choice", "text": "Choose", "media_type": "image",
                    "media_url": ["https://example.com/1.png", "javascript:alert(1)"], "correct": 0,
                    "options": [{"type": "text", "value": value} for value in ["A", "B", "C", "D"]]}
        with self.assertRaises(ApiError):
            _validate_managed_quiz({"title": "Invalid", "questions": [question]})

    def test_missing_source_table_stops_migration(self):
        conn = Connection([])
        with self.assertRaises(RuntimeError):
            apply_quiz_schema(conn)
        self.assertFalse(conn.committed)
        self.assertTrue(conn.cur.closed)


if __name__ == "__main__":
    unittest.main()
