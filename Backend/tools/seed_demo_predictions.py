"""Insert demo translation rows so the AI Accuracy & Logs filters can be tried.

These are sample predictions for local testing only. They are tagged with
``result_type = 'demo-seed'`` so they can be removed again:

    py -3 tools/seed_demo_predictions.py            # add 36 rows
    py -3 tools/seed_demo_predictions.py --count 90 # add more
    py -3 tools/seed_demo_predictions.py --clear    # remove every demo row

Run from the Backend folder (it loads the same .env as the app). Existing users
are reused: the rows belong to one real account so the USER column is real.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config.ai_models import MODELS  # noqa: E402
from config.environment import load_environment  # noqa: E402
from config.database import get_db_connection  # noqa: E402

TAG = "demo-seed"
LABELS = {
    "alphabet": ["HELLO", "THANK YOU", "MOTHER", "FATHER", "YES", "NO",
                 "PLEASE", "SORRY", "GOOD", "FRIEND"],
    "number": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "word": ["MOTHER", "FATHER", "HELLO", "THANK YOU", "YES", "NO",
             "PLEASE", "SORRY", "FRIEND", "FAMILY"],
}
TEXT_SIGNS = ["HELLO MOTHER", "THANK YOU FRIEND", "PLEASE HELP", "GOOD MORNING"]


def _existing_user(cursor, requested: int | None) -> dict:
    if requested:
        cursor.execute("SELECT user_id, username FROM users WHERE user_id = %s", (requested,))
        user = cursor.fetchone()
        if user:
            return user
        raise SystemExit(f"No user with user_id={requested}")
    for sql in (
        "SELECT user_id, username FROM users "
        "WHERE LOWER(role) = 'user' AND LOWER(status) = 'active' LIMIT 1",
        "SELECT user_id, username FROM users WHERE LOWER(status) = 'active' LIMIT 1",
        "SELECT user_id, username FROM users LIMIT 1",
    ):
        cursor.execute(sql)
        user = cursor.fetchone()
        if user:
            return user
    raise SystemExit("No users in the database; sign one up first.")


def _row_for(rng: random.Random, created_at: datetime):
    """One (mode, input_type, predicted, input_text, confidence, latency, version)."""
    kind = rng.choices(["alphabet", "number", "word", "text"], weights=[5, 3, 4, 2])[0]
    if kind == "text":
        text = rng.choice(TEXT_SIGNS)
        return "text_to_sign", "text", text, text.lower(), None, rng.randint(80, 400), None

    model = next(item for item in MODELS if item["model_key"] == kind)
    input_type = rng.choice(model["logged_input_types"])
    label = rng.choice(LABELS[kind])
    # Roughly half the demo rows sit below the 75% threshold so both tabs have rows.
    confidence = round(rng.choice(
        [rng.uniform(40, 74.9), rng.uniform(75, 99)]
    ), 2)
    latency = rng.randint(250, 2400) if input_type in ("photo", "webcam") else None
    return "sign_to_text", input_type, label, None, confidence, latency, model["version_tag"]


def seed(count: int, user_id: int | None) -> None:
    rng = random.Random(20261207)
    now = datetime.utcnow().replace(microsecond=0)
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        user = _existing_user(cursor, user_id)
        inserted = []
        for index in range(count):
            mode, input_type, predicted, input_text, confidence, latency, version = _row_for(rng, now)
            created_at = now - timedelta(minutes=rng.randint(0, 3 * 24 * 60), seconds=index)
            cursor.execute(
                "INSERT INTO translations (user_id, mode, input_type, input_text, "
                "predicted_text, result_type, confidence_score, model_version, "
                "latency_ms, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    user["user_id"], mode, input_type, input_text, predicted, TAG,
                    confidence, version, latency, created_at,
                ),
            )
            inserted.append(cursor.lastrowid)
        connection.commit()
    finally:
        cursor.close()
        connection.close()

    who = user["username"] or f"user {user['user_id']}"
    print(f"Inserted {len(inserted)} demo predictions for @{who} "
          f"(translation_id {inserted[0]}-{inserted[-1]}).")
    print("Run with --clear to remove every row tagged result_type='demo-seed'.")


def clear() -> None:
    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        cursor.execute("DELETE FROM translations WHERE result_type = %s", (TAG,))
        removed = cursor.rowcount
        connection.commit()
    finally:
        cursor.close()
        connection.close()
    print(f"Removed {removed} demo prediction(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=36, help="rows to insert (default 36)")
    parser.add_argument("--user-id", type=int, help="owner of the demo rows")
    parser.add_argument("--clear", action="store_true", help="remove the demo rows instead")
    args = parser.parse_args()

    load_environment()
    if args.clear:
        clear()
    else:
        seed(max(1, args.count), args.user_id)


if __name__ == "__main__":
    main()
