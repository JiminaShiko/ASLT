import json
import re
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request, session
from config import realtime
from config.database.db_connection import get_db_connection
from auth_utils import resolve_user_id
from user.special_tags import earned_tag
from .api import (
    NUMBER_SESSIONS,
    NUMBER_SESSIONS_LOCK,
    SESSIONS,
    SESSIONS_LOCK,
    WORD_SESSIONS,
    WORD_SESSIONS_LOCK,
    WordLiveSession,
    decode_image,
    get_backend,
    hand_points,
    image_to_bgr,
    image_to_rgb,
    reduce_image,
    validate_settings,
)
from .tracking import PoseOverlay  # noqa: E402

# api.py puts Model/ on sys.path; this is the same pipeline live.py runs.
from asl_landmark_app.src import hand_backend, live as landmark_live  # noqa: E402
from asl_landmark_app.src import normalize, smoothing  # noqa: E402


learning_bp = Blueprint("learning_api", __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT_DIR = PROJECT_ROOT / "Front-end" / "text_to_sign_demo"
ALPHABET_DIR = DEMO_ROOT_DIR / "alphabet"
WORD_DIR = DEMO_ROOT_DIR / "word"
NUMBER_DIR = DEMO_ROOT_DIR / "number"

ASL_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
ASL_VIDEO_LETTERS = {"J", "Z"}  # J and Z are .mp4 videos; all other letters are .png

# A camera must read the exact sign at this confidence before progress is saved.
LETTER_PASS_CONF = 0.60
PRACTICE_TTL_SECONDS = 600

# The daily-communication vocabulary the shipped word model is trained on
# (Model/videoModel/vocab.json -> enabled_words). Keep the two in step: a lesson
# for a word the recogniser cannot say can never be passed.
WLASL_WORDS = [
    "eat", "family", "friend", "good", "hello", "help", "name", "sad",
    "school", "happy", "drink", "thanks", "love", "bye", "sorry", "yes",
    "no", "please", "bad", "home", "me", "my", "you", "your", "what",
    "where", "who", "want", "need", "like", "go", "come", "stop", "more",
    "water", "understand", "now", "today", "work", "wait", "finish",
    "sleep", "bathroom", "hungry", "thirsty", "when", "why", "how",
]

# The digit lessons the numbers model can read (Model/numberModel labels 0-9).
NUMBER_SIGNS = [str(i) for i in range(10)]

# sign_materials.category -> learning track. The admin catalogue writes these names.
MATERIAL_TRACKS = {
    "asl": "asl", "alphabet": "asl", "alphabets": "asl",
    "wlasl": "wlasl", "word": "wlasl", "words": "wlasl",
    "numbers": "numbers", "number": "numbers", "digits": "numbers",
}


def ensure_learning_progress_table() -> None:
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS `user_learning_progress` (
              `progress_id` INT NOT NULL AUTO_INCREMENT,
              `user_id` INT NOT NULL,
              `category` VARCHAR(20) NOT NULL,
              `item_key` VARCHAR(100) NOT NULL,
              `completed_at` DATETIME DEFAULT NULL,
              PRIMARY KEY (`progress_id`),
              UNIQUE KEY `uniq_user_cat_item` (`user_id`, `category`, `item_key`)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
            """
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception:
        pass


def _save_progress(user_id: int, category: str, item_key: str) -> None:
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO user_learning_progress (user_id, category, item_key, completed_at)
        VALUES (%s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE completed_at = VALUES(completed_at)
        """,
        (user_id, category, item_key, datetime.now(timezone.utc)),
    )
    conn.commit()
    cur.close()
    conn.close()
    # The completion half of the leaderboard just moved for this learner.
    realtime.publish_ranking_changed("progress", user_id=user_id)


def _resolve_alphabet_url(letter: str) -> tuple[str, str]:
    if letter in ASL_VIDEO_LETTERS:
        for name in (letter, letter.lower()):
            if (ALPHABET_DIR / f"{name}.mp4").is_file():
                return f"/text_to_sign_demo/alphabet/{name}.mp4", "video"
        return f"/text_to_sign_demo/alphabet/{letter}.mp4", "video"

    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        for name in (letter, letter.lower()):
            if (ALPHABET_DIR / f"{name}{ext}").is_file():
                return f"/text_to_sign_demo/alphabet/{name}{ext}", "image"
    return f"/text_to_sign_demo/alphabet/{letter}.png", "image"


def _resolve_number_url(number: str) -> tuple[str, str]:
    """The shipped digit photo beside the alphabet and word media."""
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        if (NUMBER_DIR / f"{number}{ext}").is_file():
            return f"/text_to_sign_demo/number/{number}{ext}", "image"
    return f"/text_to_sign_demo/number/{number}.png", "image"


def _resolve_word_url(word: str) -> str:
    for name in (word, word.lower(), word.capitalize()):
        if (WORD_DIR / f"{name}.mp4").is_file():
            return f"/text_to_sign_demo/word/{name}.mp4"
    return f"/text_to_sign_demo/word/{word}.mp4"


def _published_curriculum() -> dict:
    """Both learning tracks as administrators published them in sign_materials.

    The admin Sign Materials page writes these rows, so an added, replaced or hidden
    sign reaches Learning without any code change. A track with no published rows
    stays empty and the caller keeps its shipped demo files.
    """
    tracks = {"asl": [], "wlasl": [], "numbers": []}
    seen = {"asl": set(), "wlasl": set(), "numbers": set()}
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        try:
            cur.execute(
                "SELECT category, item_key, sign_label, image_path, media_type, explanation "
                "FROM sign_materials WHERE status = 'published' "
                "ORDER BY sign_label ASC, material_id ASC"
            )
            rows = cur.fetchall()
        finally:
            cur.close()
            conn.close()
    except Exception:
        return tracks

    for raw_category, item_key, label, image_path, media_type, explanation in rows:
        track = MATERIAL_TRACKS.get((raw_category or "").strip().lower())
        key = (item_key or "").strip()
        if not track or not key:
            continue
        if track == "asl":
            key = key.upper()
        elif track == "wlasl":
            key = key.lower()
        if key in seen[track]:
            continue
        seen[track].add(key)
        kind = "video" if (media_type or "").lower() == "video" else "image"
        path = (image_path or "").strip()
        if path:
            url = path
        elif track == "asl":
            url, kind = _resolve_alphabet_url(key)
        elif track == "numbers":
            url, kind = _resolve_number_url(key)
        else:
            url, kind = _resolve_word_url(key), "video"
        tracks[track].append({
            "key": key,
            "label": (label or "").strip() or key,
            "media_url": url,
            "media_type": kind,
            "description": (explanation or "").strip(),
            # The shipped models only read the alphabet and their own word list, so
            # the page hides the camera test for a sign they cannot verify yet.
            "verifiable": (key in ASL_LETTERS if track == "asl"
                           else key in NUMBER_SIGNS if track == "numbers"
                           else key in WLASL_WORDS),
        })

    # Labels come from the admin form ("Letter A" next to "B"), so order the tracks
    # by what they teach rather than by label: A-Z, then the words alphabetically.
    tracks["asl"].sort(key=lambda item: item["key"].upper())
    tracks["wlasl"].sort(key=lambda item: item["label"].lower())
    tracks["numbers"].sort(key=lambda item: int(item["key"]) if item["key"].isdigit() else 99)
    return tracks


@learning_bp.route("/api/learning/curriculum", methods=["GET"])
def get_learning_curriculum():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    ensure_learning_progress_table()
    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)

    asl_completed = []
    wlasl_completed = []
    numbers_completed = []
    if user_id:
        cur.execute(
            "SELECT category, item_key FROM user_learning_progress WHERE user_id = %s",
            (user_id,),
        )
        for cat, item_key in cur.fetchall():
            if cat == "asl":
                asl_completed.append(item_key)
            elif cat == "wlasl":
                wlasl_completed.append(item_key)
            elif cat == "numbers":
                numbers_completed.append(item_key)

    cur.close()
    conn.close()

    published = _published_curriculum()

    asl_items = []
    for letter in ASL_LETTERS:
        url, mtype = _resolve_alphabet_url(letter)
        asl_items.append(
            {
                "key": letter,
                "label": letter,
                "media_url": url,
                "media_type": mtype,
                "description": "",
                "verifiable": True,
            }
        )

    wlasl_items = [
        {
            "key": word,
            "label": word.capitalize(),
            "media_url": _resolve_word_url(word),
            "media_type": "video",
            "description": "",
            "verifiable": True,
        }
        for word in WLASL_WORDS
    ]

    numbers_items = []
    for number in NUMBER_SIGNS:
        url, mtype = _resolve_number_url(number)
        numbers_items.append(
            {
                "key": number,
                "label": number,
                "media_url": url,
                "media_type": mtype,
                "description": "",
                "verifiable": True,
            }
        )

    # The published catalogue is the source of truth: the demo files above only
    # stand in for a track that has nothing published in sign_materials yet.
    if published["asl"]:
        asl_items = published["asl"]
    if published["wlasl"]:
        wlasl_items = published["wlasl"]
    if published["numbers"]:
        numbers_items = published["numbers"]

    response = jsonify(
        {
            "asl": {
                "total": len(asl_items),
                "completed": asl_completed,
                "items": asl_items,
            },
            "wlasl": {
                "total": len(wlasl_items),
                "completed": wlasl_completed,
                "items": wlasl_items,
            },
            "numbers": {
                "total": len(numbers_items),
                "completed": numbers_completed,
                "items": numbers_items,
            },
        }
    )
    # Progress must never be replayed from a browser cache after a page reload.
    response.headers["Cache-Control"] = "no-store"
    return response, 200


@learning_bp.get("/api/leaderboard")
@learning_bp.get("/api/learning/rank")
def learning_rank():
    public = request.path == "/api/leaderboard"
    if not public and not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    ensure_learning_progress_table()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        cur.execute("""
            SELECT user_id, username, profile_photo, special_tag, trees_claimed FROM users
            WHERE role='user' AND status<>'banned'
        """)
        profiles = {uid: {"username": name or "Learner", "photo": photo,
                          "tag": earned_tag(int(claimed or 0), tag or "")}
                    for uid, name, photo, tag, claimed in cur.fetchall()}
        user_ids = profiles.keys()
        if not public and user_id not in user_ids:
            return jsonify({"error": "Ranking is available for active learners."}), 403
        progress = {uid: {"asl": set(), "wlasl": set(), "numbers": set()}
                    for uid in user_ids}
        cur.execute("SELECT user_id, category, item_key FROM user_learning_progress")
        for uid, category, key in cur.fetchall():
            if uid in progress and (
                    (category == "asl" and key in ASL_LETTERS)
                    or (category == "wlasl" and key in WLASL_WORDS)
                    or (category == "numbers" and key in NUMBER_SIGNS)):
                progress[uid][category].add(key)
        cur.execute("SELECT quiz_id FROM quizzes WHERE status = 'active'")
        quiz_ids = {row[0] for row in cur.fetchall()}
        best = {uid: {} for uid in user_ids}
        cur.execute("SELECT user_id, quiz_id, score, total_questions FROM quiz_results")
        for uid, quiz_id, score, total in cur.fetchall():
            if uid in best and quiz_id in quiz_ids and score is not None and total and total > 0:
                percent = max(0.0, min(1.0, score / total))
                best[uid][quiz_id] = max(best[uid].get(quiz_id, 0.0), percent)
        cur.execute("SELECT user_id, SUM(amount_usd_equiv), COUNT(*) FROM donations "
                    "WHERE status='confirmed' GROUP BY user_id")
        totals, gifts = {}, {}
        for uid, value, gift_count in cur.fetchall():
            totals[uid] = float(value or 0)
            gifts[uid] = int(gift_count or 0)
        # Ranking one: half learning completion, half quiz results. Ranking two: giving only.
        parts = {}
        for uid in user_ids:
            completion = (len(progress[uid]["asl"]) / len(ASL_LETTERS) +
                          len(progress[uid]["wlasl"]) / len(WLASL_WORDS) +
                          len(progress[uid]["numbers"]) / len(NUMBER_SIGNS)) / 3
            quiz_score = sum(best[uid].values()) / len(quiz_ids) if quiz_ids else 0.0
            parts[uid] = (completion, quiz_score, 50 * completion + 50 * quiz_score)
        learners = sorted(user_ids, key=lambda uid: (-parts[uid][2], uid))
        donors = sorted((uid for uid in user_ids if totals.get(uid, 0) > 0),
                        key=lambda uid: (-totals[uid], uid))

        borders = {}
        if public:
            visible = set(learners[:20]) | set(donors[:20])
            if user_id in profiles:
                visible.add(user_id)
            if visible:
                placeholders = ",".join(["%s"] * len(visible))
                cur.execute(f"""
                    SELECT u.user_id, effect.stickers FROM users u
                    JOIN profile_border_effects effect ON effect.effect_id = u.profile_border_effect_id
                    WHERE u.user_id IN ({placeholders})
                """, tuple(sorted(visible)))
                for uid, stickers in cur.fetchall():
                    if isinstance(stickers, (str, bytes)):
                        stickers = json.loads(stickers)
                    borders[uid] = {"stickers": stickers}

        def board(order, show_score):
            rows = []
            for position, uid in enumerate(order[:20], 1):
                tag = profiles[uid]["tag"]
                row = {"rank": position, "username": profiles[uid]["username"],
                       "photo": profiles[uid]["photo"], "special_tag": tag["name"] if tag else "",
                       "trees": gifts.get(uid, 0) // 10, "profile_border": borders.get(uid)}
                if tag:
                    row["tag_details"] = tag
                if show_score:
                    row["score"] = round(parts[uid][2], 2)
                rows.append(row)
            me = None
            if user_id in order:
                place = order.index(user_id) + 1
                tag = profiles[user_id]["tag"]
                me = {"rank": place, "in_top": place <= 20,
                      "username": profiles[user_id]["username"],
                      "photo": profiles[user_id]["photo"],
                      "special_tag": tag["name"] if tag else "",
                      "trees": gifts.get(user_id, 0) // 10, "profile_border": borders.get(user_id)}
                if tag:
                    me["tag_details"] = tag
            return rows, me

        if public:
            learning_rows, learning_me = board(learners, True)
            donation_rows, donation_me = board(donors, False)
            response = jsonify(
                leaders=[{"rank": row["rank"], "username": row["username"], "photo": row["photo"]}
                         for row in learning_rows],
                learner_count=len(learners),
                personal_rank=(learners.index(user_id) + 1) if user_id in learners else None,
                learning={"title": "Learning", "subtitle": "50% completion · 50% quizzes",
                          "top": learning_rows, "me": learning_me, "total": len(learners)},
                donation={"title": "Donation", "subtitle": "100% giving",
                          "top": donation_rows, "me": donation_me, "total": len(donors)},
            )
            response.headers["Cache-Control"] = "private, no-store"
            return response
        completion, quiz_score, learning_score = parts[user_id]
        return jsonify({"rank": learners.index(user_id) + 1 if user_id in learners else None,
                        "learning_rank": learners.index(user_id) + 1 if user_id in learners else None,
                        "donation_rank": donors.index(user_id) + 1 if user_id in donors else None,
                        "learner_count": len(learners), "donor_count": len(donors),
                        "learning_score": round(learning_score, 2),
                        "learning_percent": round(completion * 100, 2),
                        "quiz_percent": round(quiz_score * 100, 2),
                        "published_quizzes": len(quiz_ids)})
    finally:
        cur.close()
        conn.close()


@learning_bp.route("/api/quizzes", methods=["GET"])
def list_active_quizzes():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)

    cur.execute(
        """
        SELECT q.quiz_id, q.title, q.description, COUNT(qq.question_id) AS question_count
        FROM quizzes q
        LEFT JOIN quiz_questions qq ON qq.quiz_id = q.quiz_id
        WHERE q.status = 'active'
        GROUP BY q.quiz_id, q.title, q.description
        ORDER BY q.quiz_id DESC
        """
    )
    rows = cur.fetchall()

    best_scores = {}
    attempt_counts = {}
    attempt_history = {}
    in_progress = {}
    finalized = set()
    if user_id:
        cur.execute(
            """
            SELECT quiz_id, score, total_questions, completed_at
            FROM quiz_results
            WHERE user_id = %s
            ORDER BY completed_at DESC, result_id DESC
            """,
            (user_id,),
        )
        for qid, score, total, completed_at in cur.fetchall():
            attempt_counts[qid] = attempt_counts.get(qid, 0) + 1
            attempt_history.setdefault(qid, []).append({
                "score": score, "total_questions": total,
                "completed_at": completed_at.isoformat() if hasattr(completed_at, "isoformat") else str(completed_at or ""),
            })
            if score is None or not total:
                continue
            current = best_scores.get(qid)
            if current is None or score / total > current["best_score"] / current["total_questions"]:
                best_scores[qid] = {"best_score": score, "total_questions": total}
        # Completed runs also have a quiz_results row; count them only once.
        cur.execute("SELECT quiz_id, status, answer_state, question_snapshot FROM quiz_attempts WHERE user_id = %s", (user_id,))
        for qid, status, raw_answers, raw_snapshot in cur.fetchall():
            if status == "finalized":
                finalized.add(qid)
            if status == "in_progress":
                in_progress[qid] = {"answered": len(_quiz_json(raw_answers, {})), "total": len(_quiz_json(raw_snapshot, []))}
                attempt_counts[qid] = attempt_counts.get(qid, 0) + 1

    cur.close()
    conn.close()

    quizzes = []
    for qid, title, desc, qcount in rows:
        quizzes.append(
            {
                "quiz_id": qid,
                "title": title,
                "description": desc or "",
                "question_count": int(qcount or 0),
                "best_result": best_scores.get(qid),
                "attempts_used": attempt_counts.get(qid, 0),
                "attempts_remaining": 0 if qid in finalized else max(0, 3 - attempt_counts.get(qid, 0)),
                "in_progress": qid in in_progress,
                "progress": in_progress.get(qid),
                "results": attempt_history.get(qid, []),
                "finished": qid in finalized or len(attempt_history.get(qid, [])) >= 3,
                "review_available": bool(attempt_history.get(qid)) and (
                    qid in finalized or len(attempt_history[qid]) >= 3
                ),
            }
        )

    return jsonify({"quizzes": quizzes}), 200


def _quiz_json(value, default):
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default
    return value if value is not None else default


def _quiz_prompt_media(value, media_type):
    if media_type == "image" and isinstance(value, str) and value.startswith("["):
        parsed = _quiz_json(value, None)
        if isinstance(parsed, list):
            return parsed
    return value or ""


def _answer_key(value):
    return str(value).strip().lower()


def _review_options(question):
    return [
        {**(option if isinstance(option, dict) else {"type": "text", "value": str(option)}),
         "key": _answer_key(index if isinstance(option, dict) else option)}
        for index, option in enumerate(question["options"])
    ]


def _review_prompt(question, number):
    return {"number": number, "question_text": question["question_text"],
            "image_path": question["image_path"], "prompt_media_type": question["prompt_media_type"],
            "options": _review_options(question), "correct_key": _answer_key(question["correct_answer"])}


@learning_bp.get("/api/quizzes/<int:quiz_id>/review")
def quiz_review(quiz_id):
    if not (session.get("user_email") or session.get("user_id")):
        return jsonify(error="Authentication required."), 401
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        if not user_id:
            return jsonify(error="User not found."), 404
        cur.execute("SELECT status FROM quizzes WHERE quiz_id=%s", (quiz_id,))
        quiz = cur.fetchone()
        if not quiz or quiz[0] != "active":
            return jsonify(error="This quiz is not available."), 404
        cur.execute("SELECT COUNT(*) FROM quiz_results WHERE quiz_id=%s AND user_id=%s", (quiz_id, user_id))
        completed = cur.fetchone()[0]
        cur.execute("""SELECT attempt_number, status, question_snapshot, answer_state
                       FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s
                       AND status IN ('completed','finalized') ORDER BY attempt_number""", (quiz_id, user_id))
        saved = cur.fetchall()
        if not completed or (completed < 3 and not any(row[1] == "finalized" for row in saved)):
            return jsonify(error="Finish this quiz to open its review."), 403

        attempts = {number: [] for number in range(1, min(3, completed) + 1)}
        snapshot = []
        for number, _, raw_snapshot, raw_answers in saved:
            if number == 0:
                continue
            attempt_questions = _quiz_json(raw_snapshot, [])
            selections = _quiz_json(raw_answers, {})
            attempts[number] = [
                {**_review_prompt(question, index),
                 "your_key": _answer_key(selections[str(question["question_id"])])
                 if str(question["question_id"]) in selections else None}
                for index, question in enumerate(attempt_questions, 1)
            ]
            if attempt_questions:
                snapshot = attempt_questions
        questions = {q["question_id"]: q for q in snapshot}
        prompts = {q["question_id"]: _review_prompt(q, index) for index, q in enumerate(snapshot, 1)}

        cur.execute("""SELECT a.question_snapshot, a.answer_state FROM quiz_attempts a
                       JOIN (SELECT user_id, MAX(attempt_number) AS latest
                             FROM quiz_attempts WHERE quiz_id=%s AND status IN ('completed','finalized')
                             GROUP BY user_id) recent
                         ON recent.user_id=a.user_id AND recent.latest=a.attempt_number
                       WHERE a.quiz_id=%s AND a.status IN ('completed','finalized')""", (quiz_id, quiz_id))
        counts = {qid: Counter() for qid in questions}
        while (peer := cur.fetchone()) is not None:
            selections = _quiz_json(peer[1], {})
            for question in _quiz_json(peer[0], []):
                qid = question["question_id"]
                answer = selections.get(str(qid))
                # Count one completed attempt per learner, and only identical versions of a question.
                if question == questions.get(qid) and answer is not None:
                    counts[qid][_answer_key(answer)] += 1
        frequent = []
        for qid, answers in counts.items():
            correct = prompts[qid]["correct_key"]
            wrong = {key: count for key, count in answers.items() if key != correct}
            missed_count = sum(wrong.values())
            if missed_count < 2:
                continue
            frequent.append({**prompts[qid], "missed": missed_count, "learners": sum(answers.values()),
                             "wrong_counts": wrong})
        frequent.sort(key=lambda item: (-item["missed"], -item["missed"] / item["learners"], item["number"]))
        response = jsonify(attempts=[{"number": number, "questions": items}
                                     for number, items in sorted(attempts.items())], frequent=frequent[:5])
        response.headers["Cache-Control"] = "private, no-store"
        return response
    finally:
        cur.close()
        conn.close()


def _quiz_attempt_payload(attempt_id, quiz_id, title, snapshot, answers, attempt_number):
    # Correct answers never leave the server while the quiz is in progress.
    return {"attempt_id": attempt_id, "quiz_id": quiz_id, "title": title,
            "attempt_number": attempt_number, "answers": answers,
            "questions": [{key: value for key, value in question.items() if key != "correct_answer"}
                          for question in snapshot]}


@learning_bp.post("/api/quizzes/<int:quiz_id>/finalize")
def finalize_quiz(quiz_id):
    if not (session.get("user_email") or session.get("user_id")):
        return jsonify(error="Authentication required."), 401
    if request.headers.get("X-Signrest-Request") != "finish-quiz":
        return jsonify(error="Use the Finish button to finish this quiz."), 403
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        cur.execute("SELECT user_id FROM users WHERE user_id=%s FOR UPDATE", (user_id,))
        if not cur.fetchone():
            return jsonify(error="User not found."), 404
        cur.execute("SELECT status FROM quizzes WHERE quiz_id=%s FOR UPDATE", (quiz_id,))
        quiz = cur.fetchone()
        if not quiz or quiz[0] != "active":
            return jsonify(error="This quiz is not available."), 404
        cur.execute("SELECT COUNT(*) FROM quiz_results WHERE quiz_id=%s AND user_id=%s", (quiz_id, user_id))
        completed = cur.fetchone()[0]
        if not completed:
            return jsonify(error="Submit at least one attempt before finishing."), 409
        if _quiz_finalized(cur, quiz_id, user_id):
            return jsonify(finished=True)

        cur.execute("""SELECT attempt_id FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s
                       AND status='completed' ORDER BY attempt_number DESC LIMIT 1 FOR UPDATE""", (quiz_id, user_id))
        latest = cur.fetchone()
        cur.execute("""UPDATE quiz_attempts SET status='abandoned'
                       WHERE quiz_id=%s AND user_id=%s AND status='in_progress'""", (quiz_id, user_id))
        if latest:
            cur.execute("UPDATE quiz_attempts SET status='finalized' WHERE attempt_id=%s", (latest[0],))
        else:
            # Older quizzes stored scores only. Keep their result and record the decision separately.
            cur.execute("""INSERT INTO quiz_attempts (quiz_id,user_id,attempt_number,status,question_snapshot,
                           answer_state,started_at,completed_at) VALUES (%s,%s,0,'finalized','[]','{}',%s,%s)""",
                        (quiz_id, user_id, datetime.now(timezone.utc), datetime.now(timezone.utc)))
        conn.commit()
        realtime.publish_quizzes_changed("quiz-finalized", quiz_id=quiz_id, user_id=user_id)
        return jsonify(finished=True)
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def _quiz_finalized(cur, quiz_id, user_id):
    cur.execute("""SELECT COUNT(*) FROM quiz_attempts
                   WHERE quiz_id=%s AND user_id=%s AND status='finalized'""", (quiz_id, user_id))
    return cur.fetchone()[0] > 0


@learning_bp.route("/api/quizzes/<int:quiz_id>/attempts", methods=["POST"])
def start_or_resume_quiz(quiz_id):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        if not user_id:
            return jsonify({"error": "User not found."}), 404
        cur.execute("SELECT user_id FROM users WHERE user_id=%s FOR UPDATE", (user_id,))
        if not cur.fetchone():
            return jsonify({"error": "User not found."}), 404
        cur.execute("SELECT title, status FROM quizzes WHERE quiz_id=%s FOR UPDATE", (quiz_id,))
        quiz = cur.fetchone()
        if not quiz or quiz[1] != "active":
            return jsonify({"error": "This quiz is not available."}), 404
        if _quiz_finalized(cur, quiz_id, user_id):
            return jsonify(error="You have already finished this quiz."), 409
        cur.execute("""SELECT attempt_id, question_snapshot, answer_state, attempt_number
                       FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s AND status='in_progress'
                       ORDER BY attempt_number DESC LIMIT 1 FOR UPDATE""", (quiz_id, user_id))
        existing = cur.fetchone()
        if existing:
            snapshot, answers = _quiz_json(existing[1], []), _quiz_json(existing[2], {})
            conn.commit()
            return jsonify(_quiz_attempt_payload(existing[0], quiz_id, quiz[0], snapshot, answers, existing[3]))
        cur.execute("SELECT COUNT(*) FROM quiz_results WHERE quiz_id=%s AND user_id=%s", (quiz_id, user_id))
        completed = cur.fetchone()[0]
        cur.execute("SELECT COALESCE(MAX(attempt_number),0) FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s", (quiz_id, user_id))
        attempt_number = max(completed, cur.fetchone()[0]) + 1
        if attempt_number > 3:
            return jsonify({"error": "You have used all three attempts for this quiz."}), 409
        cur.execute("""SELECT question_id, question_text, image_path, options, question_kind,
                       prompt_media_type, correct_answer FROM quiz_questions WHERE quiz_id=%s
                       ORDER BY display_order, question_id""", (quiz_id,))
        rows = cur.fetchall()
        if not rows or any(row[4] != "multiple_choice" for row in rows):
            return jsonify({"error": "This quiz is not available for multiple-choice play."}), 409
        snapshot = [{"question_id": row[0], "question_text": row[1] or "",
                     "image_path": _quiz_prompt_media(row[2], row[5]),
                     "options": _quiz_json(row[3], []), "question_kind": row[4],
                     "prompt_media_type": row[5] or "text", "correct_answer": row[6]} for row in rows]
        if any(not isinstance(q["options"], list) or len(q["options"]) != 4 for q in snapshot):
            return jsonify({"error": "This quiz has invalid answer options."}), 409
        cur.execute("""INSERT INTO quiz_attempts (quiz_id,user_id,attempt_number,status,question_snapshot,answer_state,started_at)
                       VALUES (%s,%s,%s,'in_progress',%s,%s,%s)""",
                    (quiz_id, user_id, attempt_number, json.dumps(snapshot), "{}", datetime.now(timezone.utc)))
        attempt_id = cur.lastrowid
        conn.commit()
        return jsonify(_quiz_attempt_payload(attempt_id, quiz_id, quiz[0], snapshot, {}, attempt_number)), 201
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


@learning_bp.route("/api/quiz-attempts/<int:attempt_id>/answer", methods=["POST"])
def save_quiz_answer(attempt_id):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    data = request.get_json(silent=True) or {}
    question_id, answer = data.get("question_id"), data.get("answer")
    if type(question_id) is not int or not isinstance(answer, str):
        return jsonify({"error": "Invalid answer."}), 400
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        cur.execute("""SELECT status, question_snapshot, answer_state FROM quiz_attempts
                       WHERE attempt_id=%s AND user_id=%s FOR UPDATE""", (attempt_id, user_id))
        row = cur.fetchone()
        if not row:
            return jsonify({"error": "Attempt not found."}), 404
        if row[0] != "in_progress":
            return jsonify({"error": "This attempt has already finished."}), 409
        snapshot, answers = _quiz_json(row[1], []), _quiz_json(row[2], {})
        question = next((q for q in snapshot if q["question_id"] == question_id), None)
        if not question:
            return jsonify({"error": "Question not found in this attempt."}), 400
        options = question["options"]
        allowed = [str(i) for i in range(len(options))] if options and all(isinstance(o, dict) for o in options) else [str(o) for o in options]
        if answer not in allowed:
            return jsonify({"error": "Invalid answer option."}), 400
        answers[str(question_id)] = answer
        cur.execute("UPDATE quiz_attempts SET answer_state=%s WHERE attempt_id=%s", (json.dumps(answers), attempt_id))
        conn.commit()
        return jsonify({"answered": len(answers), "total_questions": len(snapshot)})
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


@learning_bp.route("/api/quiz-attempts/<int:attempt_id>/finish", methods=["POST"])
def finish_quiz_attempt(attempt_id):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        cur.execute("SELECT user_id FROM users WHERE user_id=%s FOR UPDATE", (user_id,))
        if not cur.fetchone():
            return jsonify(error="User not found."), 404
        cur.execute("""SELECT quiz_id, status, question_snapshot, answer_state FROM quiz_attempts
                       WHERE attempt_id=%s AND user_id=%s FOR UPDATE""", (attempt_id, user_id))
        row = cur.fetchone()
        if not row:
            return jsonify({"error": "Attempt not found."}), 404
        if row[1] not in ("in_progress", "completed", "finalized"):
            return jsonify({"error": "This attempt cannot be submitted."}), 409
        snapshot, answers = _quiz_json(row[2], []), _quiz_json(row[3], {})
        if not snapshot or any(str(q["question_id"]) not in answers for q in snapshot):
            return jsonify({"error": "Please answer every question before submitting."}), 400
        score = sum(1 for q in snapshot if _answer_key(answers[str(q["question_id"])]) == _answer_key(q["correct_answer"]))
        if row[1] == "in_progress":
            now = datetime.now(timezone.utc)
            cur.execute("INSERT INTO quiz_results (quiz_id,user_id,score,total_questions,completed_at) VALUES (%s,%s,%s,%s,%s)",
                        (row[0], user_id, score, len(snapshot), now))
            cur.execute("UPDATE quiz_attempts SET status='completed', completed_at=%s WHERE attempt_id=%s", (now, attempt_id))
            conn.commit()
            # Committed first, so a page that reloads on the event reads the new result.
            realtime.publish_quizzes_changed("attempt-finished", quiz_id=row[0], user_id=user_id)
            realtime.publish_ranking_changed("quiz", user_id=user_id)
        return jsonify({"quiz_id": row[0], "score": score, "total_questions": len(snapshot)})
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


@learning_bp.route("/api/quizzes/<int:quiz_id>", methods=["GET"])
def get_quiz_detail(quiz_id: int):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    conn = get_db_connection()
    cur = conn.cursor()

    user_id = resolve_user_id(cur)
    cur.execute("SELECT attempt_id FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s AND status='in_progress' LIMIT 1", (quiz_id, user_id))
    if not cur.fetchone():
        cur.close()
        conn.close()
        return jsonify({"error": "Start a quiz attempt to view its questions."}), 409

    cur.execute(
        "SELECT quiz_id, title, description FROM quizzes WHERE quiz_id = %s AND status = 'active'",
        (quiz_id,),
    )
    qrow = cur.fetchone()
    if not qrow:
        cur.close()
        conn.close()
        return jsonify({"error": "Quiz not found."}), 404

    cur.execute(
        """
        SELECT question_id, question_text, image_path, options, question_kind, prompt_media_type
        FROM quiz_questions
        WHERE quiz_id = %s
        ORDER BY display_order ASC, question_id ASC
        """,
        (quiz_id,),
    )
    questions = []
    for qid, qtext, img_path, raw_opts, question_kind, prompt_media_type in cur.fetchall():
        parsed_opts = raw_opts
        if isinstance(raw_opts, str):
            try:
                parsed_opts = json.loads(raw_opts)
            except Exception:
                parsed_opts = [o.strip() for o in raw_opts.split(",") if o.strip()]
        if not isinstance(parsed_opts, list):
            parsed_opts = []

        questions.append(
            {
                "question_id": qid,
                "question_text": qtext or "",
                "image_path": _quiz_prompt_media(img_path, prompt_media_type),
                "question_kind": question_kind or "multiple_choice",
                "prompt_media_type": prompt_media_type or "text",
                "options": parsed_opts,
            }
        )

    cur.close()
    conn.close()

    return jsonify(
        {
            "quiz_id": qrow[0],
            "title": qrow[1],
            "description": qrow[2] or "",
            "questions": questions,
        }
    ), 200


@learning_bp.route("/api/quizzes/<int:quiz_id>/submit", methods=["POST"])
def submit_quiz_attempt(quiz_id: int):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    answers = data.get("answers") or {}
    if not isinstance(answers, dict):
        return jsonify({"error": "Answers must be provided for each question."}), 400

    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)
    if not user_id:
        cur.close()
        conn.close()
        return jsonify({"error": "User not found."}), 404

    # Serialize attempts for a user so concurrent submissions cannot exceed
    # the three-attempt limit. The lock is released on commit or rollback.
    cur.execute("SELECT user_id FROM users WHERE user_id = %s FOR UPDATE", (user_id,))
    if not cur.fetchone():
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "User not found."}), 404
    cur.execute("SELECT status FROM quizzes WHERE quiz_id = %s FOR UPDATE", (quiz_id,))
    quiz = cur.fetchone()
    if not quiz or quiz[0] != "active":
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "This quiz is not available."}), 404
    cur.execute("SELECT COUNT(*) FROM quiz_results WHERE quiz_id = %s AND user_id = %s", (quiz_id, user_id))
    if cur.fetchone()[0] >= 3:
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "You have used all three attempts for this quiz."}), 409
    if _quiz_finalized(cur, quiz_id, user_id):
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify(error="You have already finished this quiz."), 409
    cur.execute("SELECT COUNT(*) FROM quiz_attempts WHERE quiz_id=%s AND user_id=%s AND status='in_progress'", (quiz_id, user_id))
    if cur.fetchone()[0]:
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "Resume your in-progress quiz instead."}), 409

    cur.execute(
        "SELECT question_id, correct_answer, question_kind, options FROM quiz_questions WHERE quiz_id = %s ORDER BY display_order ASC, question_id ASC",
        (quiz_id,),
    )
    qrows = cur.fetchall()
    if not qrows:
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "Quiz has no questions."}), 400

    if any(kind != "multiple_choice" for _qid, _correct, kind, _options in qrows):
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "Camera quiz questions are not available yet."}), 409

    def _saved_option_rows(raw) -> bool:
        saved = _quiz_json(raw, None)
        return isinstance(saved, list) and bool(saved) and all(
            isinstance(option, dict) for option in saved)

    if any(_saved_option_rows(raw) for _qid, _correct, _kind, raw in qrows):
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "Please use the saved quiz attempt to submit this quiz."}), 409

    if any(not isinstance(answers.get(str(qid)), str) or not answers[str(qid)].strip()
           for qid, _correct, _kind, _options in qrows):
        conn.rollback()
        cur.close()
        conn.close()
        return jsonify({"error": "Please answer every question before submitting."}), 400

    total_questions = len(qrows)
    score = 0

    for qid, correct_ans, _kind, raw_options in qrows:
        user_choice = str(answers.get(str(qid), "")).strip()
        try:
            options = json.loads(raw_options) if isinstance(raw_options, str) else raw_options
        except (ValueError, TypeError):
            options = []
        if isinstance(options, list) and options and all(isinstance(option, dict) for option in options):
            if user_choice not in {str(index) for index in range(len(options))}:
                conn.rollback()
                cur.close()
                conn.close()
                return jsonify({"error": "Invalid answer option."}), 400
            is_correct = user_choice == str(correct_ans)
        else:
            is_correct = user_choice.lower() == str(correct_ans).strip().lower()
        if is_correct:
            score += 1
    cur.execute(
        """
        INSERT INTO quiz_results (quiz_id, user_id, score, total_questions, completed_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (quiz_id, user_id, score, total_questions, datetime.now(timezone.utc)),
    )
    conn.commit()
    cur.close()
    conn.close()

    return jsonify(
        {
            "quiz_id": quiz_id,
            "score": score,
            "total_questions": total_questions,
        }
    ), 200


# ---------------------------------------------------------------------------
# Camera sign test
#
# Opening a lesson no longer grants progress. The user shows the sign to the
# camera first; the frame goes through the same alphabet / word model the
# translator uses, and progress is written only when the model reads the sign
# the lesson asked for.
# ---------------------------------------------------------------------------

PRACTICE_SESSIONS = {}
PRACTICE_LOCK = threading.Lock()


class LetterPractice:
    """One alphabet handshape, read the way live.py reads a webcam.

    One VIDEO detector lives for the whole session (the old still-image path
    built a MediaPipe model per frame without a hand, which is what dropped
    frames and heated the CPU), and the letter only counts once the vote
    window agrees, so a random handshape cannot pass on a single lucky frame.
    """

    def __init__(self, target: str):
        self.target = target.strip().upper()
        self.settings = validate_settings(None)
        self.backend, self.labels = get_backend(
            self.settings["backend"], self.settings["profile"])
        # Built on the first JPEG frame: a browser-tracker lesson never needs it.
        self.detector = None
        self.recovery = (
            hand_backend.Recovery(
                conf=self.settings["recover_conf"],
                after=self.settings["recover"],
                every=self.settings["recover_every"],
                flip=self.settings["recover_flip"],
            ) if self.settings["recover"] else None
        )
        # Same vote window, hold and confidence gate as the translator's
        # LiveSession, so a lesson reads a letter the way the translator does.
        self.smoother = landmark_live.Smoother(
            conf=self.settings["conf"], vote=self.settings["vote"],
            hold=self.settings["hold"])
        self.filter = (
            smoothing.LandmarkFilter() if smoothing.smoothing_enabled() else None)
        # J and Z are not among the classifier's 24 static classes. The shared
        # motion decider reads the pinky trajectory for J and the index trajectory
        # for Z, so this practice camera follows the same live recognition path.
        self.motion = landmark_live.MotionDecider()
        # Body/face trace for the overlay only; the letter reading is unchanged.
        self.pose = PoseOverlay()
        # The pose pass is heavy next to the hand model and the answer never needs
        # it, so it runs on a worker thread and the last payload is shown meanwhile.
        self._pose_lock = threading.Lock()
        self._pose_busy = False
        self._pose_payload = {"head": {"lines": [], "dots": []}, "body": []}
        self.started_at = time.monotonic()
        self.streak = 0
        self.frames = 0
        self.last_frame_ms = 0.0

    def frame(self, image=None, landmarks=None, from_browser=False):
        started = time.perf_counter()
        self.frames += 1
        overlay = {"hands": [], "head": {"lines": [], "dots": []}, "body": []}
        with self._pose_lock:
            payload = self._pose_payload
        overlay["head"] = payload["head"]
        overlay["body"] = payload["body"]
        if image is not None:
            image = reduce_image(image)
            self._pose_tick(image_to_rgb(image))
        if from_browser:
            # The page's hand tracker already read the frame; use its points
            # exactly the way the translator's LiveSession does.
            lms = (None if landmarks is None
                   else np.asarray(landmarks, dtype=np.float32))
            self.streak = 0 if lms is not None else self.streak + 1
        else:
            if self.detector is None:
                self.detector = hand_backend.create_detector(static=False)
            bgr = image_to_bgr(image)
            timestamp_ms = int((time.monotonic() - self.started_at) * 1000)
            result, _how = hand_backend.detect_frame(
                self.detector, bgr, timestamp_ms, self.recovery,
                empty_streak=self.streak + 1,
            )
            self.streak = self.streak + 1 if result.landmarks is None else 0
            lms = result.landmarks
        now = time.time()
        self.last_frame_ms = (time.perf_counter() - started) * 1000.0

        if lms is None:
            if self.filter is not None:
                self.filter.reset()
            self.motion.reset()
            self.smoother.step(None, 0.0, now, hand_present=False)
            return {
                "matched": False,
                "predicted": "",
                "confidence": 0.0,
                "held": "",
                "hands": [],
                "head": overlay["head"],
                "body": overlay["body"],
                "frame_ms": self.last_frame_ms,
                "hint": "No hand detected. Move your hand into the camera view.",
            }

        motion_lms = (
            self.filter(lms, time.monotonic()) if self.filter is not None else lms)
        probabilities = self.backend(normalize.features(lms))
        call = landmark_live.frame_call(
            probabilities, self.labels, self.settings["conf"],
            self.settings["margin"], pairs=self.settings["pairs"],
        )
        top1 = call["top3"][0][0] if call["top3"] else ""
        # A stroke the J/Z head names overrides this frame's static reading: the
        # classifier has no J or Z to offer, so the hand-written letter is all it
        # can say about a hook or a zigzag.
        motion_letter = self.motion.update(
            now, motion_lms, top1, call["conf"])
        motion_blocked = self.motion.blocks_static(top1, now)
        static_vote = None if motion_blocked else call["letter"]
        held, _committed, held_conf = self.smoother.step(
            static_vote, call["conf"], now, hand_present=True, gate=0.0)
        if motion_letter:
            held = motion_letter
            held_conf = float(self.motion.last_probs.get(motion_letter, 1.0))
        confidence = float(held_conf if held else call["conf"])
        # A fired stroke already cleared the head's own threshold, so the static
        # pass-confidence gate must not reject it afterwards.
        matched = bool(
            held
            and held.upper() == self.target
            and (motion_letter is not None or confidence >= LETTER_PASS_CONF)
        )
        return {
            "matched": matched,
            "predicted": held or ("" if motion_blocked else top1),
            "confidence": confidence,
            "held": held or "",
            "hands": [hand_points(lms)],
            "head": overlay["head"],
            "body": overlay["body"],
            "frame_ms": self.last_frame_ms,
            "hint": (
                (f"Trace the {self.target} stroke in one clear motion."
                 if self.target in ("J", "Z") else
                 "Checking the hand movement before choosing I/J or X/Z.")
                if motion_blocked else
                ("" if held else "Hold the sign steady in the middle of the frame.")
            ),
        }

    def _pose_tick(self, rgb):
        """One throttled Holistic pass on a worker thread; the frame never waits."""
        with self._pose_lock:
            if self._pose_busy:
                return
            self._pose_busy = True

        def run():
            try:
                payload = self.pose.update(rgb)
            except Exception:
                payload = None
            with self._pose_lock:
                if payload is not None:
                    self._pose_payload = payload
                self._pose_busy = False

        threading.Thread(target=run, name="practice-pose", daemon=True).start()

    def close(self):
        try:
            if self.detector is not None:
                self.detector.close()
        finally:
            self.pose.close()
            if self.recovery is not None:
                self.recovery.close()


class WordPractice:
    """One word checked with the live word model, which reads a whole sign."""

    def __init__(self, target: str):
        self.target = target.strip().lower()
        self.session = WordLiveSession(None)

    def frame(self, image):
        state = self.session.process_frame(image)
        said = re.findall(r"[a-z']+", str(state.get("text") or "").lower())
        committed = str(state.get("committed_word") or "").strip().lower()
        top3 = state.get("top3") or []
        predicted, confidence = (
            (top3[0][0], float(top3[0][1] or 0.0)) if top3 else ("", 0.0)
        )
        hands = state.get("hand_in_frame") or (False, False)
        overlay = state.get("overlay") or {}
        return {
            # The phrase builder rewrites some words ("me" -> "I",
            # "thanks" -> "thank you"); match the label the model committed.
            "matched": committed == self.target or self.target in said,
            "predicted": predicted,
            "confidence": confidence,
            "hands": overlay.get("hands") or [],
            "head": overlay.get("head") or {"lines": [], "dots": []},
            "body": overlay.get("body") or [],
            "frame_ms": float(state.get("frame_ms") or 0.0),
            "hint": "" if any(hands) else "No hand detected. Sign the word facing the camera.",
        }

    def close(self):
        self.session.close()


def _practice_caller_id() -> int | None:
    if not session.get("user_email") and not session.get("user_id"):
        return None
    try:
        raw = session.get("user_id")
        return int(raw) if raw else None
    except (TypeError, ValueError):
        return None


def _close_practice(entry) -> None:
    try:
        entry["engine"].close()
    except Exception:
        pass


def _sweep_practice_sessions(now: float) -> None:
    expired = [
        key for key, entry in PRACTICE_SESSIONS.items()
        if now - entry["started"] > PRACTICE_TTL_SECONDS
    ]
    for key in expired:
        _close_practice(PRACTICE_SESSIONS.pop(key))


@learning_bp.route("/api/learning/practice/start", methods=["POST"])
def start_learning_practice():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    category = (data.get("category") or "").strip().lower()
    item_key = (data.get("item_key") or "").strip()

    if category == "asl":
        item_key = item_key.upper()
        if item_key not in ASL_LETTERS:
            return jsonify({"error": "Unknown alphabet sign."}), 400
    elif category == "wlasl":
        item_key = item_key.lower()
        if item_key not in WLASL_WORDS:
            return jsonify({"error": "Unknown word sign."}), 400
    else:
        return jsonify({"error": "Invalid category or item_key."}), 400

    ensure_learning_progress_table()
    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)
    cur.close()
    conn.close()
    if not user_id:
        return jsonify({"error": "User not found."}), 404

    try:
        engine = LetterPractice(item_key) if category == "asl" else WordPractice(item_key)
    except Exception as exc:
        return jsonify({"error": f"Could not load the sign model: {exc}"}), 503

    session_id = uuid.uuid4().hex
    now = time.monotonic()
    with PRACTICE_LOCK:
        _sweep_practice_sessions(now)
        PRACTICE_SESSIONS[session_id] = {
            "engine": engine,
            "user_id": user_id,
            "category": category,
            "item_key": item_key,
            "recorded": False,
            "started": now,
        }

    return jsonify(
        {"session_id": session_id, "category": category, "item_key": item_key}
    ), 200


@learning_bp.route("/api/learning/practice/frame", methods=["POST"])
def learning_practice_frame():
    caller_id = _practice_caller_id()
    if caller_id is None:
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    image_data = data.get("image")
    landmarks = data.get("landmarks")
    has_browser_landmarks = "landmarks" in data
    if not session_id or (image_data is None and not has_browser_landmarks):
        return jsonify({"error": "session_id and image or landmarks are required."}), 400

    with PRACTICE_LOCK:
        entry = PRACTICE_SESSIONS.get(session_id)
    if entry is None:
        return jsonify({"error": "This test session expired. Open the test again."}), 404
    if entry["user_id"] != caller_id:
        return jsonify({"error": "This test session belongs to another user."}), 403

    if landmarks is not None:
        try:
            landmarks = np.asarray(landmarks, dtype=np.float32)
        except (TypeError, ValueError):
            landmarks = None
        if (landmarks is None or landmarks.shape != (21, 3)
                or not np.isfinite(landmarks).all()):
            return jsonify({"error": "landmarks must be 21 [x, y, z] points"}), 400

    try:
        image = decode_image(image_data) if image_data is not None else None
        if entry["category"] == "asl":
            state = entry["engine"].frame(
                image, landmarks, from_browser=has_browser_landmarks)
        else:
            if image is None:
                return jsonify({"error": "image is required for word tests."}), 400
            state = entry["engine"].frame(image)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    if state.get("matched") and not entry["recorded"]:
        _save_progress(entry["user_id"], entry["category"], entry["item_key"])
        entry["recorded"] = True
        state["saved"] = True

    state["passed"] = bool(state.get("matched"))
    state["category"] = entry["category"]
    state["item_key"] = entry["item_key"]
    return jsonify(state), 200


@learning_bp.route("/api/learning/practice/stop", methods=["POST"])
def stop_learning_practice():
    caller_id = _practice_caller_id()
    if caller_id is None:
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    with PRACTICE_LOCK:
        entry = PRACTICE_SESSIONS.get(data.get("session_id"))
        if entry is not None and entry["user_id"] != caller_id:
            return jsonify({"error": "This test session belongs to another user."}), 403
        PRACTICE_SESSIONS.pop(data.get("session_id"), None)

    if entry is None:
        return jsonify({"stopped": False}), 200
    _close_practice(entry)
    return jsonify({"stopped": True}), 200


def _save_progress_background(user_id: int, category: str, item_key: str) -> None:
    try:
        ensure_learning_progress_table()
        _save_progress(user_id, category, item_key)
    except Exception:
        pass


@learning_bp.route("/api/learning/practice/verify", methods=["POST"])
def verify_learning_practice():
    """Check the live session's current reading against the lesson item.

    Recognition runs on api.py's live endpoints; this only reads the session's
    latest state and queues the progress write, so it never blocks the camera.
    """
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    live_id = data.get("session_id")
    category = (data.get("category") or "").strip().lower()
    item_key = (data.get("item_key") or "").strip()
    if not live_id or category not in ("asl", "wlasl", "numbers"):
        return jsonify({"error": "session_id and category are required."}), 400

    if category == "asl":
        item_key = item_key.upper()
        if item_key not in ASL_LETTERS:
            return jsonify({"error": "Unknown alphabet sign."}), 400
        with SESSIONS_LOCK:
            live = SESSIONS.get(live_id)
    elif category == "numbers":
        if item_key not in NUMBER_SIGNS:
            return jsonify({"error": "Unknown number sign."}), 400
        with NUMBER_SESSIONS_LOCK:
            live = NUMBER_SESSIONS.get(live_id)
    else:
        item_key = item_key.lower()
        if item_key not in WLASL_WORDS:
            return jsonify({"error": "Unknown word sign."}), 400
        with WORD_SESSIONS_LOCK:
            live = WORD_SESSIONS.get(live_id)
    if live is None:
        return jsonify({"error": "This test session expired. Open the test again."}), 404

    raw_user_id = session.get("user_id")
    if raw_user_id:
        user_id = int(raw_user_id)
    else:
        conn = get_db_connection()
        cur = conn.cursor()
        user_id = resolve_user_id(cur)
        cur.close()
        conn.close()
    if not user_id:
        return jsonify({"error": "User not found."}), 404
    if live.owner is not None and str(live.owner) != str(user_id):
        return jsonify({"error": "This test session belongs to another user."}), 403

    try:
        with live.lock:
            state = live.response()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    if category == "asl":
        held = str(state.get("held") or "").upper()
        confidence = float(state.get("held_confidence") or state.get("confidence") or 0.0)
        letter = str(state.get("letter") or "")
        # J and Z are motion strokes: they are typed into the text feed rather
        # than held as a static handshape.
        matched = (
            (held == item_key and confidence >= LETTER_PASS_CONF)
            or (item_key in ASL_VIDEO_LETTERS
                and item_key in str(state.get("text") or "").upper())
        )
        predicted = held or ("" if letter in ("", "-") else letter)
    elif category == "numbers":
        held = str(state.get("held") or "")
        confidence = float(state.get("held_confidence") or state.get("confidence") or 0.0)
        matched = held == item_key and confidence >= LETTER_PASS_CONF
        predicted = held or ("" if str(state.get("letter") or "-") == "-" else str(state["letter"]))
    else:
        said = re.findall(r"[a-z']+", str(state.get("text") or "").lower())
        committed = str(state.get("committed_word") or "").strip().lower()
        # The phrase builder renders "me" as "I" and "thanks" as "thank you",
        # so the rendered text alone cannot prove those words were signed.
        try:
            raw_words = [str(w).strip().lower() for w in live.predictor.phrases.words]
        except Exception:
            raw_words = []
        matched = committed == item_key or item_key in said or item_key in raw_words
        top3 = state.get("top3") or []
        predicted = top3[0][0] if top3 else ""
        # A hedged pair (good/thanks, sorry/me, now/today) is never typed, but
        # the model's top word is still the practised one. Only hedge hints end
        # with "?", and decide() emits them only after confidence and margin
        # already passed, so this accepts that reading for the practice check
        # without touching the model or its thresholds.
        reason = str(state.get("reason") or "")
        if (not matched and predicted == item_key
                and reason.endswith("?") and "/" in reason):
            matched = True
        confidence = float(top3[0][1] or 0.0) if top3 else 0.0

    saved = False
    if matched and not getattr(live, "learning_saved", False):
        live.learning_saved = True
        saved = True
        threading.Thread(
            target=_save_progress_background,
            args=(user_id, category, item_key),
            name="learning-progress-save",
            daemon=True,
        ).start()

    overlay = state.get("overlay") or {}
    return jsonify({
        "matched": bool(matched),
        "passed": bool(matched),
        "saved": saved,
        "predicted": predicted,
        "confidence": confidence,
        "category": category,
        "item_key": item_key,
        "hands": overlay.get("hands") or [],
        "head": overlay.get("head") or {"lines": [], "dots": []},
        "body": overlay.get("body") or [],
    }), 200
