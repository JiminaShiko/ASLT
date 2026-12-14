import json
from contextlib import closing
from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify, request, session
from mysql.connector import Error, errorcode
from auth_utils import resolve_user_id
from config.cloudinary import upload_to_cloudinary
from config.database.db_connection import get_db_connection

cursor_bp = Blueprint("cursor_effects", __name__)

ALLOWED_EXTS = {".png", ".webp", ".gif"}


def ensure_cursor_pointer_schema():
    with closing(get_db_connection()) as conn, conn.cursor() as cur:
        for name, definition in (
            ("pointer_effect_id", "INT NULL"),
            ("pointer_effect_size", "TINYINT UNSIGNED NOT NULL DEFAULT 26"),
            ("pointer_effect_enabled", "BOOLEAN NOT NULL DEFAULT TRUE"),
        ):
            cur.execute("SHOW COLUMNS FROM users LIKE %s", (name,))
            if not cur.fetchone():
                try:
                    cur.execute(f"ALTER TABLE users ADD COLUMN {name} {definition}")
                except Error as error:
                    if error.errno != errorcode.ER_DUP_FIELDNAME:
                        raise

        cur.execute("SHOW COLUMNS FROM cursor_effects LIKE 'pointer_alignment'")
        if not cur.fetchone():
            try:
                cur.execute("ALTER TABLE cursor_effects ADD COLUMN pointer_alignment JSON NULL")
            except Error as error:
                if error.errno != errorcode.ER_DUP_FIELDNAME:
                    raise

        cur.execute("SHOW COLUMNS FROM cursor_effects LIKE 'effect_type'")
        column = cur.fetchone()
        if column and column[1].lower().startswith("enum(") and "'pointer'" not in column[1]:
            cur.execute("""ALTER TABLE cursor_effects MODIFY COLUMN effect_type
                           ENUM('trail', 'click', 'both', 'pointer') NULL DEFAULT 'both'""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cursor_default_settings (
                settings_id TINYINT UNSIGNED NOT NULL PRIMARY KEY,
                effect_id INT NOT NULL
            )
        """)
        conn.commit()


def new_account_cursor_selections(cursor):
    """Return the initial trail, click, and pointer IDs for a newly created account."""
    cursor.execute("""
        SELECT e.effect_id, COALESCE(e.effect_type, 'both') AS effect_type
        FROM cursor_default_settings s
        JOIN cursor_effects e ON e.effect_id = s.effect_id
        WHERE s.settings_id = 1 AND e.status = 'active' AND e.created_by_user_id IS NULL
    """)
    effect = cursor.fetchone()
    if not effect:
        return None, None, None
    effect_id, kind = effect["effect_id"], effect["effect_type"]
    return (
        effect_id if kind in {"trail", "both"} else None,
        effect_id if kind in {"click", "both"} else None,
        effect_id if kind == "pointer" else None,
    )


def read_element_transform(value):
    flip, flip_y = value.get("flip", False), value.get("flip_y", False)
    rotation = value.get("rotation", 0)
    if not isinstance(flip, bool) or not isinstance(flip_y, bool):
        return None
    if type(rotation) not in (int, float) or not -180 <= rotation <= 180:
        return None
    return {"flip": flip, "flip_y": flip_y, "rotation": rotation}


def read_pointer_alignment(value):
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except (ValueError, UnicodeError):
            return None
    if not isinstance(value, dict) or set(value) - {"flip", "flip_y", "rotation"} != {"x", "y", "scale"}:
        return None
    if read_element_transform(value) is None:
        return None
    bounds = {"x": (0, 1), "y": (0, 1), "scale": (.5, 4)}
    if any(type(value[key]) not in (int, float) or not lower <= value[key] <= upper
           for key, (lower, upper) in bounds.items()):
        return None
    return value


def _ensure_seen_table(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS cursor_effect_selections (
        user_id INT NOT NULL, effect_id INT NOT NULL,
        PRIMARY KEY (user_id, effect_id)
    )""")


@cursor_bp.get("/api/cursor-pointer")
def current_cursor_pointer():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify(error="Authentication required."), 401

    with closing(get_db_connection()) as conn, conn.cursor() as cur:
        user_id = resolve_user_id(cur)
        if not user_id:
            return jsonify(error="User record not found."), 404
        cur.execute("""
            SELECT u.pointer_effect_size, u.pointer_effect_enabled, e.effect_id,
                   e.effect_path, e.pointer_alignment
            FROM users u
            LEFT JOIN cursor_effects e ON e.effect_id = u.pointer_effect_id
                AND e.status = 'active' AND e.effect_type = 'pointer'
                AND (e.created_by_user_id IS NULL OR e.created_by_user_id = u.user_id)
            WHERE u.user_id = %s
        """, (user_id,))
        row = cur.fetchone()
        if not row:
            return jsonify(error="User record not found."), 404
        size, enabled, effect_id, path, alignment = row
        effect = {"effect_id": effect_id, "effect_path": path,
                  "pointer_alignment": read_pointer_alignment(alignment)} if effect_id else None
    response = jsonify(pointer_effect=effect, pointer_effect_enabled=bool(enabled), pointer_effect_size=size or 26)
    response.headers["Cache-Control"] = "private, no-store"
    return response


@cursor_bp.route("/api/cursor-effects", methods=["GET"])
def list_cursor_effects():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)
    if not user_id:
        cur.close()
        conn.close()
        return jsonify({"error": "User record not found."}), 404
    _ensure_seen_table(cur)

    # Fetch global effects + this user's own custom stickers, newest first (`ORDER BY effect_id DESC`)
    cur.execute(
        """
        SELECT e.effect_id, e.effect_name, e.effect_path, e.effect_type, e.created_by_user_id,
               s.effect_id IS NOT NULL, e.pointer_alignment
        FROM cursor_effects e
        LEFT JOIN cursor_effect_selections s ON s.effect_id = e.effect_id AND s.user_id = %s
        WHERE e.status = 'active'
          AND (e.created_by_user_id IS NULL OR e.created_by_user_id = %s)
        ORDER BY e.effect_id DESC
        """,
        (user_id, user_id),
    )
    rows = cur.fetchall()
    effects = [
        {
            "effect_id": r[0],
            "effect_name": r[1],
            "effect_path": r[2],
            "effect_type": r[3] or "both",
            "is_custom": r[4] is not None,
            "is_new": r[4] is None and not bool(r[5]),
            "pointer_alignment": read_pointer_alignment(r[6]) if r[3] == "pointer" else None,
        }
        for r in rows
    ]

    selected_trail_id = None
    selected_click_id = None
    trail_size = 24
    click_size = 26
    pointer_id, pointer_size, pointer_enabled = None, 26, True

    if user_id:
        cur.execute(
            """
            SELECT trail_effect_id, click_effect_id, trail_effect_size, click_effect_size,
                   pointer_effect_id, pointer_effect_size, pointer_effect_enabled
            FROM users
            WHERE user_id = %s
            """,
            (user_id,),
        )
        urow = cur.fetchone()
        if urow:
            selected_trail_id = urow[0]
            selected_click_id = urow[1]
            trail_size = urow[2] or 24
            click_size = urow[3] or 26
            pointer_id, pointer_size, pointer_enabled = urow[4:]

    for selected_id in (selected_trail_id, selected_click_id, pointer_id):
        if selected_id:
            cur.execute("INSERT IGNORE INTO cursor_effect_selections (user_id, effect_id) VALUES (%s, %s)", (user_id, selected_id))
    conn.commit()

    cur.close()
    conn.close()

    effect_map = {e["effect_id"]: e for e in effects}
    for selected_id in (selected_trail_id, selected_click_id, pointer_id):
        if selected_id in effect_map:
            effect_map[selected_id]["is_new"] = False
    trail_obj = effect_map.get(selected_trail_id)
    click_obj = effect_map.get(selected_click_id)
    if trail_obj:
        trail_obj = {**trail_obj, "size": trail_size}
    if click_obj:
        click_obj = {**click_obj, "size": click_size}

    return jsonify(
        {
            "effects": effects,
            "trail_effect_id": selected_trail_id,
            "click_effect_id": selected_click_id,
            "trail_effect_size": trail_size,
            "click_effect_size": click_size,
            "trail_effect": trail_obj,
            "click_effect": click_obj,
            "pointer_effect_id": pointer_id if pointer_id in effect_map else None,
            "pointer_effect_size": pointer_size,
            "pointer_effect_enabled": bool(pointer_enabled),
            "pointer_effect": effect_map.get(pointer_id),
        }
    ), 200


@cursor_bp.route("/api/cursor-effects/<int:effect_id>/select", methods=["POST"])
def mark_effect_selected(effect_id):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        if not user_id:
            return jsonify({"error": "User record not found."}), 404
        _ensure_seen_table(cur)
        cur.execute("""SELECT effect_id FROM cursor_effects WHERE effect_id = %s AND status = 'active'
                       AND (created_by_user_id IS NULL OR created_by_user_id = %s)""", (effect_id, user_id))
        if not cur.fetchone():
            return jsonify({"error": "Effect not found."}), 404
        cur.execute("INSERT IGNORE INTO cursor_effect_selections (user_id, effect_id) VALUES (%s, %s)", (user_id, effect_id))
        conn.commit()
        return jsonify({"message": "Selection recorded."})
    finally:
        cur.close()
        conn.close()


@cursor_bp.route("/api/cursor-effects/<int:effect_id>", methods=["DELETE"])
def delete_user_cursor_effect(effect_id):
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        user_id = resolve_user_id(cur)
        if not user_id:
            return jsonify({"error": "User record not found."}), 404
        cur.execute("UPDATE cursor_effects SET status = 'inactive' WHERE effect_id = %s AND created_by_user_id = %s AND status = 'active'", (effect_id, user_id))
        if cur.rowcount == 0:
            return jsonify({"error": "Effect not found."}), 404
        cur.execute("""UPDATE users SET trail_effect_id = CASE WHEN trail_effect_id = %s THEN NULL ELSE trail_effect_id END,
                       click_effect_id = CASE WHEN click_effect_id = %s THEN NULL ELSE click_effect_id END,
                       pointer_effect_id = CASE WHEN pointer_effect_id = %s THEN NULL ELSE pointer_effect_id END
                       WHERE user_id = %s""", (effect_id, effect_id, effect_id, user_id))
        conn.commit()
        return jsonify({"message": "Effect deleted."})
    except Exception:
        conn.rollback()
        current_app.logger.exception("Could not delete cursor effect")
        return jsonify({"error": "Could not delete the effect. Please try again."}), 500
    finally:
        cur.close()
        conn.close()


@cursor_bp.route("/api/cursor-effects/upload", methods=["POST"])
def upload_user_custom_sticker():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    file = request.files.get("sticker")
    if not file or not file.filename:
        return jsonify({"error": "Please select a background-removed PNG, WebP, or GIF file."}), 400

    filename = file.filename.strip()
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTS:
        return jsonify({"error": "Only PNG, WebP, or GIF stickers are supported."}), 400

    effect_name = (request.form.get("effect_name") or filename.rsplit(".", 1)[0]).strip()[:80] or "Custom Sticker"

    effect_type = request.form.get("effect_type", "both")
    if effect_type not in {"both", "pointer"}:
        return jsonify({"error": "Choose a particle sticker or cursor arrow."}), 400
    alignment = None
    if effect_type == "pointer" and "pointer_alignment" in request.form:
        alignment = read_pointer_alignment(request.form["pointer_alignment"])
        if alignment is None:
            return jsonify({"error": "Invalid cursor alignment. Adjust the click point and try again."}), 400

    conn = get_db_connection()
    cur = conn.cursor()
    user_id = resolve_user_id(cur)
    if not user_id:
        cur.close()
        conn.close()
        return jsonify({"error": "User record not found."}), 404

    secure_url = upload_to_cloudinary(
        file_source=file.stream,
        folder="cursor_effects",
        filename=filename,
        resource_type="image",
    )

    cur.execute(
        """
        INSERT INTO cursor_effects (effect_name, effect_path, effect_type, created_by_user_id, status, created_at,
                                    pointer_alignment)
        VALUES (%s, %s, %s, %s, 'active', %s, %s)
        """,
        (effect_name, secure_url, effect_type, user_id, datetime.now(timezone.utc),
         json.dumps(alignment) if alignment is not None else None),
    )
    conn.commit()
    new_id = cur.lastrowid
    cur.close()
    conn.close()

    return jsonify(
        {
            "effect": {
                "effect_id": new_id,
                "effect_name": effect_name,
                "effect_path": secure_url,
                "effect_type": effect_type,
                "is_custom": True,
                "pointer_alignment": alignment,
            }
        }
    ), 201


@cursor_bp.route("/api/user/cursor-effects", methods=["POST"])
def save_user_cursor_effects():
    if not session.get("user_email") and not session.get("user_id"):
        return jsonify({"error": "Authentication required."}), 401

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid cursor preferences."}), 400
    trail_id = data.get("trail_effect_id") or None
    click_id = data.get("click_effect_id") or None
    pointer_id = data.get("pointer_effect_id") or None
    update_pointer = "pointer_effect_id" in data
    pointer_enabled = data.get("pointer_effect_enabled", True)
    if not isinstance(pointer_enabled, bool) or any(
        value is not None and (type(value) is not int or value <= 0)
        for value in (trail_id, click_id, pointer_id)
    ):
        return jsonify({"error": "Invalid cursor preferences."}), 400
    try:
        trail_size = max(12, min(64, int(data.get("trail_effect_size") or 24)))
        click_size = max(14, min(72, int(data.get("click_effect_size") or 26)))
        pointer_size = max(16, min(56, int(data.get("pointer_effect_size") or 26)))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Invalid cursor size."}), 400

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            user_id = resolve_user_id(cur)
            if not user_id:
                return jsonify({"error": "User record not found."}), 404

            # Keep the validated effects locked until the user preferences are saved.
            selections = ((trail_id, "trail"), (click_id, "click"), (pointer_id, "pointer"))
            for effect_id, effect_type in sorted(selections, key=lambda selection: str(selection[0])):
                if effect_id:
                    cur.execute("""
                        SELECT effect_id FROM cursor_effects WHERE effect_id = %s AND status = 'active'
                          AND (created_by_user_id IS NULL OR created_by_user_id = %s)
                          AND (effect_type = %s OR (%s <> 'pointer' AND COALESCE(effect_type, 'both') = 'both'))
                        FOR UPDATE
                    """, (effect_id, user_id, effect_type, effect_type))
                    if not cur.fetchone():
                        return jsonify({"error": "A selected cursor effect is no longer available."}), 400

            cur.execute(
                """
                UPDATE users
                SET trail_effect_id = %s,
                    click_effect_id = %s,
                    trail_effect_size = %s,
                    click_effect_size = %s,
                    pointer_effect_id = IF(%s, %s, pointer_effect_id),
                    pointer_effect_size = IF(%s, %s, pointer_effect_size),
                    pointer_effect_enabled = IF(%s, %s, pointer_effect_enabled)
                WHERE user_id = %s
                """,
                (trail_id, click_id, trail_size, click_size,
                 update_pointer, pointer_id, update_pointer, pointer_size, update_pointer, pointer_enabled, user_id),
            )
            conn.commit()
    finally:
        conn.close()

    return jsonify(
        {
            "message": "Cursor effects saved.",
            "trail_effect_id": trail_id,
            "click_effect_id": click_id,
            "trail_effect_size": trail_size,
            "click_effect_size": click_size,
        }
    ), 200
