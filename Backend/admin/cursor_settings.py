import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from flask import Blueprint, current_app, jsonify, redirect, request, send_from_directory
from mysql.connector import Error, errorcode
from werkzeug.utils import secure_filename

from admin.user_management import _db, _err, admin_required
from config import realtime
from config.cloudinary import upload_to_cloudinary
from cursor_effects_process import read_pointer_alignment


admin_cursor_settings_bp = Blueprint("admin_cursor_settings", __name__)

EFFECT_TYPES = {"trail", "click", "both", "pointer"}
EFFECT_EXTENSIONS = {".png", ".webp", ".gif"}
COVER_EXTENSIONS = {".mp4"}
EFFECT_LIMIT = 5 * 1024 * 1024
COVER_LIMIT = 25 * 1024 * 1024
COVER_FILENAME = "cover_video.mp4"
COVER_PATH = f"/assets/images/{COVER_FILENAME}"
COVER_DIRECTORY = Path(__file__).resolve().parents[2] / "Front-end" / "assets" / "images"
DEFAULT_COVER_PREVIEW = "/api/admin/profile-cover-video/default"


def ensure_profile_cover_schema():
    with _db() as (conn, cursor):
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS profile_cover_video (
                settings_id TINYINT UNSIGNED NOT NULL PRIMARY KEY,
                video_url VARCHAR(2048) NOT NULL,
                video_history JSON NULL
            )
        """)
        cursor.execute("SHOW COLUMNS FROM profile_cover_video LIKE 'video_history'")
        if not cursor.fetchone():
            try:
                cursor.execute("ALTER TABLE profile_cover_video ADD COLUMN video_history JSON NULL")
            except Error as error:
                if error.errno != errorcode.ER_DUP_FIELDNAME:
                    raise

        cursor.execute("""
            INSERT IGNORE INTO profile_cover_video (settings_id, video_url, video_history)
            VALUES (1, '', JSON_OBJECT())
        """)
        url, history = _read_cover_settings(cursor, lock=True)
        old_history = history.copy()
        cursor.execute("""
            SELECT TABLE_NAME FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'profile_cover_video_history'
        """)
        if cursor.fetchone():
            cursor.execute("SELECT video_id, video_url, file_name, uploaded_at FROM profile_cover_video_history")
            for video in cursor.fetchall():
                uploaded_at = video["uploaded_at"]
                history.setdefault(video["video_id"], _video_entry(
                    video["video_url"], video["file_name"],
                    uploaded_at.replace(tzinfo=timezone.utc).isoformat() if uploaded_at else None,
                ))
        if url:
            history.setdefault(_cover_id(url), _video_entry(url, "Previously published cover"))
        if history != old_history:
            _write_cover_settings(cursor, url, history)
        conn.commit()


def _media_file(field, extensions, size_limit):
    # Check the request before parsing multipart data and the exact size afterward.
    if request.content_length and request.content_length > size_limit + 64 * 1024:
        raise ValueError(f"Choose a file up to {size_limit // (1024 * 1024)} MB.")
    file = request.files.get(field)
    if not file or not file.filename:
        return None
    extension = Path(file.filename).suffix.lower()
    if extension not in extensions:
        formats = ", ".join(sorted(ext[1:].upper() for ext in extensions))
        raise ValueError(f"Choose a file in one of these formats: {formats}.")
    filename = secure_filename(file.filename)
    if Path(filename).suffix.lower() != extension:
        filename = f"upload{extension}"

    file.stream.seek(0, 2)
    size = file.stream.tell()
    file.stream.seek(0)
    header = file.stream.read(12)
    file.stream.seek(0)
    if size > size_limit:
        raise ValueError(f"Choose a file up to {size_limit // (1024 * 1024)} MB.")
    signatures = {
        ".png": header.startswith(b"\x89PNG\r\n\x1a\n"),
        ".gif": header.startswith((b"GIF87a", b"GIF89a")),
        ".webp": header.startswith(b"RIFF") and header[8:12] == b"WEBP",
        ".mp4": header[4:8] == b"ftyp",
    }
    if not signatures[extension]:
        raise ValueError("The file contents do not match the selected file format.")
    return file.stream, filename


def _clear_effect_selections(cursor, effect_id, keep_trail=False, keep_click=False, keep_pointer=False):
    # Preserve user sizing and any selection that still supports its slot.
    cursor.execute("""
        UPDATE users
        SET trail_effect_id = IF(%s AND trail_effect_id = %s, NULL, trail_effect_id),
            click_effect_id = IF(%s AND click_effect_id = %s, NULL, click_effect_id),
            pointer_effect_id = IF(%s AND pointer_effect_id = %s, NULL, pointer_effect_id)
        WHERE (%s AND trail_effect_id = %s) OR (%s AND click_effect_id = %s)
           OR (%s AND pointer_effect_id = %s)
    """, (not keep_trail, effect_id, not keep_click, effect_id, not keep_pointer, effect_id) * 2)


@admin_cursor_settings_bp.get("/api/admin/cursor-effects")
@admin_required
def list_effects():
    try:
        with _db() as (_, cursor):
            cursor.execute("""
                SELECT e.effect_id, e.effect_name, e.effect_path,
                       COALESCE(e.effect_type, 'both') AS effect_type,
                       COALESCE(e.status, 'inactive') AS status,
                       e.pointer_alignment, s.effect_id IS NOT NULL AS is_default
                FROM cursor_effects e
                LEFT JOIN cursor_default_settings s ON s.settings_id = 1 AND s.effect_id = e.effect_id
                WHERE e.created_by_user_id IS NULL
                  AND (e.status IS NULL OR e.status <> 'deleted')
                ORDER BY e.effect_id DESC
            """)
            items = cursor.fetchall()
            for item in items:
                item["pointer_alignment"] = read_pointer_alignment(item["pointer_alignment"])
            return jsonify({"items": items})
    except Exception:
        current_app.logger.exception("Could not load the cursor effect catalog")
        return _err("Could not load cursor effects.", 500)


@admin_cursor_settings_bp.put("/api/admin/cursor-effects/<int:effect_id>/default")
@admin_required
def set_default_effect(effect_id):
    try:
        with _db() as (conn, cursor):
            cursor.execute("""
                SELECT status FROM cursor_effects
                WHERE effect_id = %s AND created_by_user_id IS NULL
                FOR UPDATE
            """, (effect_id,))
            effect = cursor.fetchone()
            if not effect or effect["status"] == "deleted":
                return _err("Cursor effect not found.", 404)
            if effect["status"] != "active":
                return _err("Activate this effect before setting it as the default.", 409)
            cursor.execute("""
                INSERT INTO cursor_default_settings (settings_id, effect_id) VALUES (1, %s)
                ON DUPLICATE KEY UPDATE effect_id = %s
            """, (effect_id, effect_id))
            conn.commit()
        return jsonify({"effect_id": effect_id})
    except Exception:
        current_app.logger.exception("Could not set the default cursor effect")
        return _err("Could not set the default cursor effect.", 500)


@admin_cursor_settings_bp.post("/api/admin/cursor-effects")
@admin_cursor_settings_bp.patch("/api/admin/cursor-effects/<int:effect_id>")
@admin_required
def save_effect(effect_id=None):
    try:
        asset = _media_file("sticker", EFFECT_EXTENSIONS, EFFECT_LIMIT)
    except ValueError as error:
        return _err(str(error), 400)

    name = request.form.get("effect_name", "").strip()
    effect_type = request.form.get("effect_type")
    if not 1 <= len(name) <= 100:
        return _err("Enter an effect name between 1 and 100 characters.", 400)
    if effect_type not in EFFECT_TYPES:
        return _err("Choose Trail, Click burst, Both, or Cursor arrow.", 400)
    if effect_id is None and asset is None:
        return _err("Choose a sticker image.", 400)

    alignment = None
    if effect_type == "pointer" and "pointer_alignment" in request.form:
        alignment = read_pointer_alignment(request.form["pointer_alignment"])
        if alignment is None:
            return _err("Cursor alignment is invalid.", 400)

    try:
        with _db() as (conn, cursor):
            if effect_id is not None:
                cursor.execute("""
                    SELECT effect_type, status, pointer_alignment FROM cursor_effects
                    WHERE effect_id = %s AND created_by_user_id IS NULL
                      AND (status IS NULL OR status <> 'deleted')
                    FOR UPDATE
                """, (effect_id,))
                existing = cursor.fetchone()
                if existing is None:
                    return _err("Cursor effect not found.", 404)

            if effect_type == "pointer" and effect_id is not None and asset is None and alignment is None:
                alignment = read_pointer_alignment(existing["pointer_alignment"])
            alignment_json = json.dumps(alignment) if alignment is not None else None
            path = upload_to_cloudinary(asset[0], "cursor_effects", asset[1], "image") if asset else None
            if effect_id is None:
                cursor.execute("""
                    INSERT INTO cursor_effects (effect_name, effect_path, effect_type, pointer_alignment,
                                                created_by_user_id, status, created_at)
                    VALUES (%s, %s, %s, %s, NULL, 'active', UTC_TIMESTAMP())
                """, (name, path, effect_type, alignment_json))
                effect_id = cursor.lastrowid
                response_status = 201
            else:
                cursor.execute("""
                    UPDATE cursor_effects
                    SET effect_name = %s, effect_type = %s, effect_path = COALESCE(%s, effect_path),
                        pointer_alignment = %s
                    WHERE effect_id = %s AND created_by_user_id IS NULL
                """, (name, effect_type, path, alignment_json, effect_id))
                if effect_type != (existing["effect_type"] or "both"):
                    _clear_effect_selections(cursor, effect_id, effect_type in {"trail", "both"},
                                             effect_type in {"click", "both"}, effect_type == "pointer")
                response_status = 200
            conn.commit()
        realtime.publish_cursor_changed("created" if response_status == 201 else "updated",
                                        effect_id=effect_id, effect_type=effect_type)
        return jsonify({"effect_id": effect_id}), response_status
    except Exception:
        current_app.logger.exception("Could not save the cursor effect")
        return _err("Could not save the cursor effect. Please try again.", 500)


@admin_cursor_settings_bp.post("/api/admin/cursor-effects/<int:effect_id>/inactivate", defaults={"status": "inactive"})
@admin_cursor_settings_bp.post("/api/admin/cursor-effects/<int:effect_id>/activate", defaults={"status": "active"})
@admin_required
def set_effect_status(effect_id, status):
    action = "activate" if status == "active" else "inactivate"
    try:
        with _db() as (conn, cursor):
            cursor.execute("""
                SELECT status FROM cursor_effects
                WHERE effect_id = %s AND created_by_user_id IS NULL
                FOR UPDATE
            """, (effect_id,))
            effect = cursor.fetchone()
            if effect is None or effect["status"] not in (None, "active", "inactive"):
                return _err("Cursor effect not found.", 404)
            if effect["status"] != status:
                cursor.execute("""
                    UPDATE cursor_effects SET status = %s
                    WHERE effect_id = %s AND created_by_user_id IS NULL
                """, (status, effect_id))
            if status == "inactive":
                cursor.execute("DELETE FROM cursor_default_settings WHERE settings_id = 1 AND effect_id = %s", (effect_id,))
                _clear_effect_selections(cursor, effect_id)
            conn.commit()
        realtime.publish_cursor_changed("activated" if status == "active" else "inactivated",
                                        effect_id=effect_id)
        return jsonify({"effect_id": effect_id, "status": status})
    except Exception:
        current_app.logger.exception("Could not %s the cursor effect", action)
        return _err(f"Could not {action} the cursor effect. Please try again.", 500)


@admin_cursor_settings_bp.delete("/api/admin/cursor-effects/<int:effect_id>")
@admin_required
def delete_effect(effect_id):
    try:
        with _db() as (conn, cursor):
            cursor.execute("""
                SELECT status FROM cursor_effects
                WHERE effect_id = %s AND created_by_user_id IS NULL
                FOR UPDATE
            """, (effect_id,))
            effect = cursor.fetchone()
            if effect is None:
                return _err("Cursor effect not found.", 404)
            if effect["status"] != "deleted":
                cursor.execute("""
                    UPDATE cursor_effects SET status = 'deleted'
                    WHERE effect_id = %s AND created_by_user_id IS NULL
                """, (effect_id,))
                cursor.execute("DELETE FROM cursor_default_settings WHERE settings_id = 1 AND effect_id = %s", (effect_id,))
                _clear_effect_selections(cursor, effect_id)
            conn.commit()
        realtime.publish_cursor_changed("deleted", effect_id=effect_id)
        return jsonify({"effect_id": effect_id, "message": "Effect deleted."})
    except Exception:
        current_app.logger.exception("Could not delete the cursor effect")
        return _err("Could not delete the cursor effect. Please try again.", 500)


def _read_cover_url(cursor):
    cursor.execute("SELECT video_url FROM profile_cover_video WHERE settings_id = 1")
    row = cursor.fetchone()
    return row["video_url"] if row else None


def _read_cover_settings(cursor, lock=False):
    query = "SELECT video_url, video_history FROM profile_cover_video WHERE settings_id = 1"
    cursor.execute(query + (" FOR UPDATE" if lock else ""))
    row = cursor.fetchone()
    if row is None:
        return "", {}
    return row["video_url"], json.loads(row["video_history"] or "{}")


def _write_cover_settings(cursor, url, history):
    cursor.execute("""
        UPDATE profile_cover_video
        SET video_url = %s, video_history = %s
        WHERE settings_id = 1
    """, (url, json.dumps(history)))


def _cover_id(url):
    return sha256(url.encode("utf-8")).hexdigest()


def _video_entry(url, name, uploaded_at=None):
    return {"url": url, "name": name, "uploaded_at": uploaded_at}


def _cover_response(url):
    return {"url": url or COVER_PATH, "is_custom": bool(url)}


def _cover_history(videos, current_url):
    history = [{"id": video_id, **video} for video_id, video in videos.items()
               if video["url"] != current_url]
    history.sort(key=lambda video: video["uploaded_at"] or "", reverse=True)
    if current_url:
        history.append({
            "id": "default",
            "url": DEFAULT_COVER_PREVIEW,
            "name": "Default cover video",
            "uploaded_at": None,
        })
    return history


def _get_cover_url():
    with _db() as (_, cursor):
        return _read_cover_url(cursor)


@admin_cursor_settings_bp.get("/api/admin/profile-cover-video")
@admin_required
def get_cover_video():
    try:
        with _db() as (_, cursor):
            url, history = _read_cover_settings(cursor)
            return jsonify({**_cover_response(url), "history": _cover_history(history, url)})
    except Exception:
        current_app.logger.exception("Could not load the profile cover video setting")
        return _err("Could not load the profile cover video.", 500)


@admin_cursor_settings_bp.put("/api/admin/profile-cover-video")
@admin_required
def save_cover_video():
    try:
        asset = _media_file("video", COVER_EXTENSIONS, COVER_LIMIT)
    except ValueError as error:
        return _err(str(error), 400)
    if asset is None:
        return _err("Choose an MP4 cover video.", 400)

    try:
        file_name = (request.files["video"].filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
        url = upload_to_cloudinary(
            asset[0], "profile_cover_video", asset[1], "video", timeout=120,
        )
        with _db() as (conn, cursor):
            _, history = _read_cover_settings(cursor, lock=True)
            history.setdefault(_cover_id(url), _video_entry(
                url, file_name[:255], datetime.now(timezone.utc).isoformat(),
            ))
            _write_cover_settings(cursor, url, history)
            conn.commit()
        return jsonify(_cover_response(url))
    except Exception:
        current_app.logger.exception("Could not save the profile cover video")
        return _err("Could not save the cover video. Please try again.", 500)


@admin_cursor_settings_bp.post("/api/admin/profile-cover-video/history/<video_id>/publish")
@admin_required
def publish_saved_cover(video_id):
    try:
        with _db() as (conn, cursor):
            _, history = _read_cover_settings(cursor, lock=True)
            url = ""
            if video_id != "default":
                video = history.get(video_id)
                if video is None:
                    return _err("Saved cover video not found.", 404)
                url = video["url"]
            cursor.execute("UPDATE profile_cover_video SET video_url = %s WHERE settings_id = 1", (url,))
            conn.commit()
        return jsonify(_cover_response(url))
    except Exception:
        current_app.logger.exception("Could not publish the saved cover video")
        return _err("Could not publish the saved cover video. Please try again.", 500)


@admin_cursor_settings_bp.get(DEFAULT_COVER_PREVIEW)
@admin_required
def preview_default_cover():
    return send_from_directory(COVER_DIRECTORY, COVER_FILENAME)


@admin_cursor_settings_bp.get(COVER_PATH)
def serve_profile_cover_video():
    # The existing profile already requests this asset URL.
    try:
        url = _get_cover_url()
        if url:
            response = redirect(url)
            response.cache_control.no_store = True
            return response
    except Exception:
        current_app.logger.exception("Could not resolve the profile cover video")
    if (COVER_DIRECTORY / COVER_FILENAME).is_file():
        return send_from_directory(COVER_DIRECTORY, COVER_FILENAME)
    return jsonify({"error": "No profile cover video is available."}), 404
