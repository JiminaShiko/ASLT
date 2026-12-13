import json
import math
import re
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from urllib.error import HTTPError
from urllib.parse import unquote

from flask import Blueprint, current_app, jsonify, request, session
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

from admin.user_management import _db, _err, admin_required
from config.cloudinary import upload_to_cloudinary
from cursor_effects_process import read_element_transform

profile_borders_bp = Blueprint("profile_borders", __name__)
_ASSET_URL = re.compile(
    r"https://res\.cloudinary\.com/[\w-]+/image/upload/(?:v\d+/)?"
    r"signrest/(?:profile-borders|profile-border-previews)/[\w./%-]+\.(?:png|jpe?g|webp|gif)"
)
_UPLOAD_LIMIT = 25 * 1024 * 1024
_IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".gif": "GIF"}


def ensure_profile_border_schema():
    with _db() as (conn, cursor):
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS profile_border_effects (
                effect_id INT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                preview_url VARCHAR(2048) NOT NULL,
                stickers JSON NOT NULL
            ) ENGINE=InnoDB
        """)
        cursor.execute("SELECT GET_LOCK(CONCAT(LEFT(DATABASE(), 32), ':profile_borders'), 30) AS acquired")
        if cursor.fetchone()["acquired"] != 1:
            raise RuntimeError("Could not lock the profile border schema.")
        try:
            cursor.execute("SHOW COLUMNS FROM users WHERE Field = 'profile_border_effect_id'")
            if not cursor.fetchone():
                cursor.execute("ALTER TABLE users ADD COLUMN profile_border_effect_id INT UNSIGNED NULL")

            cursor.execute("""
                SELECT 1 FROM information_schema.REFERENTIAL_CONSTRAINTS
                WHERE CONSTRAINT_SCHEMA = DATABASE() AND TABLE_NAME = 'users'
                  AND CONSTRAINT_NAME = 'fk_users_profile_border_effect'
            """)
            if not cursor.fetchone():
                cursor.execute("""
                    SELECT 1 FROM information_schema.TABLES
                    WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'user_profile_borders'
                """)
                if cursor.fetchone():
                    cursor.execute("""
                        UPDATE users AS u
                        JOIN user_profile_borders AS legacy ON legacy.user_id = u.user_id
                        JOIN profile_border_effects AS effect ON effect.effect_id = legacy.effect_id
                        SET u.profile_border_effect_id = effect.effect_id
                        WHERE u.profile_border_effect_id IS NULL
                    """)
                # Adding the foreign key also marks the legacy backfill complete.
                cursor.execute("""
                    ALTER TABLE users ADD CONSTRAINT fk_users_profile_border_effect
                    FOREIGN KEY (profile_border_effect_id)
                    REFERENCES profile_border_effects(effect_id) ON DELETE SET NULL
                """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS profile_border_stickers (
                    asset_key BINARY(32) NOT NULL PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    image_url VARCHAR(2048) NOT NULL,
                    added_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB
            """)
            cursor.execute("SELECT stickers FROM profile_border_effects")
            assets = {}
            for row in cursor.fetchall():
                placements = row["stickers"]
                if isinstance(placements, (str, bytes)):
                    placements = json.loads(placements)
                for placement in placements:
                    url = placement["url"]
                    assets[url] = unquote(PurePosixPath(url).stem)[:100]
            if assets:
                cursor.executemany(
                    """INSERT IGNORE INTO profile_border_stickers (asset_key, name, image_url)
                       VALUES (%s, %s, %s)""",
                    [(sha256(url.encode()).digest(), name, url) for url, name in assets.items()],
                )
            conn.commit()
        finally:
            cursor.execute("SELECT RELEASE_LOCK(CONCAT(LEFT(DATABASE(), 32), ':profile_borders'))")
            cursor.fetchone()


def _asset(value):
    if not isinstance(value, str) or len(value) > 2048 or not _ASSET_URL.fullmatch(value):
        raise ValueError("Upload each border image before saving.")
    return value


def _number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError("A sticker position or size is out of range.")
    return value


def _effect(payload):
    name = payload.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
        raise ValueError("Enter a name up to 100 characters.")
    stickers = payload.get("stickers")
    if not isinstance(stickers, list) or not 1 <= len(stickers) <= 16:
        raise ValueError("Add between 1 and 16 stickers.")
    normalized = []
    for sticker in stickers:
        if not isinstance(sticker, dict):
            raise ValueError("Invalid sticker.")
        transform = read_element_transform(sticker)
        if transform is None:
            raise ValueError("Invalid sticker flip or rotation.")
        normalized.append({
            **transform,
            "url": _asset(sticker.get("url")),
            "x": _number(sticker.get("x"), 0, 100),
            "y": _number(sticker.get("y"), 0, 100),
            "size": _number(sticker.get("size"), 8, 42),
        })
    return name.strip(), _asset(payload.get("preview_url")), json.dumps(normalized)


def _catalog(cursor):
    cursor.execute("SELECT effect_id, name, preview_url, stickers FROM profile_border_effects ORDER BY effect_id DESC")
    rows = cursor.fetchall()
    for row in rows:
        if isinstance(row["stickers"], (str, bytes)):
            row["stickers"] = json.loads(row["stickers"])
    return rows


@profile_borders_bp.get("/api/admin/profile-borders")
@admin_required
def admin_catalog():
    with _db() as (_, cursor):
        return jsonify(items=_catalog(cursor))


def _border_image():
    if request.content_length and request.content_length > _UPLOAD_LIMIT + 64 * 1024:
        raise ValueError("Choose an image up to 25 MB.")
    file = request.files.get("image")
    if not file or not file.filename:
        raise ValueError("Choose an image.")
    extension = PurePosixPath(file.filename.lower()).suffix
    if extension not in _IMAGE_FORMATS:
        raise ValueError("Choose a PNG, JPG, WebP, or GIF image.")
    content = file.stream.read(_UPLOAD_LIMIT + 1)
    if len(content) > _UPLOAD_LIMIT:
        raise ValueError("Choose an image up to 25 MB.")
    stem = secure_filename(PurePosixPath(file.filename).stem) or "image"
    filename = f"{stem}{extension}"
    try:
        with Image.open(BytesIO(content), formats=[_IMAGE_FORMATS[extension]]) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Choose an image smaller than 40 megapixels.")
            if getattr(image, "is_animated", False):
                image.verify()
                return content, filename
            frame = ImageOps.exif_transpose(image).convert("RGBA")
            frame.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            optimized = BytesIO()
            frame.save(optimized, "WEBP", quality=92)
            return optimized.getvalue(), f"{stem}.webp"
    except Image.DecompressionBombError as error:
        raise ValueError("Choose an image smaller than 40 megapixels.") from error
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The image could not be read. Check that the file matches its extension.") from error


def _upload_border_image(folder):
    content, filename = _border_image()
    return upload_to_cloudinary(content, folder=folder, filename=filename, resource_type="image"), filename


@profile_borders_bp.get("/api/admin/profile-borders/stickers")
@admin_required
def sticker_library():
    with _db() as (_, cursor):
        cursor.execute("""
            SELECT name, image_url AS url FROM profile_border_stickers
            ORDER BY added_at DESC, name, asset_key
        """)
        return jsonify(items=cursor.fetchall())


@profile_borders_bp.post("/api/admin/profile-borders/stickers")
@profile_borders_bp.post("/api/admin/profile-borders/assets")
@admin_required
def upload_asset():
    is_sticker = request.path.endswith("/stickers")
    try:
        url, filename = _upload_border_image("profile-borders" if is_sticker else "profile-border-previews")
    except ValueError as error:
        return _err(str(error), 400)
    except HTTPError as error:
        current_app.logger.warning("Profile border storage rejected the upload: %s", error.code)
        if error.code == 413:
            return _err("Image storage rejected this file because it is too large. Try a smaller image.", 413)
        return _err("Image storage rejected the upload.", 502)
    except (OSError, RuntimeError):
        current_app.logger.exception("Profile border upload failed")
        return _err("Could not upload the image to storage. Please try again.", 503)

    if not is_sticker:
        return jsonify(url=url), 201
    name = PurePosixPath(filename).stem[:100]
    with _db() as (conn, cursor):
        cursor.execute("""
            INSERT IGNORE INTO profile_border_stickers (asset_key, name, image_url)
            VALUES (%s, %s, %s)
        """, (sha256(url.encode()).digest(), name, url))
        conn.commit()
    return jsonify(url=url, name=name), 201


@profile_borders_bp.post("/api/admin/profile-borders")
@profile_borders_bp.put("/api/admin/profile-borders/<int:effect_id>")
@admin_required
def save_effect(effect_id=None):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _err("Invalid border details.", 400)
    try:
        values = _effect(payload)
    except ValueError as error:
        return _err(str(error), 400)
    with _db() as (conn, cursor):
        if effect_id is None:
            cursor.execute("INSERT INTO profile_border_effects (name, preview_url, stickers) VALUES (%s, %s, %s)", values)
            effect_id = cursor.lastrowid
        else:
            cursor.execute("SELECT effect_id FROM profile_border_effects WHERE effect_id = %s FOR UPDATE", (effect_id,))
            if not cursor.fetchone():
                return _err("Border not found.", 404)
            cursor.execute("""
                UPDATE profile_border_effects SET name = %s, preview_url = %s, stickers = %s WHERE effect_id = %s
            """, (*values, effect_id))
        conn.commit()
    return jsonify(effect_id=effect_id)


@profile_borders_bp.get("/api/profile/borders")
def user_catalog():
    user_id = session.get("user_id")
    if not user_id:
        return _err("Not authenticated.", 401)
    with _db() as (_, cursor):
        cursor.execute("SELECT profile_border_effect_id FROM users WHERE user_id = %s", (user_id,))
        selection = cursor.fetchone()
        return jsonify(items=_catalog(cursor), selected_id=selection["profile_border_effect_id"] if selection else None)


@profile_borders_bp.put("/api/profile/borders/selection")
def choose_border():
    user_id = session.get("user_id")
    if not user_id:
        return _err("Not authenticated.", 401)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "effect_id" not in payload:
        return _err("Choose a profile border.", 400)
    effect_id = payload["effect_id"]
    if effect_id is not None and (type(effect_id) is not int or not 1 <= effect_id <= 4294967295):
        return _err("Invalid profile border.", 400)
    with _db() as (conn, cursor):
        if effect_id is not None:
            cursor.execute("SELECT effect_id FROM profile_border_effects WHERE effect_id = %s FOR UPDATE", (effect_id,))
            if not cursor.fetchone():
                return _err("That border is no longer available.", 404)
        cursor.execute(
            "UPDATE users SET profile_border_effect_id = %s WHERE user_id = %s", (effect_id, user_id)
        )
        conn.commit()
    return jsonify(selected_id=effect_id)
