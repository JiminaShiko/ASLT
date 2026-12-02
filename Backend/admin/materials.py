"""Manage sign media and catalog records from the admin dashboard."""

import io
import re
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from mysql.connector import Error
from PIL import Image

from config import realtime
from config.cloudinary import delete_from_cloudinary, upload_to_cloudinary
from .user_management import _db, _paging, admin_required


admin_materials_bp = Blueprint("admin_materials", __name__, url_prefix="/api/admin/materials")
CATEGORIES = {"Alphabets": "asl", "Words": "wlasl", "Numbers": "numbers"}
CATEGORY_NAMES = {
    "asl": "Alphabets", "alphabet": "Alphabets", "alphabets": "Alphabets",
    "wlasl": "Words", "word": "Words", "words": "Words",
    "number": "Numbers", "numbers": "Numbers",
}
IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
VIDEO_EXTENSIONS = {".mp4", ".webm"}
MAX_FILE_BYTES = 25 * 1024 * 1024


@admin_materials_bp.errorhandler(Error)
def handle_database_error(error):
    if error.errno == 1062:
        return jsonify(detail="This sign key is already used in that category."), 409
    if error.errno == 1451:
        return jsonify(detail="This material is in use and cannot be deleted."), 409
    current_app.logger.error("Admin materials database error (%s)", error.errno)
    return jsonify(detail="The materials database could not complete the request."), 503


@admin_materials_bp.get("")
@admin_required
def list_materials():
    paging = _paging(default_size=8)
    if paging is None:
        return jsonify(detail="Choose a valid page and page size."), 422
    page, page_size = paging
    category = request.args.get("category", "")
    status = request.args.get("status", "")
    search = request.args.get("q", "").strip().lower()
    if (category and category not in CATEGORIES) or status not in {"", "draft", "published"}:
        return jsonify(detail="Choose a valid category and status."), 422

    filters = []
    params = []
    if category:
        aliases = category_aliases(category)
        placeholders = ", ".join(["%s"] * len(aliases))
        filters.append(f"LOWER(category) IN ({placeholders})")
        params.extend(aliases)
    if status:
        filters.append("status = %s")
        params.append(status)
    if search:
        filters.append(
            "LOCATE(%s, LOWER(CONCAT_WS(' ', sign_label, COALESCE(explanation, ''), item_key))) > 0"
        )
        params.append(search)
    where = " WHERE " + " AND ".join(filters) if filters else ""

    with _db() as (_connection, cursor):
        cursor.execute(
            "SELECT COUNT(*) AS total, COUNT(CASE WHEN status = 'published' THEN 1 END) AS published "
            f"FROM sign_materials{where}", tuple(params),
        )
        counts = cursor.fetchone()
        total = counts["total"]
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, total_pages)
        cursor.execute(
            "SELECT material_id, category, item_key, sign_label, image_path, explanation, "
            f"media_type, status, created_at FROM sign_materials{where} "
            "ORDER BY created_at DESC, material_id DESC LIMIT %s OFFSET %s",
            (*params, page_size, (page - 1) * page_size),
        )
        rows = cursor.fetchall()
    return jsonify(items=[{
        "id": row["material_id"],
        "category": CATEGORY_NAMES.get(row["category"].lower(), row["category"]),
        "item_key": row["item_key"],
        "title": row["sign_label"],
        "media_url": row["image_path"],
        "description": row["explanation"],
        "media_type": row["media_type"],
        "status": row["status"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
    } for row in rows], page=page, page_size=page_size, total=total, total_pages=total_pages,
        published=counts["published"])


def category_aliases(category):
    return tuple(alias for alias, name in CATEGORY_NAMES.items() if name == category)


def read_media(upload):
    extension = Path(upload.filename).suffix.lower()
    if extension not in IMAGE_FORMATS and extension not in VIDEO_EXTENSIONS:
        raise ValueError("Choose a JPG, PNG, WEBP, MP4 or WEBM file.")
    content = upload.stream.read(MAX_FILE_BYTES + 1)
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("Choose a non-empty file up to 25 MB.")
    if extension in IMAGE_FORMATS:
        try:
            with Image.open(io.BytesIO(content), formats=[IMAGE_FORMATS[extension]]) as image:
                image.verify()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError("The selected file is not a valid image.") from error
        return content, extension, "image"
    if extension == ".mp4":
        valid_video = len(content) > 12 and content[4:8] == b"ftyp"
    else:
        valid_video = content.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in content[:256]
    if not valid_video:
        raise ValueError("The selected file is not a valid video.")
    return content, extension, "video"


@admin_materials_bp.post("")
@admin_materials_bp.put("/<int:material_id>")
@admin_required
def save_material(material_id=None):
    title = request.form.get("title", "").strip()
    category_name = request.form.get("category", "")
    category = CATEGORIES.get(category_name)
    description = request.form.get("description", "").strip()
    status = request.form.get("status", "draft")
    item_key = request.form.get("item_key", "").strip()
    upload = request.files.get("media")
    if not title or len(title) > 100 or len(description) > 300:
        return jsonify(detail="Enter a title up to 100 characters and a description up to 300."), 422
    if not category or status not in {"draft", "published"}:
        return jsonify(detail="Choose a valid category and status."), 422
    if material_id is None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", item_key):
        return jsonify(detail="Enter a sign key using letters, numbers, hyphens or underscores."), 422
    if material_id is None and not upload:
        return jsonify(detail="Choose an image or video to upload."), 422

    aliases = category_aliases(category_name)
    placeholders = ", ".join(["%s"] * len(aliases))
    with _db() as (_connection, cursor):
        if material_id is not None:
            cursor.execute("SELECT category, item_key FROM sign_materials WHERE material_id = %s", (material_id,))
            current = cursor.fetchone()
            if current is None:
                return jsonify(detail="Material no longer exists."), 404
            item_key = current["item_key"]
            if CATEGORY_NAMES.get(current["category"].lower()) == category_name:
                category = current["category"]
        cursor.execute(
            f"SELECT material_id FROM sign_materials WHERE LOWER(category) IN ({placeholders}) "
            "AND item_key = %s AND material_id <> %s LIMIT 1",
            (*aliases, item_key, material_id or 0),
        )
        if cursor.fetchone():
            return jsonify(detail="This sign key is already used in that category."), 409

    if upload:
        try:
            content, extension, media_type = read_media(upload)
        except ValueError as error:
            return jsonify(detail=str(error)), 422
        try:
            media_url = upload_to_cloudinary(
                content, folder="sign_materials", filename=f"sign{extension}", resource_type=media_type,
            )
            if not media_url.startswith("https://") or len(media_url) > 500:
                raise ValueError("Invalid Cloudinary media URL")
        except Exception as error:
            current_app.logger.warning("Sign material upload failed (%s)", type(error).__name__)
            return jsonify(detail="The file could not be uploaded to Cloudinary. Try again."), 502

    with _db() as (connection, cursor):
        if material_id is None:
            cursor.execute(
                "INSERT INTO sign_materials "
                "(category, item_key, sign_label, explanation, status, image_path, media_type, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, UTC_TIMESTAMP())",
                (category, item_key, title, description, status, media_url, media_type),
            )
            connection.commit()
            new_id = cursor.lastrowid
            # After the commit, so a learner page that reloads on this event sees the row.
            realtime.publish_materials_changed({
                "action": "created", "id": new_id, "category": category,
                "item_key": item_key, "title": title, "status": status,
                "media_url": media_url, "media_type": media_type,
            })
            return jsonify(id=new_id, message="Material added."), 201

        cursor.execute(
            "SELECT image_path, media_type FROM sign_materials WHERE material_id = %s FOR UPDATE",
            (material_id,),
        )
        current = cursor.fetchone()
        if current is None:
            return jsonify(detail="Material no longer exists."), 404
        previous_url, previous_type = current["image_path"], current["media_type"]
        if upload:
            cursor.execute(
                "UPDATE sign_materials SET category = %s, sign_label = %s, explanation = %s, "
                "status = %s, image_path = %s, media_type = %s WHERE material_id = %s",
                (category, title, description, status, media_url, media_type, material_id),
            )
        else:
            media_url, media_type = previous_url, previous_type
            cursor.execute(
                "UPDATE sign_materials SET category = %s, sign_label = %s, explanation = %s, "
                "status = %s WHERE material_id = %s", (category, title, description, status, material_id),
            )
        connection.commit()

    # The new file is already stored and the row points at it, so the replaced
    # asset can go without leaving a broken link behind.
    if upload and previous_url and previous_url != media_url:
        delete_from_cloudinary(previous_url, previous_type)
    realtime.publish_materials_changed({
        "action": "updated", "id": material_id, "category": category,
        "item_key": item_key, "title": title, "status": status,
        "media_url": media_url, "media_type": media_type,
    })
    return jsonify(message="Material updated.")


@admin_materials_bp.delete("/<int:material_id>")
@admin_required
def delete_material(material_id):
    with _db() as (connection, cursor):
        cursor.execute(
            "SELECT category, item_key, sign_label, image_path, media_type, status "
            "FROM sign_materials WHERE material_id = %s FOR UPDATE",
            (material_id,),
        )
        removed = cursor.fetchone()
        if removed is None:
            return jsonify(detail="Material no longer exists."), 404
        cursor.execute("DELETE FROM sign_materials WHERE material_id = %s", (material_id,))
        connection.commit()

    # The row is gone, so its uploaded file would only take space from now on.
    delete_from_cloudinary(removed["image_path"], removed["media_type"])
    realtime.publish_materials_changed({
        "action": "deleted", "id": material_id, "category": removed["category"],
        "item_key": removed["item_key"], "title": removed["sign_label"],
        "status": removed["status"], "media_url": None,
        "media_type": removed["media_type"],
    })
    return jsonify(message="Material deleted.")
