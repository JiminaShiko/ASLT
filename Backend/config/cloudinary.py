import hashlib
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import json
import uuid
from pathlib import Path
from config.environment import load_environment

BASE_DIR = Path(__file__).resolve().parents[1]
load_environment()


def _get_cloudinary_config() -> tuple[str, str, str]:
    """CLOUDINARY_URL (cloudinary://key:secret@cloud) or individual CLOUDINARY_* vars."""
    cloudinary_url = os.getenv("CLOUDINARY_URL", "").strip()
    if cloudinary_url:
        parsed = urllib.parse.urlparse(cloudinary_url)
        cloud_name = parsed.hostname or ""
        api_key = urllib.parse.unquote(parsed.username or "")
        api_secret = urllib.parse.unquote(parsed.password or "")
        if cloud_name and api_key and api_secret:
            return cloud_name, api_key, api_secret

    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()

    if not cloud_name or not api_key or not api_secret:
        raise RuntimeError(
            "Cloudinary credentials are missing. Please set CLOUDINARY_URL in your .env or Render dashboard."
        )

    return cloud_name, api_key, api_secret


def upload_to_cloudinary(
    file_source,
    folder: str = "general",
    filename: str = "upload.png",
    resource_type: str = "auto",
    timeout: int = 30,
) -> str:
    """Upload a path, bytes, or stream to `signrest/<folder>`; returns the secure_url."""
    cloud_name, api_key, api_secret = _get_cloudinary_config()

    if isinstance(file_source, (str, Path)):
        path_obj = Path(file_source)
        if not path_obj.is_file():
            raise FileNotFoundError(f"File does not exist: {file_source}")
        file_bytes = path_obj.read_bytes()
        filename = path_obj.name
    elif isinstance(file_source, bytes):
        file_bytes = file_source
    elif hasattr(file_source, "read"):
        file_bytes = file_source.read()
    else:
        raise ValueError("Unsupported file_source passed to upload_to_cloudinary.")

    timestamp = str(int(time.time()))
    target_folder = f"signrest/{folder.strip('/')}"

    # Cloudinary requires SHA-1 over sorted params with the api_secret appended.
    params_to_sign = {
        "folder": target_folder,
        "timestamp": timestamp,
    }
    sign_string = "&".join(f"{k}={v}" for k, v in sorted(params_to_sign.items())) + api_secret
    signature = hashlib.sha1(sign_string.encode("utf-8")).hexdigest()

    boundary = f"----SignrestBoundary{uuid.uuid4().hex}"
    fields = {
        "api_key": api_key,
        "timestamp": timestamp,
        "folder": target_folder,
        "signature": signature,
    }

    body_parts: list[bytes] = []
    for key, val in fields.items():
        body_parts.append(f"--{boundary}\r\n".encode("utf-8"))
        body_parts.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        body_parts.append(f"{val}\r\n".encode("utf-8"))

    body_parts.append(f"--{boundary}\r\n".encode("utf-8"))
    body_parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8")
    )
    body_parts.append(b"Content-Type: application/octet-stream\r\n\r\n")
    body_parts.append(file_bytes)
    body_parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    payload = b"".join(body_parts)
    upload_url = f"https://api.cloudinary.com/v1_1/{cloud_name}/{resource_type}/upload"

    req = urllib.request.Request(
        upload_url,
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    # CDN edges occasionally present a bad certificate or drop the TLS
    # handshake; one quick retry rides that out without hiding real 4xx errors.
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError:
            raise
        except urllib.error.URLError:
            if attempt == 0:
                time.sleep(0.6)
                continue
            raise

    secure_url = result.get("secure_url")
    if not secure_url:
        raise RuntimeError(f"Cloudinary upload failed: {result}")

    return secure_url


def delete_from_cloudinary(url: str, resource_type: str = "image") -> bool:
    """Remove an asset this app uploaded, so a replaced file leaves no orphan.

    Only URLs on this account's Cloudinary cloud are touched, so a demo file path
    such as /text_to_sign_demo/alphabet/A.png is never deleted. Failure is reported
    as False: a leftover asset must not fail the catalogue write that already
    committed.
    """
    existing = (url or "").strip()
    if not existing:
        return False
    try:
        cloud_name, api_key, api_secret = _get_cloudinary_config()
    except RuntimeError:
        return False
    parsed = urllib.parse.urlparse(existing)
    if parsed.hostname != "res.cloudinary.com" or not parsed.path.startswith(f"/{cloud_name}/"):
        return False
    parts = [part for part in parsed.path.split("/") if part]
    try:
        # /<cloud>/<image|video>/upload/v1234/signrest/sign_materials/name.png
        upload_at = parts.index("upload")
    except ValueError:
        return False
    asset = parts[upload_at + 1:]
    if asset and asset[0].startswith("v") and asset[0][1:].isdigit():
        asset = asset[1:]
    public_id = "/".join(asset)
    if "." in public_id.rsplit("/", 1)[-1]:
        public_id = public_id.rsplit(".", 1)[0]
    if not public_id:
        return False

    timestamp = str(int(time.time()))
    signature = hashlib.sha1(
        f"public_id={public_id}&timestamp={timestamp}{api_secret}".encode("utf-8")
    ).hexdigest()
    body = urllib.parse.urlencode({
        "api_key": api_key,
        "timestamp": timestamp,
        "public_id": public_id,
        "signature": signature,
    }).encode("utf-8")
    resource = "video" if resource_type == "video" else "image"
    request = urllib.request.Request(
        f"https://api.cloudinary.com/v1_1/{cloud_name}/{resource}/destroy",
        data=body,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - an orphaned asset is not worth failing the request
        return False
    return result.get("result") == "ok"