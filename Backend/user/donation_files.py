"""Private payment evidence and printable donation vouchers."""
import io
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import cloudinary.uploader
import cloudinary.utils
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.colors import Color
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from werkzeug.exceptions import BadRequest, ServiceUnavailable

from config.cloudinary import _get_cloudinary_config

VOUCHER_IMAGES = Path(__file__).resolve().parents[2] / "Front-end" / "assets" / "images"
VOUCHER_BACKGROUND = VOUCHER_IMAGES / "voucher_8.jpg"
VOUCHER_LOGO = VOUCHER_IMAGES / "signrest-favicon.png"
VOUCHER_PAGE = (480, 852)
VOUCHER_INK = Color(.20, .28, .22)
VOUCHER_MUTED = Color(.38, .37, .33)
VOUCHER_GOLD = Color(.66, .52, .28)
VOUCHER_LEAF = Color(.40, .47, .36)
VOUCHER_DEFAULT_MESSAGE = "Thank you for supporting Signrest."
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December")


def cloud_options():
    cloud, key, secret = _get_cloudinary_config()
    return dict(cloud_name=cloud, api_key=key, api_secret=secret,
                resource_type="raw", type="authenticated", secure=True)


def read_proof(file, allow_pdf):
    data = file.read(8 * 1024 * 1024 + 1)
    if not data or len(data) > 8 * 1024 * 1024:
        raise BadRequest("Each attachment must be between 1 byte and 8 MB.")
    try:
        if allow_pdf and data.startswith(b"%PDF-"):
            pdf = PdfReader(io.BytesIO(data))
            if pdf.is_encrypted or not len(pdf.pages):
                raise ValueError()
            extension = "pdf"
        else:
            with Image.open(io.BytesIO(data)) as image:
                extension = {"JPEG": "jpg", "PNG": "png"}.get(image.format or "")
                if extension is None:
                    raise ValueError()
                image.verify()
    except Exception as error:
        formats = "JPG, PNG or an unlocked PDF" if allow_pdf else "JPG or PNG"
        raise BadRequest(f"Choose a valid {formats} file.") from error
    return data, extension


def store_proof(proof):
    data, extension = proof
    key = f"signrest/donation-proofs/{uuid4().hex}.{extension}"
    try:
        cloudinary.uploader.upload(data, public_id=key, overwrite=False, **cloud_options())
    except Exception as error:
        raise ServiceUnavailable("Proof storage is unavailable. Please try again.") from error
    return key


def discard_proof(key):
    cloudinary.uploader.destroy(key, **cloud_options())


def proof_download(key, *, attachment=True):
    return cloudinary.utils.private_download_url(
        key, None, attachment=attachment, expires_at=int(time.time()) + 90, **cloud_options()
    )


def _field(row, name, default=None):
    try:
        return row[name] if row[name] is not None else default
    except (KeyError, IndexError, TypeError):
        return default


def _text(value):
    return " ".join(str(value or "").split())


def _donor(row):
    return (_text(_field(row, "username")) or _text(_field(row, "email")).partition("@")[0]
            or "Signrest supporter")


def _money(row):
    currency = _text(_field(row, "currency")) or "MMK"
    try:
        value = Decimal(str(row["amount"]))
    except Exception:  # noqa: BLE001 - a malformed amount should not break the download
        return f"{_text(_field(row, 'amount'))} {currency}"
    # Card donations carry cents; whole MMK amounts keep their clean form.
    return f"{value:,.2f} {currency}" if value != value.to_integral_value() else f"{value:,.0f} {currency}"


def _method(row):
    provider = _text(_field(row, "mm_provider"))
    method = _text(_field(row, "payment_method"))
    if provider:
        return f"MM QR Pay ({provider})" if method in ("", "mm_qr") else provider
    return {"mm_qr": "MM QR Pay"}.get(method, method.replace("_", " ").title() or "MM QR Pay")


def _voucher_date(row):
    value = _field(row, "confirmed_at") or _field(row, "created_at")
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "").strip())
    except (TypeError, ValueError):
        return _text(value)[:10]
    return f"{MONTH_NAMES[moment.month - 1]} {moment.day}, {moment.year}"


def money_label(value, currency):
    """One amount with its currency, the same way the voucher prints it."""
    currency = " ".join(str(currency or "MMK").split()).upper() or "MMK"
    try:
        number = Decimal(str(value))
    except (TypeError, ValueError, ArithmeticError):
        number = Decimal("0")
    if currency == "USD" or number != number.to_integral_value():
        return f"{number:,.2f} {currency}"
    return f"{number:,.0f} {currency}"


def totals_label(totals):
    """Mixed-currency totals are listed side by side, never silently added."""
    labels = [money_label(item["amount"], item["currency"]) for item in totals or ()]
    return " + ".join(labels) or money_label(0, "MMK")


def _date_text(value):
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "").strip())
    except (TypeError, ValueError):
        return _text(value)[:10]
    return f"{MONTH_NAMES[moment.month - 1]} {moment.day}, {moment.year}"


def _wrap(text, font, size, width):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if not line or stringWidth(candidate, font, size) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines[:3]


def voucher_pdf(row):
    """A printable voucher laid over the Signrest watercolour paper background."""
    width, height = VOUCHER_PAGE
    buffer = io.BytesIO()
    pdf = Canvas(buffer, pagesize=VOUCHER_PAGE)
    pdf.setTitle("Signrest donation voucher")
    pdf.setAuthor("Signrest")
    pdf.setSubject("Donation voucher")
    if VOUCHER_BACKGROUND.is_file():
        pdf.drawImage(ImageReader(str(VOUCHER_BACKGROUND)), 0, 0, width=width, height=height,
                      preserveAspectRatio=False, mask="auto")
    else:
        pdf.setFillColor(Color(.97, .96, .94))
        pdf.rect(0, 0, width, height, fill=1, stroke=0)

    def centred(text, y, font, size, color, spacing: float = 0):
        pdf.setFillColor(color)
        run = stringWidth(text, font, size) + spacing * max(len(text) - 1, 0)
        line = pdf.beginText()
        line.setFont(font, size)
        line.setCharSpace(spacing)
        line.setTextOrigin((width - run) / 2, y)
        line.textOut(text)
        pdf.drawText(line)

    # Content block sits on the vertical centre of the page, like the reference.
    top = height - 186

    if VOUCHER_LOGO.is_file():
        logo_width = 52
        logo_height = logo_width * 222 / 256
        pdf.drawImage(ImageReader(str(VOUCHER_LOGO)), (width - logo_width) / 2,
                      top - logo_height / 2, width=logo_width, height=logo_height,
                      preserveAspectRatio=True, mask="auto")
    else:
        pdf.saveState()
        pdf.translate(width / 2, top)
        leaf = pdf.beginPath()
        leaf.moveTo(0, -13)
        leaf.curveTo(9, -9, 12, 8, 0, 16)
        leaf.curveTo(-12, 8, -9, -9, 0, -13)
        pdf.setFillColor(VOUCHER_LEAF)
        pdf.drawPath(leaf, fill=1, stroke=0)
        pdf.restoreState()

    centred("SIGNREST", top - 40, "Times-Roman", 12, VOUCHER_INK, 3.6)
    centred("DONATION", top - 98, "Times-Roman", 30, VOUCHER_INK, 5)
    centred("VOUCHER", top - 140, "Times-Roman", 30, VOUCHER_INK, 5)
    centred("PRESENTED TO", top - 178, "Times-Roman", 8.5, VOUCHER_MUTED, 2)

    name = _donor(row)[:60]
    size = 26
    while size > 12 and stringWidth(name, "Times-Italic", size) > width - 110:
        size -= 1
    centred(name, top - 232, "Times-Italic", size, VOUCHER_INK)

    message = _text(_field(row, "message")) or VOUCHER_DEFAULT_MESSAGE
    for index, line in enumerate(_wrap(message, "Times-Roman", 11, width - 110)):
        centred(line, top - 288 - index * 16, "Times-Roman", 11, VOUCHER_INK)

    centred(_money(row), top - 404, "Times-Roman", 22, VOUCHER_GOLD, 1)
    centred(_method(row), top - 455, "Times-Roman", 12, VOUCHER_INK)
    centred(_voucher_date(row), top - 513, "Times-Roman", 11.5, VOUCHER_INK)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def certificate_pdf(donor, tree):
    """The certificate for one completed tree: ten confirmed donations.

    Unlike the old per-donation voucher, this states the total the donor gave
    across the ten donations that grew the tree.
    """
    width, height = VOUCHER_PAGE
    buffer = io.BytesIO()
    pdf = Canvas(buffer, pagesize=VOUCHER_PAGE)
    pdf.setTitle("Signrest tree certificate")
    pdf.setAuthor("Signrest")
    pdf.setSubject("Tree certificate")
    if VOUCHER_BACKGROUND.is_file():
        pdf.drawImage(ImageReader(str(VOUCHER_BACKGROUND)), 0, 0, width=width, height=height,
                      preserveAspectRatio=False, mask="auto")
    else:
        pdf.setFillColor(Color(.97, .96, .94))
        pdf.rect(0, 0, width, height, fill=1, stroke=0)

    def centred(text, y, font, size, color, spacing: float = 0):
        pdf.setFillColor(color)
        run = stringWidth(text, font, size) + spacing * max(len(text) - 1, 0)
        line = pdf.beginText()
        line.setFont(font, size)
        line.setCharSpace(spacing)
        line.setTextOrigin((width - run) / 2, y)
        line.textOut(text)
        pdf.drawText(line)

    top = height - 186

    if VOUCHER_LOGO.is_file():
        logo_width = 52
        logo_height = logo_width * 222 / 256
        pdf.drawImage(ImageReader(str(VOUCHER_LOGO)), (width - logo_width) / 2,
                      top - logo_height / 2, width=logo_width, height=logo_height,
                      preserveAspectRatio=True, mask="auto")
    else:
        pdf.saveState()
        pdf.translate(width / 2, top)
        leaf = pdf.beginPath()
        leaf.moveTo(0, -13)
        leaf.curveTo(9, -9, 12, 8, 0, 16)
        leaf.curveTo(-12, 8, -9, -9, 0, -13)
        pdf.setFillColor(VOUCHER_LEAF)
        pdf.drawPath(leaf, fill=1, stroke=0)
        pdf.restoreState()

    centred("SIGNREST", top - 40, "Times-Roman", 12, VOUCHER_INK, 3.6)
    centred("TREE", top - 98, "Times-Roman", 30, VOUCHER_INK, 5)
    centred("CERTIFICATE", top - 140, "Times-Roman", 26, VOUCHER_INK, 3)
    centred("PRESENTED TO", top - 178, "Times-Roman", 8.5, VOUCHER_MUTED, 2)

    name = _text(donor)[:60]
    size = 26
    while size > 12 and stringWidth(name, "Times-Italic", size) > width - 110:
        size -= 1
    centred(name, top - 232, "Times-Italic", size, VOUCHER_INK)

    centred(f"Tree {int(tree['index'])} of ten confirmed donations", top - 282,
            "Times-Roman", 11, VOUCHER_INK)
    label = totals_label(tree.get("totals"))
    size = 22
    while size > 13 and stringWidth(label, "Times-Roman", size) > width - 90:
        size -= 1
    centred(label, top - 352, "Times-Roman", size, VOUCHER_GOLD, 1)
    centred("given across the whole tree", top - 376, "Times-Roman", 9, VOUCHER_MUTED, 1.5)

    centred(_date_text(tree.get("completed_at")), top - 470, "Times-Roman", 11.5, VOUCHER_INK)
    centred("Thank you for growing Signrest's grove.", top - 508, "Times-Italic", 10, VOUCHER_MUTED)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
