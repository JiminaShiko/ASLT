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
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from werkzeug.exceptions import BadRequest, ServiceUnavailable

from config.cloudinary import _get_cloudinary_config

DONATION_IMAGES = Path(__file__).resolve().parents[2] / "Front-end" / "assets" / "images"
VOUCHER_BACKGROUND = DONATION_IMAGES / "donation-voucher-woodland.jpg"
CERTIFICATE_BACKGROUND = DONATION_IMAGES / "donation-certificate-floral.jpg"
DONATION_LOGO = DONATION_IMAGES / "signrest-favicon.png"
VOUCHER_PAGE = (480, 640)
CERTIFICATE_PAGE = landscape(A4)
INK = HexColor("#2E4733")
MUTED = HexColor("#555E46")
PEACH_INK = HexColor("#974D40")
GOLD_INK = HexColor("#77582C")
PAPER = HexColor("#FFF8E6")
RULE = HexColor("#C6BB93")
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


def _background(pdf, artwork, width, height):
    if artwork.is_file():
        pdf.drawImage(ImageReader(str(artwork)), 0, 0, width=width, height=height)
    else:
        pdf.setFillColor(PAPER)
        pdf.rect(0, 0, width, height, fill=1, stroke=0)


def _line(pdf, value, x, y, width, *, font="Helvetica", size=12, color=INK, centered=False):
    text = _text(value)
    measured = stringWidth(text, font, size)
    if measured > width:
        size *= width / measured
    pdf.setFont(font, size)
    pdf.setFillColor(color)
    if centered:
        pdf.drawCentredString(x, y, text)
    else:
        pdf.drawString(x, y, text)


def _logo(pdf, x, y, size):
    if DONATION_LOGO.is_file():
        pdf.drawImage(ImageReader(str(DONATION_LOGO)), x, y, width=size, height=size,
                      preserveAspectRatio=True, anchor="c", mask="auto")


def voucher_pdf(row):
    """Issue one receipt-style voucher for a confirmed donation."""
    width, height = VOUCHER_PAGE
    buffer = io.BytesIO()
    pdf = Canvas(buffer, pagesize=VOUCHER_PAGE)
    pdf.setTitle("Signrest donation voucher")
    pdf.setAuthor("Signrest")
    pdf.setSubject("Donation voucher")
    _background(pdf, VOUCHER_BACKGROUND, width, height)

    pdf.setStrokeColor(RULE)

    center = width / 2
    inset_width = width - 172
    _logo(pdf, center - 18, 506, 36)
    _line(pdf, "SIGNREST", center, 488, inset_width, font="Helvetica-Bold", size=11, centered=True)
    _line(pdf, "Donation voucher", center, 452, inset_width, font="Times-Bold", size=30, centered=True)
    pdf.line(93, 432, width - 93, 432)
    _line(pdf, "PRESENTED TO", center, 408, inset_width, font="Helvetica-Bold", size=9, color=MUTED, centered=True)
    _line(pdf, _donor(row), center, 376, inset_width, font="Times-Italic", size=28, centered=True)

    message = _text(_field(row, "message")) or VOUCHER_DEFAULT_MESSAGE
    message_size = 11.5
    message_lines = simpleSplit(message, "Helvetica", message_size, inset_width)
    while len(message_lines) > 4 and message_size > 8:
        message_size -= 0.5
        message_lines = simpleSplit(message, "Helvetica", message_size, inset_width)
    for index, line in enumerate(message_lines):
        _line(pdf, line, center, 345 - index * 14, inset_width, size=message_size, color=MUTED, centered=True)

    _line(pdf, _money(row), center, 251, inset_width, font="Times-Bold", size=27, color=GOLD_INK, centered=True)
    _line(pdf, _method(row), center, 221, inset_width, size=11, centered=True)
    _line(pdf, _voucher_date(row), center, 201, inset_width, size=11, centered=True)
    voucher_no = _text(_field(row, "voucher_no"))
    if voucher_no:
        pdf.line(93, 174, width - 93, 174)
        _line(pdf, "VOUCHER NUMBER", center, 151, inset_width, font="Helvetica-Bold", size=9, color=MUTED, centered=True)
        _line(pdf, voucher_no, center, 131, inset_width, size=11, centered=True)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _ordinal(number):
    if 11 <= number % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def certificate_pdf(donor, tree):
    """Recognize one completed tree and the donations that grew it."""
    width, height = CERTIFICATE_PAGE
    buffer = io.BytesIO()
    pdf = Canvas(buffer, pagesize=CERTIFICATE_PAGE)
    pdf.setTitle("Signrest Grove Milestone Certificate")
    pdf.setAuthor("Signrest")
    pdf.setSubject("Grove Milestone Certificate")
    _background(pdf, CERTIFICATE_BACKGROUND, width, height)

    left = width * .413
    right = width - 47
    content_width = right - left
    logo_size = 56
    title_y = height - 135
    _line(pdf, "SIGNREST", left, height - 83, content_width, font="Helvetica-Bold", size=13, color=MUTED)
    _logo(pdf, right - logo_size, title_y - 17, logo_size)
    title_offset = logo_size + 8
    _line(pdf, "Grove Milestone Certificate", left, title_y, content_width - title_offset,
          font="Times-Bold", size=31)

    _line(pdf, "PRESENTED TO", left, height - 201, content_width, font="Helvetica-Bold", size=11, color=MUTED)
    _line(pdf, donor, left, height - 250, content_width, font="Times-Italic", size=41, color=PEACH_INK)

    milestone = _ordinal(int(tree["index"]))
    _line(pdf, f"{milestone} Tree completed", left, height - 308, content_width, font="Helvetica-Bold", size=18)
    _line(pdf, "Thank you for helping grow Signrest’s grove.",
          left, height - 334, content_width, size=13, color=MUTED)

    pdf.setStrokeColor(RULE)
    pdf.line(left, height - 363, right, height - 363)
    _line(pdf, "TOTAL CONTRIBUTED", left, height - 391, content_width, font="Helvetica-Bold", size=10, color=MUTED)
    _line(pdf, totals_label(tree.get("totals")), left, height - 428,
          content_width, font="Times-Bold", size=28, color=GOLD_INK)
    _line(pdf, f"Completed {_date_text(tree.get('completed_at'))}", left, height - 483,
          content_width, size=12, color=MUTED)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
