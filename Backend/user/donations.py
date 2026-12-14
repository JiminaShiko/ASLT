"""MM QR and Stripe card donation endpoints, plus in-app notifications."""
import contextvars
import io
import json
import os
import re
import logging
import threading
import time
from contextlib import contextmanager
from functools import partial
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import uuid4

import stripe
from flask import Blueprint, current_app, g, jsonify, redirect, request, send_file, session
from mysql.connector import IntegrityError
from werkzeug.exceptions import (BadRequest, Conflict, Forbidden, HTTPException, NotFound,
                                 ServiceUnavailable)

from config import realtime
from config.database.db_connection import get_db_connection
from config.mailer.mail_service import send_email
from config.mailer.woodland import mail_text, render_woodland_email
from config.stripe_config import stripe_secret_key
from user.special_tags import earned_tag, tag_milestones
from user.donation_files import (VOUCHER_DEFAULT_MESSAGE, certificate_pdf, discard_proof, proof_download,
                                 read_proof, store_proof, totals_label, voucher_pdf)

donations_bp = Blueprint("donations", __name__)
DEMO_MMK_PER_USD = Decimal("3000")
PROVIDERS = {"KBZPay", "WavePay", "CBPay", "AYAPay", "Other"}
STRIPE_MIN_USD = Decimal("1.00")
STRIPE_MAX_USD = Decimal("10000.00")
STRIPE_RETURN_PATH = "/donation/stripe/return"
STRIPE_WEBHOOK_PATH = "/api/stripe/webhook"
VOUCHER_FILENAME = "Signrest-donation-voucher.pdf"

# notify() and announce_donation() queue their live updates here instead of sending
# them straight away, so they leave only once the transaction has committed.
_AFTER_COMMIT_PUSHES: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "donation_after_commit_pushes", default=None)


def _after_commit(push):
    """Run a live update now, or queue it when a transaction is open."""
    pushes = _AFTER_COMMIT_PUSHES.get()
    if pushes is None:
        push()
    else:
        pushes.append(push)


@contextmanager
def database():
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    pushes = []
    token = _AFTER_COMMIT_PUSHES.set(pushes)
    try:
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()
        _AFTER_COMMIT_PUSHES.reset(token)
    # A tab that reloads on a live update must find the committed rows, so nothing
    # leaves here until the transaction above has been committed.
    for push in pushes:
        try:
            push()
        except Exception:  # noqa: BLE001 - a live alert must never fail the request
            current_app.logger.exception("A live update could not be sent after commit")


@donations_bp.before_request
def identify():
    # Stripe posts to the webhook without a session; its signature is the guard.
    if request.path == STRIPE_WEBHOOK_PATH:
        return None
    uid, email = session.get("user_id"), session.get("user_email")
    if not (uid or email):
        if request.path == STRIPE_RETURN_PATH:
            return redirect("/login")
        return jsonify(error="Please sign in."), 401
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            raise Forbidden("Please submit through Signrest.")
        if request.path.startswith("/api/admin/") and request.headers.get("X-Signrest-Request") != "admin":
            raise Forbidden("Please use the admin dashboard.")
        request.max_content_length = 33 * 1024 * 1024
    with database() as cur:
        field, value = ("user_id", uid) if uid else ("email", email)
        cur.execute(f"SELECT user_id, username, email, role FROM users WHERE {field}=%s AND status='active'", (value,))
        g.account = cur.fetchone()
    if not g.account or (request.path.startswith("/api/admin/") and g.account["role"] != "admin"):
        raise Forbidden("This account cannot access this page.")


@donations_bp.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@donations_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "private, no-store"
    return response


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def public_base():
    """Public origin used for Stripe return links and email links."""
    return (os.getenv("SIGNREST_PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL")
            or request.host_url.rstrip("/")).rstrip("/")


def stripe_client():
    stripe.api_key = stripe_secret_key()
    return stripe


def stripe_plain(value) -> Any:
    """Stripe resources are attribute objects, not dicts; normalize for .get()."""
    convert = getattr(value, "to_dict", None)
    return convert() if callable(convert) else value


def note(value, limit):
    if not isinstance(value, str) or len(value.strip()) > limit:
        raise BadRequest(f"Use at most {limit} characters.")
    return value.strip()


def ensure_donation_schema():
    """Add columns the hosted tables may predate: voucher message and the donation tree."""
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SHOW COLUMNS FROM donations LIKE 'message'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE donations ADD COLUMN message VARCHAR(255) NULL")
        cursor.execute("SHOW COLUMNS FROM users LIKE 'special_tag'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE users ADD COLUMN special_tag VARCHAR(60) NULL")
        cursor.execute("SHOW COLUMNS FROM users LIKE 'trees_claimed'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE users ADD COLUMN trees_claimed INT NOT NULL DEFAULT 0")
        cursor.execute("SHOW COLUMNS FROM users LIKE 'donation_tree_types'")
        if cursor.fetchone() is None:
            cursor.execute("ALTER TABLE users ADD COLUMN donation_tree_types JSON NULL")
        conn.commit()
        cursor.close()
    except Exception as err:  # noqa: BLE001 - mirrors ensure_login_columns: warn, don't crash the app
        print(f"[Donation Schema Setup Warning]: {err}")
    finally:
        if conn and conn.is_connected():
            conn.close()


def files_of(row):
    files = row["evidence_files"] or []
    return json.loads(files) if isinstance(files, (str, bytes, bytearray)) else files


def donation(cur, ident, lock=False):
    cur.execute("SELECT d.*, u.email, u.username FROM donations d JOIN users u ON u.user_id=d.user_id "
                "WHERE d.donation_id=%s" + (" FOR UPDATE" if lock else ""), (ident,))
    row = cur.fetchone()
    if not row or (g.account["role"] != "admin" and row["user_id"] != g.account["user_id"]):
        raise NotFound("Donation not found.")
    return row


def notify(cur, ident, kind, title, message, recipient=None, voucher=False):
    """Insert in-app notifications and queue the live alert for after the commit."""
    fields = "notifications (recipient_id, type, title, message, reference_id, has_voucher, is_read, created_at)"
    when = now()
    values = (kind, title, message, ident, int(voucher), when)
    if recipient is None:
        cur.execute("SELECT user_id FROM users WHERE role='admin' AND status='active'")
        recipients = [row["user_id"] for row in cur.fetchall()]
    else:
        recipients = [recipient]
    for user_id in recipients:
        cur.execute(f"INSERT INTO {fields} VALUES (%s,%s,%s,%s,%s,%s,0,%s)", (user_id, *values))
        payload = {
            "notification_id": cur.lastrowid, "type": kind, "title": title, "message": message,
            "reference_id": ident, "has_voucher": int(voucher), "is_read": 0,
            "created_at": when.isoformat(),
        }
        # Outside database() there is no transaction to wait for, so this sends at once.
        _after_commit(partial(realtime.publish_notification, [user_id], payload))


# One donation grows one stage; ten stages fill a tree that can be claimed as a tag.
TREE_STAGES = 10
TREE_TYPES = ("oak", "japanese-maple", "christmas-fir", "willow", "blue-hydrangea", "pink-hydrangea")
TREE_LEVEL_TITLES = ("Seed", "Sprout", "Sapling", "Young Tree", "Leafing Tree",
                     "Blooming Tree", "Branching Tree", "Tall Canopy", "Old Oak",
                     "Elder Oak", "Grand Oak")


def tree_account(cur, user_id, lock=False):
    cur.execute("SELECT trees_claimed, special_tag, donation_tree_types FROM users WHERE user_id=%s"
                + (" FOR UPDATE" if lock else ""), (user_id,))
    return cur.fetchone()


def confirmed_donations(cur, user_id):
    cur.execute("SELECT COUNT(*) AS total FROM donations WHERE user_id=%s AND status='confirmed'",
                (user_id,))
    return int(cur.fetchone()["total"])


def tree_types_of(account):
    stored = account.get("donation_tree_types")
    return json.loads(stored) if isinstance(stored, (str, bytes, bytearray)) else (stored or {})


def save_tree_types(cur, user_id, tree_types):
    cur.execute("UPDATE users SET donation_tree_types=%s WHERE user_id=%s",
                (json.dumps(tree_types, separators=(",", ":")), user_id))


def mark_unplanted_before_confirmation(cur, user_id, account):
    """Distinguish a new cycle waiting for a seed from a pre-existing oak."""
    tree_types = tree_types_of(account)
    claimed = int(account.get("trees_claimed") or 0)
    if str(claimed) not in tree_types and confirmed_donations(cur, user_id) <= claimed * TREE_STAGES:
        tree_types[str(claimed)] = None
        save_tree_types(cur, user_id, tree_types)


def tree_state(cur, user_id, account=None):
    """Return the selected tree and progress earned from confirmed donations."""
    if account is None:
        account = tree_account(cur, user_id) or {}
    total = confirmed_donations(cur, user_id)
    claimed = int(account.get("trees_claimed") or 0)
    tree_types = tree_types_of(account)
    available = max(0, total - claimed * TREE_STAGES)
    # Cycles with progress before seed selection was introduced are oaks.
    current_type = tree_types.get(str(claimed), "oak" if available else None)
    stage = min(TREE_STAGES, available) if current_type else 0
    level_title = TREE_LEVEL_TITLES[stage]
    if current_type == "japanese-maple" and stage >= 8:
        level_title = ("Old Maple", "Elder Maple", "Grand Maple")[stage - 8]
    elif current_type == "willow" and stage >= 8:
        level_title = ("Weeping Willow", "Mature Willow", "Grand Willow")[stage - 8]
    elif current_type in ("blue-hydrangea", "pink-hydrangea") and stage:
        level_title = ("Sprout", "Seedling", "Young Shrub", "Leafing Shrub", "First Buds",
                       "Budding Hydrangea", "First Blooms", "Flowering Hydrangea",
                       "Full Flower Clusters", "Full Bloom")[stage - 1]
    milestones = tag_milestones()
    tag = earned_tag(claimed, account.get("special_tag") or "")
    next_tag = milestones[claimed] if claimed < len(milestones) else None
    return {
        "stage": stage,
        "stages": TREE_STAGES,
        "level_title": level_title,
        "tree_type": current_type,
        "collected_tree_types": [tree_types.get(str(cycle)) or "oak" for cycle in range(claimed)],
        "seed_required": current_type is None,
        "saved_growth": available if current_type is None else 0,
        "confirmed": total,
        "donations_to_next": TREE_STAGES - stage,
        "trees_collected": claimed,
        "claimable": stage >= TREE_STAGES,
        "special_tag": tag["name"] if tag else "",
        "tag_details": tag,
        "tag_milestones": milestones,
        "next_tag": next_tag["name"] if next_tag else "",
        "next_tag_details": next_tag,
    }


def _stamp(value):
    """Dates leave this module as ISO strings, whatever the driver returned."""
    if value is None:
        return None
    convert = getattr(value, "isoformat", None)
    return convert() if callable(convert) else str(value)


def tree_certificates(cur, user_id):
    """One certificate per completed tree: ten confirmed donations, their total."""
    cur.execute("SELECT donation_id, amount, currency, COALESCE(confirmed_at, created_at) AS gift_date "
                "FROM donations WHERE user_id=%s AND status='confirmed' "
                "ORDER BY gift_date, donation_id", (user_id,))
    gifts = cur.fetchall() or []
    trees = []
    for start in range(0, len(gifts) - TREE_STAGES + 1, TREE_STAGES):
        chunk = gifts[start:start + TREE_STAGES]
        totals = {}
        for gift in chunk:
            try:
                value = Decimal(str(gift["amount"] or 0))
            except (TypeError, ValueError, ArithmeticError):
                value = Decimal("0")
            currency = " ".join(str(gift["currency"] or "MMK").split()).upper()
            totals[currency] = totals.get(currency, Decimal("0")) + value
        totals = [{"currency": key, "amount": float(value)}
                  for key, value in sorted(totals.items())]
        trees.append({
            "index": len(trees) + 1,
            "count": len(chunk),
            "donation_ids": [gift["donation_id"] for gift in chunk],
            "totals": totals,
            "total_label": totals_label(totals),
            "started_at": _stamp(chunk[0]["gift_date"]),
            "completed_at": _stamp(chunk[-1]["gift_date"]),
        })
    return trees


def certificate_for(cur, row):
    """The certificate this confirmed donation completes, or None."""
    if not row or row["status"] != "confirmed":
        return None
    for tree in tree_certificates(cur, row["user_id"]):
        if tree["donation_ids"] and tree["donation_ids"][-1] == row["donation_id"]:
            return tree
    return None


def new_voucher_number():
    return "SR-" + uuid4().hex[:20].upper()


def donor_name(row):
    return (row.get("username") or row.get("email") or "Signrest supporter")


@donations_bp.get("/api/donations/tree")
def get_tree():
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    with database() as cur:
        return jsonify(tree=tree_state(cur, g.account["user_id"]))


@donations_bp.post("/api/donations/tree/seed")
def choose_tree_seed():
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    body = request.get_json(silent=True)
    if (not isinstance(body, dict) or body.get("tree_type") not in TREE_TYPES
            or type(body.get("cycle")) is not int):
        raise BadRequest("Choose a valid tree seed.")
    user_id = g.account["user_id"]
    with database() as cur:
        account = tree_account(cur, user_id, lock=True)
        state = tree_state(cur, user_id, account)
        if body["cycle"] != state["trees_collected"]:
            raise Conflict("Your tree cycle has changed. Refresh the page to choose its seed.")
        tree_type = body["tree_type"]
        if state["tree_type"] == tree_type:
            return jsonify(tree=state)
        if state["stage"]:
            raise Conflict("This tree is already growing. Choose another seed after it is complete.")
        tree_types = tree_types_of(account)
        tree_types[str(state["trees_collected"])] = tree_type
        save_tree_types(cur, user_id, tree_types)
        return jsonify(tree=tree_state(cur, user_id))


@donations_bp.post("/api/donations/tree/claim")
def claim_tree():
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    with database() as cur:
        user_id = g.account["user_id"]
        account = tree_account(cur, user_id, lock=True)
        state = tree_state(cur, user_id, account)
        if not state["claimable"]:
            raise BadRequest("Grow the whole tree before claiming its tag.")
        cycle = state["trees_collected"]
        tree_types = tree_types_of(account)
        tree_types[str(cycle)] = state["tree_type"]
        tree_types[str(cycle + 1)] = None
        save_tree_types(cur, user_id, tree_types)
        cur.execute("UPDATE users SET trees_claimed=trees_claimed+1, special_tag=%s WHERE user_id=%s",
                    (state["next_tag"] or state["special_tag"], user_id))
        return jsonify(tree=tree_state(cur, user_id), claimed_tag=state["next_tag"])


def announce_donation(cur, ident, donor_id, status, voucher=False):
    """Queue the live donation refresh for every admin and the donor after the commit."""
    cur.execute("SELECT user_id FROM users WHERE role='admin' AND status='active'")
    recipients = [row["user_id"] for row in cur.fetchall()] + [donor_id]
    payload = {"donation_id": ident, "user_id": donor_id, "status": status,
               "has_voucher": int(voucher), "at": now().isoformat()}
    _after_commit(partial(realtime.publish_donation_changed, recipients, payload))


@donations_bp.get("/api/donations")
@donations_bp.get("/api/admin/donations")
def list_donations():
    admin = request.path.startswith("/api/admin/")
    profile_column = ",u.profile_photo" if admin else ""
    sql = (f"SELECT d.donation_id,d.status,d.amount,d.currency,d.created_at,d.voucher_no,d.payment_method,u.username{profile_column} "
           "FROM donations d JOIN users u ON u.user_id=d.user_id")
    with database() as cur:
        cur.execute(sql + ("" if admin else " WHERE d.user_id=%s") + " ORDER BY d.donation_id DESC",
                    () if admin else (g.account["user_id"],))
        return jsonify(donations=cur.fetchall(), name=g.account["username"] or g.account["email"],
                       email=g.account["email"],
                       tree=None if admin else tree_state(cur, g.account["user_id"]),
                       certificates=[] if admin else tree_certificates(cur, g.account["user_id"]))


@donations_bp.get("/api/donations/<int:ident>")
def get_donation(ident):
    with database() as cur:
        row = donation(cur, ident)
    files = files_of(row)
    row["receipt_image"] = bool(row["receipt_image"])
    row["evidence_files"] = [{"name": item["name"]} for item in files]
    return jsonify(row)


@contextmanager
def staged_uploads():
    keys = []
    try:
        yield keys
    except Exception:
        for key in keys:
            try:
                discard_proof(key)
            except Exception:
                current_app.logger.exception("Could not remove uncommitted donation proof")
        raise


@donations_bp.post("/api/donations")
def submit():
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    provider = request.form.get("provider")
    amount_text = request.form.get("amount", "").strip()
    reference = note(request.form.get("reference", ""), 255).upper()
    message = note(request.form.get("note", ""), 255)
    if provider not in PROVIDERS or not reference:
        raise BadRequest("Choose a payment app and enter the transaction reference.")
    if not re.fullmatch(r"[0-9]{1,10}", amount_text) or int(amount_text) <= 0:
        raise BadRequest("Enter a positive whole MMK amount up to 9,999,999,999.")
    amount = Decimal(amount_text)
    equivalent = (amount / DEMO_MMK_PER_USD).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    receipt = request.files.get("receipt")
    if not receipt:
        raise BadRequest("Attach the payment screenshot.")
    proof = read_proof(receipt, False)
    with staged_uploads() as keys:
        keys.append(store_proof(proof))
        with database() as cur:
            try:
                cur.execute("""INSERT INTO donations
                    (user_id,payment_method,mm_provider,amount,currency,amount_usd_equiv,transaction_ref,
                     receipt_image,donor_note,status,created_at) VALUES (%s,'mm_qr',%s,%s,'MMK',%s,%s,%s,%s,'pending',%s)""",
                            (g.account["user_id"], provider, amount, equivalent, reference, keys[0], message, now()))
            except IntegrityError as error:
                if error.errno == 1062:
                    raise Conflict("This transaction reference has already been submitted.") from error
                raise
            ident = cur.lastrowid
            notify(cur, ident, "donation_pending", "MM QR payment awaiting review",
                   f"{amount:,} MMK from {g.account['username'] or 'a learner'}.")
            announce_donation(cur, ident, g.account["user_id"], "pending")
    return jsonify(donation_id=ident, status="pending"), 201


@donations_bp.post("/api/donations/stripe/checkout")
def stripe_checkout():
    """Open a Stripe-hosted checkout; no dashboard product is needed."""
    if g.account["role"] != "user":
        raise Forbidden("A learner account is required.")
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        raise BadRequest("Invalid checkout request.")
    amount_text = str(body.get("amount", "")).strip()
    message = note(body.get("note", ""), 255)
    if not re.fullmatch(r"[0-9]{1,5}(\.[0-9]{1,2})?", amount_text):
        raise BadRequest("Enter a USD amount such as 10 or 10.50.")
    usd = Decimal(amount_text).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    if not STRIPE_MIN_USD <= usd <= STRIPE_MAX_USD:
        raise BadRequest("Enter a donation between 1 and 10,000 USD.")
    base = public_base()
    try:
        checkout = stripe_client().checkout.Session.create(
            mode="payment",
            line_items=[{
                "quantity": 1,
                "price_data": {
                    "currency": "usd",
                    "unit_amount": int(usd * 100),
                    "product_data": {
                        "name": "Donation to Signrest",
                        "description": "Support Signrest's sign language learning community.",
                    },
                },
            }],
            client_reference_id=str(g.account["user_id"]),
            customer_email=g.account["email"],
            metadata={"user_id": str(g.account["user_id"]), "donor_note": message},
            success_url=f"{base}{STRIPE_RETURN_PATH}?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{base}/home?page=donation&stripe=cancelled",
        )
    except stripe.StripeError as error:
        current_app.logger.exception("Stripe checkout could not be created")
        raise ServiceUnavailable("Card payments are unavailable right now. Please try again.") from error
    return jsonify(url=checkout.url, session_id=checkout.id), 201


def record_stripe_donation(checkout):
    """Insert the confirmed donation for a paid Checkout Session, once."""
    checkout = stripe_plain(checkout)
    if checkout.get("payment_status") != "paid":
        raise Conflict("This Stripe payment has not completed yet.")
    if (checkout.get("currency") or "usd").lower() != "usd":
        raise BadRequest("Only US dollar donations are supported.")
    reference = checkout.get("id") or ""
    metadata = checkout.get("metadata") or {}
    try:
        donor_id = int(metadata.get("user_id") or checkout.get("client_reference_id") or 0)
        amount = (Decimal(int(checkout.get("amount_total") or 0)) / 100).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP)
    except (TypeError, ValueError, ArithmeticError) as error:
        raise BadRequest("This Stripe payment could not be read.") from error
    if not reference or donor_id <= 0 or amount <= 0:
        raise BadRequest("This Stripe payment could not be read.")
    message = note(metadata.get("donor_note") or "", 255)
    with database() as cur:
        account = tree_account(cur, donor_id, lock=True)
        if not account:
            raise NotFound("The donor account no longer exists.")
        cur.execute("SELECT donation_id FROM donations WHERE transaction_ref=%s", (reference,))
        existing = cur.fetchone()
        if existing:
            return existing["donation_id"]
        ident = None
        when = now()
        mark_unplanted_before_confirmation(cur, donor_id, account)
        try:
            cur.execute("""INSERT INTO donations
                (user_id,payment_method,amount,currency,amount_usd_equiv,transaction_ref,donor_note,
                 status,created_at,confirmed_at,reviewed_at,message,voucher_no)
                VALUES (%s,'stripe',%s,'USD',%s,%s,%s,'confirmed',%s,%s,%s,%s,%s)""",
                        (donor_id, amount, amount, reference, message, when, when, when,
                         VOUCHER_DEFAULT_MESSAGE, new_voucher_number()))
            ident = cur.lastrowid
        except IntegrityError as error:
            if error.errno == 1062:
                cur.execute("SELECT donation_id FROM donations WHERE transaction_ref=%s", (reference,))
                existing = cur.fetchone()
                if existing:
                    return existing["donation_id"]
            raise
        cur.execute("SELECT d.*, u.email, u.username FROM donations d JOIN users u ON u.user_id=d.user_id "
                    "WHERE d.donation_id=%s", (ident,))
        row = cur.fetchone()
        certificate = certificate_for(cur, row)
        notify(cur, ident, "donation_confirmed", "Donation confirmed", VOUCHER_DEFAULT_MESSAGE,
               donor_id, voucher=True)
        announce_donation(cur, ident, donor_id, "confirmed", voucher=True)
    if row:
        deliver_decision(row, certificate)
    return ident


@donations_bp.get(STRIPE_RETURN_PATH)
def stripe_return():
    """Verify the session with Stripe, record the donation, then return to Signrest."""
    session_id = request.args.get("session_id", "")
    if not re.fullmatch(r"cs_(test|live)_[A-Za-z0-9_]{8,}", session_id):
        return redirect("/home?page=donation&stripe=cancelled")
    try:
        checkout = stripe_plain(stripe_client().checkout.Session.retrieve(session_id))
    except stripe.StripeError:
        current_app.logger.exception("Stripe checkout could not be read")
        return redirect("/home?page=donation&stripe=error")
    if str((checkout.get("metadata") or {}).get("user_id") or "") != str(g.account["user_id"]):
        raise NotFound("Donation not found.")
    if checkout.get("payment_status") != "paid":
        return redirect("/home?page=donation&stripe=cancelled")
    try:
        ident = record_stripe_donation(checkout)
    except HTTPException:
        current_app.logger.exception("Stripe payment could not be recorded")
        return redirect("/home?page=donation&stripe=error")
    return redirect(f"/home?page=donation&donation={ident}&stripe=success")


@donations_bp.post(STRIPE_WEBHOOK_PATH)
def stripe_webhook():
    """Record paid checkouts even when the donor closes the browser tab."""
    secret = (os.getenv("STRIPE_WEBHOOK_SECRET") or "").strip()
    if not secret:
        return jsonify(error="Stripe webhooks are not configured."), 503
    try:
        event = stripe.Webhook.construct_event(
            request.get_data(), request.headers.get("Stripe-Signature", ""), secret)
    except (ValueError, stripe.SignatureVerificationError):
        current_app.logger.warning("Rejected a Stripe webhook with an invalid signature")
        return jsonify(error="Invalid signature."), 400
    if event["type"] in {"checkout.session.completed", "checkout.session.async_payment_succeeded"}:
        try:
            record_stripe_donation(event["data"]["object"])
        except Exception:  # noqa: BLE001 - Stripe retries any non-2xx response
            current_app.logger.exception("Stripe webhook could not record the donation")
            return jsonify(error="Could not record the donation."), 500
    return jsonify(received=True)


def evidence_allowed(row):
    if row["user_id"] != g.account["user_id"]:
        raise NotFound("Donation not found.")
    if row["status"] != "awaiting_evidence" or row["evidence_submitted_at"]:
        raise Conflict("The evidence form for this donation is closed.")


@donations_bp.post("/api/donations/<int:ident>/evidence")
def add_evidence(ident):
    with database() as cur:
        evidence_allowed(donation(cur, ident))
    message = note(request.form.get("note", ""), 4000)
    files = [f for f in request.files.getlist("files") if f.filename]
    if len(files) > 4 or not (message or files):
        raise BadRequest("Add a note or up to four evidence files.")
    proofs = [(read_proof(f, True), (f.filename or "").rsplit("/", 1)[-1][:180]) for f in files]
    with staged_uploads() as keys:
        records = []
        for proof, name in proofs:
            keys.append(store_proof(proof))
            records.append({"key": keys[-1], "name": name})
        with database() as cur:
            evidence_allowed(donation(cur, ident, lock=True))
            cur.execute("""UPDATE donations SET status='evidence_received', evidence_note=%s,
                        evidence_files=%s,evidence_submitted_at=%s WHERE donation_id=%s""",
                        (message, json.dumps(records), now(), ident))
            notify(cur, ident, "donation_evidence", "New payment evidence", f"Donation #{ident} is ready for final review.")
            announce_donation(cur, ident, g.account["user_id"], "evidence_received")
    return jsonify(status="evidence_received")


@donations_bp.get("/api/donations/<int:ident>/proof/<int:slot>")
def download_proof(ident, slot):
    with database() as cur:
        row = donation(cur, ident)
    keys = [row["receipt_image"], *(f["key"] for f in files_of(row))]
    if slot >= len(keys) or not keys[slot] or not keys[slot].startswith("signrest/donation-proofs/"):
        raise NotFound("Proof file unavailable.")
    preview = slot == 0 and request.args.get("preview") == "1" and keys[0].lower().endswith((".jpg", ".jpeg", ".png"))
    return redirect(proof_download(keys[slot], attachment=not preview))


@donations_bp.get("/api/donations/<int:ident>/voucher")
def view_voucher(ident):
    with database() as cur:
        row = donation(cur, ident)
    if row["status"] != "confirmed":
        raise NotFound("The voucher is available after confirmation.")
    return send_file(io.BytesIO(voucher_pdf(row)), mimetype="application/pdf",
                     download_name=VOUCHER_FILENAME)


@donations_bp.get("/api/donations/certificate/<int:index>")
def view_certificate(index):
    """The certificate for one completed tree: ten confirmed donations and their total."""
    with database() as cur:
        tree = next((item for item in tree_certificates(cur, g.account["user_id"])
                     if item["index"] == index), None)
    if tree is None:
        raise NotFound("This certificate is available once ten donations are confirmed.")
    return send_file(
        io.BytesIO(certificate_pdf(g.account["username"] or g.account["email"] or "Signrest supporter", tree)),
        mimetype="application/pdf",
        download_name=f"Signrest-tree-{index}-certificate.pdf")


def decision_message(row):
    if row["status"] == "confirmed":
        thanks = (row.get("message") or "").strip() or VOUCHER_DEFAULT_MESSAGE
        return "Donation confirmed", thanks
    if row["status"] == "awaiting_evidence":
        return "More payment evidence requested", row["evidence_request_reason"]
    return "Donation review complete", row["review_note"]


def deliver_decision(row, certificate=None):
    title, message = decision_message(row)
    link = f"{public_base()}/home?page=donation&donation={row['donation_id']}"
    action = "Add evidence" if row["status"] == "awaiting_evidence" else "View donation"
    try:
        voucher = (VOUCHER_FILENAME, voucher_pdf(row)) if row["status"] == "confirmed" else None
        attachments = []
        if certificate:
            attachments.append((f"Signrest-tree-{certificate['index']}-certificate.pdf",
                                certificate_pdf(donor_name(row), certificate), "application/pdf"))
        attachment_note = ""
        tone = "honey" if row["status"] == "awaiting_evidence" else "peach"
        if voucher:
            tone = "sage"
            attachment_note = "Your donation voucher and tree certificate are attached." if certificate else (
                "Your donation voucher is attached."
            )
        html_body = render_woodland_email(
            title, "Donation update", f'<p style="margin:0">{mail_text(message or "")}</p>',
            footer=attachment_note, action=(action, link), tone=tone,
        )
        plain_body = f"{message}\n{action}: {link}"
        if attachment_note:
            plain_body += f"\n\n{attachment_note}"
        ok, _ = send_email(
            row["email"], "Signrest · " + title, html_body, plain_body,
            pdf_attachment=voucher, attachments=attachments,
        )
        return ok
    except Exception:
        current_app.logger.exception("Donation email could not be delivered")
        return False


@donations_bp.post("/api/admin/donations/<int:ident>/review")
def review(ident):
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        raise BadRequest("Invalid review request.")
    action = body.get("action")
    reason = note(body.get("reason", ""), 255 if action == "reject" else 500)
    thanks = note(body.get("message", ""), 255) if action == "confirm" else ""
    if action not in ("confirm", "request_evidence", "reject") or (action != "confirm" and not reason):
        raise BadRequest("Choose a review action and supply a reason when required.")
    with database() as cur:
        row = donation(cur, ident, lock=True)
        allowed = {"pending": ("confirm", "request_evidence"), "evidence_received": ("confirm", "reject")}
        if row["payment_method"] != "mm_qr" or action not in allowed.get(row["status"], ()):
            raise Conflict("This donation has already been reviewed or needs a different action.")
        admin = g.account["user_id"]
        when = now()
        if action == "request_evidence":
            cur.execute("""UPDATE donations SET status='awaiting_evidence',evidence_requested_by=%s,
                        evidence_requested_at=%s,evidence_request_reason=%s WHERE donation_id=%s""",
                        (admin, when, reason, ident))
        elif action == "confirm":
            donor_id = row["user_id"]
            mark_unplanted_before_confirmation(cur, donor_id, tree_account(cur, donor_id, lock=True))
            cur.execute("""UPDATE donations SET status='confirmed',confirmed_at=%s,reviewed_at=%s,
                        reviewed_by=%s,message=%s,voucher_no=%s WHERE donation_id=%s""",
                        (when, when, admin, thanks or VOUCHER_DEFAULT_MESSAGE, new_voucher_number(), ident))
        else:
            cur.execute("""UPDATE donations SET status='rejected',reviewed_by=%s,reviewed_at=%s,review_note=%s
                        WHERE donation_id=%s""", (admin, when, reason, ident))
        row = donation(cur, ident)
        confirmed = row["status"] == "confirmed"
        certificate = certificate_for(cur, row) if confirmed else None
        title, message = decision_message(row)
        notify(cur, ident, "donation_" + row["status"], title, message, row["user_id"],
               voucher=confirmed)
        announce_donation(cur, ident, row["user_id"], row["status"], voucher=confirmed)
    return jsonify(status=row["status"], email_sent=deliver_decision(row, certificate))


@donations_bp.post("/api/admin/donations/<int:ident>/email")
def resend(ident):
    with database() as cur:
        row = donation(cur, ident)
    if row["status"] not in ("awaiting_evidence", "confirmed", "rejected"):
        raise Conflict("There is no review email for this status.")
    with database() as cur:
        certificate = certificate_for(cur, row)
    return jsonify(email_sent=deliver_decision(row, certificate))


NOTIFICATION_LIFETIME = timedelta(days=7)


def delete_expired_notifications():
    with database() as cur:
        cur.execute("DELETE FROM notifications WHERE created_at <= %s", (now() - NOTIFICATION_LIFETIME,))


def start_notification_cleanup():
    def cleanup_loop():
        while True:
            try:
                delete_expired_notifications()
            except Exception:
                logging.getLogger(__name__).exception("Notification cleanup failed")
            time.sleep(300)

    threading.Thread(target=cleanup_loop, name="notification-cleanup", daemon=True).start()


@donations_bp.get("/api/notifications")
def inbox():
    current = now()
    with database() as cur:
        cur.execute("""SELECT notification_id,type,title,message,reference_id,has_voucher,is_read,created_at
                    FROM notifications WHERE recipient_id=%s AND created_at > %s
                    ORDER BY created_at DESC, notification_id DESC""", (g.account["user_id"], current - NOTIFICATION_LIFETIME))
        rows = cur.fetchall()
    refresh_after_ms = None
    if rows:
        oldest = rows[-1]["created_at"]
        if isinstance(oldest, str):
            oldest = datetime.fromisoformat(oldest)
        remaining = oldest + NOTIFICATION_LIFETIME - current
        refresh_after_ms = int(remaining.total_seconds() * 1000) + 1
    return jsonify(notifications=rows, refresh_after_ms=refresh_after_ms)


@donations_bp.get("/api/notifications/unread")
def unread():
    with database() as cur:
        cur.execute("SELECT COUNT(*) AS total FROM notifications WHERE recipient_id=%s AND is_read=0 AND created_at > %s",
                    (g.account["user_id"], now() - NOTIFICATION_LIFETIME))
        return jsonify(count=cur.fetchone()["total"])


@donations_bp.post("/api/notifications/read-all")
def mark_all_read():
    with database() as cur:
        cur.execute("UPDATE notifications SET is_read=1 WHERE recipient_id=%s AND is_read=0",
                    (g.account["user_id"],))
    return jsonify(ok=True)


@donations_bp.post("/api/notifications/clear-all")
def clear_all_notifications():
    """Remove every notification this account owns, read or unread."""
    with database() as cur:
        cur.execute("DELETE FROM notifications WHERE recipient_id=%s", (g.account["user_id"],))
    return jsonify(ok=True)


@donations_bp.post("/api/notifications/<int:ident>/read")
def mark_read(ident):
    with database() as cur:
        cur.execute("UPDATE notifications SET is_read=1 WHERE notification_id=%s AND recipient_id=%s",
                    (ident, g.account["user_id"]))
    return jsonify(ok=True)


def selected_notification_ids():
    payload = request.get_json(silent=True)
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list) or not ids or any(
        type(ident) is not int or not 0 < ident <= 2_147_483_647 for ident in ids
    ):
        raise BadRequest("Choose valid notifications.")
    return list(dict.fromkeys(ids))


@donations_bp.post("/api/notifications/read")
def mark_selected_read():
    ids = selected_notification_ids()
    with database() as cur:
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            placeholders = ",".join(["%s"] * len(batch))
            cur.execute(f"""UPDATE notifications SET is_read=1
                        WHERE recipient_id=%s AND notification_id IN ({placeholders})""",
                        (g.account["user_id"], *batch))
    return jsonify(ok=True)


@donations_bp.post("/api/notifications/delete")
def delete_notifications():
    ids = selected_notification_ids()
    with database() as cur:
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            placeholders = ",".join(["%s"] * len(batch))
            cur.execute(f"DELETE FROM notifications WHERE recipient_id=%s AND notification_id IN ({placeholders})",
                        (g.account["user_id"], *batch))
    return jsonify(ok=True)
