"""
Pusher Channels for live sessions, account status and notifications.

The admin page subscribes to one private channel and refreshes when the server says a
session started, ended, closed or was revoked. Every signed-in account also has its own
private channel for account bans and new in-app notifications. This module only needs
the server SDK; when PUSHER_* is not configured it does nothing and pages keep polling.

Never exposed: PUSHER_APP_SECRET. public_config() returns only the browser-safe key.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

log = logging.getLogger(__name__)

DEFAULT_CHANNEL = "private-admin-sessions"
EVENT_NAME = "sessions-changed"
AUTH_ENDPOINT = "/api/realtime/auth"

# One private channel per account, so a ban or deactivation reaches every open tab
# of that user without broadcasting to anybody else.
USER_EVENT = "account-blocked"
USER_AUTH_ENDPOINT = "/api/realtime/auth/user"

# A new row in the notifications table, delivered on the recipient's own channel.
NOTIFICATION_EVENT = "notification-created"

# A donation was submitted, given evidence or reviewed. The admin review list and
# the donor's own log reload on the accounts that care, so nobody has to refresh.
DONATION_EVENT = "donations-changed"

# The sign catalogue (sign_materials) changed. One shared private channel is joined
# by every signed-in account, so an administrator adding, replacing or deleting a
# sign reaches every open admin dashboard and learner page without a refresh.
MATERIALS_EVENT = "materials-changed"
MATERIALS_CHANNEL = "private-signrest-materials"

# The leaderboard and the quiz library change while people are looking at them: a
# finished attempt moves the ranking, and an administrator publishing a quiz changes
# every learner's list. Both ride one shared channel, joined like the catalogue.
LIVE_CHANNEL = "private-signrest-live"
RANKING_EVENT = "ranking-changed"
QUIZ_EVENT = "quizzes-changed"

# Cursor effects and the profile cover video are shared decoration: an administrator
# adding, editing, disabling or deleting an effect (or replacing the cover) reaches
# every open settings page, dashboard trail and profile without a refresh.
CURSOR_EVENT = "cursor-changed"

# A feedback or Contact Us message arrived, or an administrator answered one. Sent on
# the admins' own channels only, so a learner never sees another person's activity.
FEEDBACK_EVENT = "feedback-changed"

_client = None
_client_loaded = False
_client_lock = threading.Lock()


def _setting(name: str) -> str:
    return (os.getenv(name) or "").strip()


def is_configured() -> bool:
    return all(
        _setting(name)
        for name in ("PUSHER_APP_ID", "PUSHER_APP_KEY", "PUSHER_APP_SECRET", "PUSHER_APP_CLUSTER")
    )


def channel_name() -> str:
    return _setting("PUSHER_CHANNEL") or DEFAULT_CHANNEL


def _get_client():
    """The Pusher client, or None when the app has no Pusher credentials."""
    global _client, _client_loaded
    if _client_loaded:
        return _client
    with _client_lock:
        if _client_loaded:
            return _client
        _client_loaded = True
        if not is_configured():
            return None
        try:
            import pusher  # imported lazily so a missing package never breaks startup

            _client = pusher.Pusher(
                app_id=_setting("PUSHER_APP_ID"),
                key=_setting("PUSHER_APP_KEY"),
                secret=_setting("PUSHER_APP_SECRET"),
                cluster=_setting("PUSHER_APP_CLUSTER"),
                ssl=True,
                timeout=3,
            )
        except Exception:  # noqa: BLE001 - realtime must never take the app down
            log.exception("Pusher client could not be created; session updates stay on polling")
            _client = None
    return _client


def public_config() -> dict:
    """What the browser needs to connect. The secret is never included."""
    if not is_configured():
        return {"enabled": False}
    return {
        "enabled": True,
        "key": _setting("PUSHER_APP_KEY"),
        "cluster": _setting("PUSHER_APP_CLUSTER"),
        "channel": channel_name(),
        "event": EVENT_NAME,
        "authEndpoint": AUTH_ENDPOINT,
    }


def authenticate(channel: str, socket_id: str):
    """Private-channel authorization for one subscription (computed locally by the SDK)."""
    client = _get_client()
    if client is None:
        return None
    return client.authenticate(channel, socket_id)


def user_channel(user_id) -> str:
    return f"private-user-{int(user_id)}"


def public_config_for_user(user_id) -> dict:
    """What one signed-in user's browser needs for its own channel."""
    if not is_configured():
        return {"enabled": False}
    return {
        "enabled": True,
        "key": _setting("PUSHER_APP_KEY"),
        "cluster": _setting("PUSHER_APP_CLUSTER"),
        "channel": user_channel(user_id),
        "event": USER_EVENT,
        "notificationEvent": NOTIFICATION_EVENT,
        "donationEvent": DONATION_EVENT,
        "materialsChannel": MATERIALS_CHANNEL,
        "materialsEvent": MATERIALS_EVENT,
        "liveChannel": LIVE_CHANNEL,
        "rankingEvent": RANKING_EVENT,
        "quizEvent": QUIZ_EVENT,
        "cursorEvent": CURSOR_EVENT,
        "feedbackEvent": FEEDBACK_EVENT,
        "authEndpoint": USER_AUTH_ENDPOINT,
    }


def materials_channel() -> str:
    """The shared channel that carries sign-catalogue changes to every signed-in tab."""
    return MATERIALS_CHANNEL


def live_channel() -> str:
    """The shared channel that carries ranking and quiz changes to every signed-in tab."""
    return LIVE_CHANNEL


def publish_user_status(user_id, status: str) -> None:
    """Tell that account's open tabs it was banned/deactivated. Fire-and-forget."""
    client = _get_client()
    if client is None:
        return
    channel = user_channel(user_id)
    payload = {"status": status, "at": datetime.now(timezone.utc).isoformat()}

    def _send():
        try:
            client.trigger(channel, USER_EVENT, payload)
        except Exception:  # noqa: BLE001 - the next request still ends the session
            log.warning("Pusher account event could not be delivered", exc_info=True)

    threading.Thread(target=_send, name="pusher-account", daemon=True).start()


def publish_notification(recipients, notification: dict) -> None:
    """Alert each recipient's open tabs that a notification was created. Fire-and-forget.

    Only called after the INSERT is committed, so a tab that reloads its inbox on
    this event always reads the new row.
    """
    client = _get_client()
    if client is None:
        return
    channels = [user_channel(user_id) for user_id in dict.fromkeys(recipients) if user_id]
    if not channels:
        return
    payload = dict(notification)

    def _send():
        for channel in channels:
            try:
                client.trigger(channel, NOTIFICATION_EVENT, payload)
            except Exception:  # noqa: BLE001 - a missed alert only means the badge waits for its poll
                log.warning("Pusher notification event could not be delivered", exc_info=True)

    threading.Thread(target=_send, name="pusher-notification", daemon=True).start()


def publish_donation_changed(recipients, donation: dict) -> None:
    """Tell the admins and the donor that a donation changed. Fire-and-forget.

    Only called after the INSERT/UPDATE is committed, so a list that reloads on this
    event shows the new status instead of the one it had before the review.
    """
    client = _get_client()
    if client is None:
        return
    channels = [user_channel(user_id) for user_id in dict.fromkeys(recipients) if user_id]
    if not channels:
        return
    payload = dict(donation)

    def _send():
        for channel in channels:
            try:
                client.trigger(channel, DONATION_EVENT, payload)
            except Exception:  # noqa: BLE001 - a missed event only means the list waits for its next load
                log.warning("Pusher donation event could not be delivered", exc_info=True)

    threading.Thread(target=_send, name="pusher-donation", daemon=True).start()


def publish_materials_changed(material: dict) -> None:
    """Tell every signed-in tab that the sign catalogue changed. Fire-and-forget.

    Only called after the INSERT/UPDATE/DELETE is committed, so a page that reloads
    on this event already reads the new rows instead of the old ones.
    """
    client = _get_client()
    if client is None:
        return
    payload = dict(material)

    def _send():
        try:
            client.trigger(MATERIALS_CHANNEL, MATERIALS_EVENT, payload)
        except Exception:  # noqa: BLE001 - a missed event only means the page waits for its next load
            log.warning("Pusher materials event could not be delivered", exc_info=True)

    threading.Thread(target=_send, name="pusher-materials", daemon=True).start()


def _publish_live(event: str, payload: dict, thread_name: str) -> None:
    """Fire-and-forget on the shared live channel; never blocks the request."""
    client = _get_client()
    if client is None:
        return

    def _send():
        try:
            client.trigger(LIVE_CHANNEL, event, payload)
        except Exception:  # noqa: BLE001 - a missed event only means the page waits for its next load
            log.warning("Pusher %s event could not be delivered", event, exc_info=True)

    threading.Thread(target=_send, name=thread_name, daemon=True).start()


def publish_ranking_changed(reason: str, **detail) -> None:
    """The leaderboard moved: learning progress, a finished quiz or confirmed giving."""
    payload = {"reason": reason, "at": datetime.now(timezone.utc).isoformat()}
    payload.update(detail)
    _publish_live(RANKING_EVENT, payload, "pusher-ranking")


def publish_quizzes_changed(action: str, **detail) -> None:
    """The quiz library changed, so open quiz lists and admin managers reload."""
    payload = {"action": action, "at": datetime.now(timezone.utc).isoformat()}
    payload.update(detail)
    _publish_live(QUIZ_EVENT, payload, "pusher-quiz")


def publish_cursor_changed(action: str, **detail) -> None:
    """The cursor catalogue or the profile cover changed, so every tab refreshes.

    Only called after the commit, so a page that reloads on this event already reads
    the new rows instead of the ones it had before the administrator's change.
    """
    payload = {"action": action, "at": datetime.now(timezone.utc).isoformat()}
    payload.update(detail)
    _publish_live(CURSOR_EVENT, payload, "pusher-cursor")


def publish_feedback_changed(recipients, feedback: dict) -> None:
    """Tell the administrators' open feedback lists that a message changed.

    Recipients are admin account ids only; learners get their own reply alert as an
    ordinary notification on their personal channel. Fire-and-forget.
    """
    client = _get_client()
    if client is None:
        return
    channels = [user_channel(user_id) for user_id in dict.fromkeys(recipients) if user_id]
    if not channels:
        return
    payload = dict(feedback)
    payload["at"] = datetime.now(timezone.utc).isoformat()

    def _send():
        for channel in channels:
            try:
                client.trigger(channel, FEEDBACK_EVENT, payload)
            except Exception:  # noqa: BLE001 - a missed event only means the list waits for its next load
                log.warning("Pusher feedback event could not be delivered", exc_info=True)

    threading.Thread(target=_send, name="pusher-feedback", daemon=True).start()


def publish_sessions_changed(reason: str) -> None:
    """Tell connected admin pages to refresh. Fire-and-forget: never blocks or raises."""
    client = _get_client()
    if client is None:
        return
    payload = {"reason": reason, "at": datetime.now(timezone.utc).isoformat()}

    def _send():
        try:
            client.trigger(channel_name(), EVENT_NAME, payload)
        except Exception:  # noqa: BLE001 - a missed event only means the page polls
            log.warning("Pusher event could not be delivered; admin pages will poll", exc_info=True)

    threading.Thread(target=_send, name="pusher-sessions", daemon=True).start()
