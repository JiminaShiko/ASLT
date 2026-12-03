/*
 * The signed-in account's live channel.
 *
 * Two events arrive on this user's own private Pusher channel:
 *   - "account-blocked": an administrator banned or deactivated the account, so sign out.
 *   - "notification-created": a new in-app notification, so alert the tab, refresh the bell
 *     badge and let an open inbox reload.
 *   - "donations-changed": a donation was submitted, given evidence or reviewed, so the
 *     admin review list and the donor's own donation log reload with the new status.
 * Its second subscription joins the shared sign-catalogue channel, so an administrator
 * adding, replacing or deleting a sign reaches every admin and learner tab; the live
 * channel also carries ranking, quiz and cursor-effect changes. Feedback activity is
 * sent on the admins' own channels only.
 * Without Pusher nothing is lost: the badge polls, the inbox loads when opened, the
 * catalogue reloads on its next visit, and the session guard still ends a banned
 * account on its next request.
 */
(function () {
  "use strict";

  var PUSHER_SRC = "https://js.pusher.com/8.3.0/pusher.min.js";
  var ALERT_MS = 9000;
  var leaving = false;

  function leave() {
    if (leaving) return;
    leaving = true;
    // The sessions are already ended server-side, so this only clears the cookie.
    fetch("/api/logout", { method: "POST", credentials: "same-origin" })
      .catch(function () { /* the guard clears the cookie on the next request */ })
      .then(function () { window.location.replace("/login"); });
  }

  function loadPusher() {
    return new Promise(function (resolve, reject) {
      if (window.Pusher) return resolve();
      var script = document.createElement("script");
      script.src = PUSHER_SRC;
      script.async = true;
      script.onload = function () { resolve(); };
      script.onerror = function () { reject(new Error("Pusher could not be loaded")); };
      document.head.appendChild(script);
    });
  }

  function inboxUrl() {
    return window.location.pathname.indexOf("/admin-dashboard") === 0
      ? "/admin-dashboard/notifications.html"
      : "/home?page=notification";
  }

  function addStyles() {
    if (document.getElementById("signrest-alert-styles")) return;
    var style = document.createElement("style");
    style.id = "signrest-alert-styles";
    style.textContent = [
      "#signrest-alerts{position:fixed;right:18px;bottom:18px;display:flex;flex-direction:column;gap:10px;",
      "z-index:2147483000;max-width:min(360px,calc(100vw - 36px));font:14px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif}",
      ".signrest-alert{position:relative;background:#0E1B2E;color:#fff;border:1px solid rgba(255,255,255,.16);",
      "border-left:3px solid #b98a4b;border-radius:10px;padding:12px 28px 12px 14px;cursor:pointer;",
      "box-shadow:0 12px 32px rgba(6,14,26,.35);animation:signrest-alert-in .22s ease-out}",
      ".signrest-alert strong{display:block;font-size:13px;letter-spacing:.01em}",
      ".signrest-alert p{margin:4px 0 0;font-size:12px;line-height:1.5;color:rgba(255,255,255,.78);overflow-wrap:anywhere}",
      ".signrest-alert button{position:absolute;top:4px;right:6px;background:none;border:0;color:rgba(255,255,255,.62);",
      "font:16px/1 system-ui,sans-serif;cursor:pointer;padding:3px 4px}",
      ".signrest-alert button:hover,.signrest-alert button:focus-visible{color:#fff}",
      "@keyframes signrest-alert-in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}",
      "@media (prefers-reduced-motion:reduce){.signrest-alert{animation:none}}",
    ].join("");
    document.head.appendChild(style);
  }

  function showAlert(notification) {
    var title = (notification && notification.title) || "";
    var message = (notification && notification.message) || "";
    if (!title && !message) return;
    addStyles();
    var box = document.getElementById("signrest-alerts");
    if (!box) {
      box = document.createElement("div");
      box.id = "signrest-alerts";
      box.setAttribute("role", "status");
      box.setAttribute("aria-live", "polite");
      document.body.appendChild(box);
    }
    var card = document.createElement("div");
    card.className = "signrest-alert";
    card.tabIndex = 0;
    card.setAttribute("role", "link");
    card.title = title ? title + " — open notifications" : "Open notifications";

    var dismissButton = document.createElement("button");
    dismissButton.type = "button";
    dismissButton.textContent = "\u00d7";
    dismissButton.setAttribute("aria-label", "Dismiss notification");
    card.append(dismissButton);

    var heading = document.createElement("strong");
    heading.textContent = title || "New notification";
    card.append(heading);
    if (message) {
      var body = document.createElement("p");
      body.textContent = message;
      card.append(body);
    }

    var timer = 0;
    function dismiss() {
      clearTimeout(timer);
      if (card.parentNode) card.parentNode.removeChild(card);
    }
    function open() {
      var inbox = document.getElementById("admin-inbox");
      if (inbox) {
        dismiss();
        inbox.showPopover();
        inbox.querySelector("button").focus();
      } else if (window.location.pathname.indexOf("/admin-dashboard") !== 0
          && document.getElementById("notificationModal")) {
        // The dashboard opens the inbox in a modal; other surfaces still navigate.
        window.dispatchEvent(new Event("signrest:open-notifications"));
      } else {
        window.location.assign(inboxUrl());
      }
    }

    timer = setTimeout(dismiss, ALERT_MS);
    dismissButton.addEventListener("click", function (event) {
      event.stopPropagation();
      dismiss();
    });
    card.addEventListener("click", open);
    card.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open();
      }
    });

    box.appendChild(card);
    while (box.children.length > 3) box.removeChild(box.firstElementChild);
  }

  function announce(notification) {
    showAlert(notification);
    // The bell badge listens for this; an open inbox reloads its list.
    window.dispatchEvent(new CustomEvent("signrest-notification", { detail: notification }));
    window.dispatchEvent(new Event("signrest-inbox-updated"));
    // The admin dashboard keeps its pages in a frame, so hand the refresh down to it.
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-notification", notification: notification },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function donationsChanged(donation) {
    // The donation pages reload their own lists; an admin page lives in the shell's frame.
    window.dispatchEvent(new CustomEvent("signrest-donations-changed", { detail: donation }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-donation", donation: donation },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function materialsChanged(material) {
    // Learning reloads its catalogue; the admin Sign Materials page lives in the shell's frame.
    window.dispatchEvent(new CustomEvent("signrest-materials-changed", { detail: material }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-materials", material: material },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function rankingChanged(payload) {
    // The dashboard's rank bubble and open leaderboard reload; an admin page lives in the
    // shell's frame, so hand the refresh down to it too.
    window.dispatchEvent(new CustomEvent("signrest-ranking-changed", { detail: payload }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-ranking", payload: payload },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function cursorChanged(payload) {
    // Shared decoration: an administrator changed the cursor catalogue or cover video.
    window.dispatchEvent(new CustomEvent("signrest-cursor-changed", { detail: payload }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-cursor", payload: payload },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function feedbackChanged(payload) {
    // Admin-only channel: a message arrived or was answered, so open review lists reload.
    window.dispatchEvent(new CustomEvent("signrest-feedback-changed", { detail: payload }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-feedback", payload: payload },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  function quizzesChanged(payload) {
    // Learner quiz lists and the admin quiz library reload with the new set.
    window.dispatchEvent(new CustomEvent("signrest-quizzes-changed", { detail: payload }));
    var frame = document.getElementById("adminPageFrame");
    try {
      if (frame && frame.contentWindow) {
        frame.contentWindow.postMessage({ type: "signrest-admin-quiz", payload: payload },
          window.location.origin);
      }
    } catch (error) { /* a frame that cannot be reached simply misses the refresh */ }
  }

  async function start() {
    var config;
    try {
      var response = await fetch("/api/realtime/me", { credentials: "same-origin", cache: "no-store" });
      if (!response.ok) return;
      config = await response.json();
    } catch (error) {
      return; // signed out or offline: nothing to listen for
    }
    if (!config || !config.enabled || !config.channel) return;
    try {
      await loadPusher();
    } catch (error) {
      return;
    }
    var client = new window.Pusher(config.key, {
      cluster: config.cluster,
      forceTLS: true,
      channelAuthorization: { endpoint: config.authEndpoint, transport: "ajax" },
    });
    var channel = client.subscribe(config.channel);
    channel.bind(config.event, leave);
    if (config.notificationEvent) {
      channel.bind(config.notificationEvent, function (notification) { announce(notification); });
    }
    if (config.donationEvent) channel.bind(config.donationEvent, donationsChanged);
    // Admins receive this on their own channel only; learners never see it.
    if (config.feedbackEvent) channel.bind(config.feedbackEvent, feedbackChanged);
    if (config.materialsChannel && config.materialsEvent) {
      // A shared channel: every signed-in tab sees an administrator's catalogue change.
      client.subscribe(config.materialsChannel).bind(config.materialsEvent, materialsChanged);
    }
    if (config.liveChannel) {
      // Shared too: a finished attempt moves the ranking, a published quiz changes the list.
      var live = client.subscribe(config.liveChannel);
      if (config.rankingEvent) live.bind(config.rankingEvent, rankingChanged);
      if (config.quizEvent) live.bind(config.quizEvent, quizzesChanged);
      if (config.cursorEvent) live.bind(config.cursorEvent, cursorChanged);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
