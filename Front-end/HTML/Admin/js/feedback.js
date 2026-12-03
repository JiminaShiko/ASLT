(() => {
  const root = document.querySelector("[data-feedback-admin]");
  if (!root) return;
  const list = root.querySelector("[data-list]");
  const tabs = Array.from(root.querySelectorAll("[data-tab]"));
  const total = root.querySelector("[data-total]");
  const search = root.querySelector("#search");
  const kindFilter = root.querySelector("#kindFilter");
  const status = root.querySelector("[data-status]");
  const dialog = root.querySelector("dialog");
  const dialogBody = dialog.querySelector("[data-dialog-body]");
  const dialogTitle = dialog.querySelector("[data-dialog-title]");
  const close = dialog.querySelector("[data-close]");
  let rows = [];
  let counts = {pending: 0, answered: 0, all: 0};
  let filter = "pending";
  let kind = "all";
  let request = 0;
  let busy = false;

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function day(value) {
    const moment = new Date(String(value || "").replace(" ", "T"));
    return Number.isNaN(moment.getTime())
      ? String(value || "").slice(0, 10)
      : moment.toLocaleDateString(undefined, {year: "numeric", month: "short", day: "numeric"});
  }

  function stars(value) {
    const node = el("span", "★".repeat(value) + "☆".repeat(5 - value), "feedback-stars");
    node.setAttribute("aria-label", `${value} out of 5 stars`);
    return node;
  }

  async function api(path, options) {
    const headers = new Headers(options?.headers);
    headers.set("X-Signrest-Request", "admin");
    const response = await fetch(path, {cache: "no-store", ...options, headers});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Could not complete this request. Please try again.");
    return data;
  }

  function identity(item) {
    const initial = Array.from(item.user_name || "S")[0].toLocaleUpperCase();
    const avatar = el("span", initial, "donation-avatar");
    avatar.setAttribute("aria-hidden", "true");
    if (item.user_photo) {
      const image = new Image(42, 42);
      image.alt = "";
      image.addEventListener("error", () => avatar.replaceChildren(initial), {once: true});
      image.src = item.user_photo;
      avatar.replaceChildren(image);
    }
    return avatar;
  }

  function row(item) {
    const isContact = item.kind === "contact";
    const line = el("article", null, "feedback-row");
    const who = el("div", null, "feedback-who");
    who.append(el("strong", item.user_name), el("small",
      [item.user_email, day(item.created_at)].filter(Boolean).join(" · ")));
    line.append(identity(item), who);
    line.append(isContact ? el("span", "Contact", "feedback-kind-tag") : stars(item.rating));
    if (isContact && item.subject) line.append(el("p", item.subject, "feedback-subject"));
    const excerpt = el("p", item.message, "feedback-excerpt");
    // No administrator is named: replies belong to the Signrest team.
    const state = el("span", item.reply ? "Answered" : "Waiting for reply", "giving-status");
    const open = el("button", item.reply ? "Read" : "Reply", "giving-btn");
    open.type = "button";
    open.addEventListener("click", () => detail(item));
    line.append(excerpt, state, open);
    return line;
  }

  function visible() {
    const query = (search.value || "").trim().toLowerCase();
    if (!query) return rows;
    return rows.filter(item => [item.user_name, item.user_email, item.subject, item.message, item.reply]
      .some(value => String(value || "").toLowerCase().includes(query)));
  }

  function emptyCopy() {
    if (query()) return "No messages match that search.";
    if (kind === "contact") return "No contact messages yet.";
    if (kind === "feedback") return "No feedback yet.";
    return "Nothing here yet. New feedback and contact messages land here.";
  }

  function render() {
    const items = visible();
    if (!items.length) {
      list.replaceChildren(el("p", emptyCopy(), "feedback-empty"));
      return;
    }
    list.replaceChildren(...items.map(row));
  }

  function query() {
    return (search.value || "").trim();
  }

  function paintTotal() {
    const labels = {pending: "waiting", answered: "answered", all: "in total"};
    total.textContent = `${counts[filter] ?? 0} ${labels[filter] || ""}`.trim();
  }

  function detail(item) {
    const isContact = item.kind === "contact";
    dialogTitle.textContent = isContact
      ? `Contact message from ${item.user_name}`
      : `Feedback from ${item.user_name}`;
    dialogBody.replaceChildren();
    const meta = el("div", null, "feedback-detail-meta");
    if (isContact) {
      meta.append(el("span", "Contact", "feedback-kind-tag"),
        el("span", item.user_name),
        el("span", item.user_email || "No email on file"),
        el("span", day(item.created_at)));
    } else {
      meta.append(stars(item.rating),
        el("span", item.user_name),
        el("span", item.user_email || "No email on file"),
        el("span", day(item.created_at)));
    }
    dialogBody.append(meta);
    if (isContact && item.subject) dialogBody.append(el("h3", item.subject, "feedback-detail-subject"));
    dialogBody.append(el("p", item.message, "feedback-detail-message"));

    if (item.reply) {
      // A reply is final, so this is read-only. It is the team's reply, not a
      // named administrator's; only the author sees "Your reply".
      const sent = el("div", null, "feedback-sent");
      const author = item.reply_by_me ? "Your reply" : "Reply from Signrest team";
      sent.append(el("strong", author), document.createTextNode(item.reply));
      dialogBody.append(sent);
      if (!dialog.open) dialog.showModal();
      close.focus();
      return;
    }

    const form = el("form", null, "feedback-reply-form");
    const label = el("label", "Write a reply");
    const textarea = el("textarea");
    textarea.name = "reply";
    textarea.rows = 5;
    textarea.maxLength = 3000;
    textarea.value = "";
    textarea.placeholder = `Reply to ${item.user_name} — it appears in their notifications.`;
    label.append(textarea);
    const actions = el("div", null, "giving-actions");
    const send = el("button", "Send reply", "giving-btn primary");
    send.type = "submit";
    actions.append(send);
    const note = el("p", null, "feedback-form-note");
    note.setAttribute("role", "status");
    form.append(label, actions, note);

    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (busy) return;
      const reply = textarea.value.trim();
      if (!reply) {
        note.textContent = "Write a reply first.";
        textarea.focus();
        return;
      }
      busy = true;
      send.disabled = true;
      send.setAttribute("aria-busy", "true");
      note.textContent = "";
      try {
        const data = await api(`/api/admin/feedback/${item.feedback_id}/reply`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({reply}),
        });
        item.reply = data.admin_reply;
        item.status = "answered";
        item.reply_by_me = true;
        status.textContent = `Reply sent to ${item.user_name}.`;
        await load();
        // Re-render in place as a finished reply, so the form cannot send a second one.
        const fresh = rows.find(candidate => candidate.feedback_id === item.feedback_id);
        if (fresh) detail(fresh);
        else dialog.close();
      } catch (error) {
        note.textContent = error.message;
      } finally {
        busy = false;
        send.disabled = false;
        send.removeAttribute("aria-busy");
      }
    });

    dialogBody.append(form);
    if (!dialog.open) dialog.showModal();
    textarea.focus();
  }

  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("mousedown", event => {
    if (event.target === dialog && !busy) dialog.close();
  });
  dialog.addEventListener("cancel", event => { if (busy) event.preventDefault(); });

  async function load() {
    const ticket = ++request;
    try {
      const data = await api(`/api/admin/feedback?status=${encodeURIComponent(filter)}&kind=${encodeURIComponent(kind)}`);
      if (ticket !== request) return;
      rows = Array.isArray(data.items) ? data.items : [];
      counts = data.counts || counts;
      paintTotal();
      render();
    } catch (error) {
      if (ticket !== request) return;
      list.replaceChildren(el("p", error.message, "feedback-empty"));
    }
  }

  tabs.forEach(tab => tab.addEventListener("click", () => {
    if (filter === tab.dataset.tab) return;
    filter = tab.dataset.tab;
    tabs.forEach(other => other.setAttribute("aria-selected", String(other === tab)));
    load();
  }));
  search.addEventListener("input", render);
  kindFilter.addEventListener("change", () => {
    kind = kindFilter.value;
    load();
  });

  window.addEventListener("message", event => {
    if (event.origin !== location.origin || event.source !== window.parent) return;
    const data = event.data || {};
    // An administrator's open list follows new feedback, contact mail and replies,
    // including the ones another administrator handled.
    if (data.type === "signrest-admin-feedback") {
      load();
      return;
    }
    const type = String(data.notification?.type || "");
    if (data.type === "signrest-admin-notification" && (type.startsWith("feedback_") || type.startsWith("contact_"))) {
      load();
    }
  });

  const params = new URLSearchParams(location.search);
  const wanted = params.get("feedback");
  const requestedKind = params.get("kind");
  if (requestedKind === "feedback" || requestedKind === "contact") {
    kind = requestedKind;
    kindFilter.value = kind;
  }
  if (wanted) {
    filter = "all";
    tabs.forEach(tab => tab.setAttribute("aria-selected", String(tab.dataset.tab === "all")));
    paintTotal();
  }
  window.adminPageReady = load().then(() => {
    if (!wanted) return;
    const item = rows.find(candidate => String(candidate.feedback_id) === wanted);
    if (item) detail(item);
  });
})();
