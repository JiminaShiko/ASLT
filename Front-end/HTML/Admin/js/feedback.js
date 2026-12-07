(() => {
  const root = document.querySelector("[data-feedback-admin]");
  if (!root) return;
  const sections = Array.from(root.querySelectorAll("[data-section]"), section => ({
    section,
    kind: section.dataset.section,
    list: section.querySelector("[data-list]"),
  }));
  const tabs = Array.from(root.querySelectorAll("[data-tab]"));
  const kindButtons = Array.from(root.querySelectorAll("[data-kind]"));
  const total = root.querySelector("[data-total]");
  const search = root.querySelector("#search");
  const dateFilter = root.querySelector("#feedback-date");
  const clearDate = root.querySelector("[data-clear-date]");
  const status = root.querySelector("[data-status]");
  const pagination = root.querySelector("[data-pages]");
  const previous = root.querySelector("[data-previous]");
  const next = root.querySelector("[data-next]");
  const pageLabel = root.querySelector("[data-page]");
  const dialog = root.querySelector("dialog");
  const dialogBody = dialog.querySelector("[data-dialog-body]");
  const dialogTitle = dialog.querySelector("[data-dialog-title]");
  const close = dialog.querySelector("[data-close]");
  let rows = [];
  let filter = "pending";
  let kind = "feedback";
  let request = 0;
  let busy = false;
  let nextBefore = null;
  let page = 0;
  let pageCursors = [null];
  let searchTimer;
  const pageSize = 5;

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function day(value) {
    const text = String(value || "").replace(" ", "T");
    const withoutZone = text.includes("T") && !/(Z|[+-]\d{2}:\d{2})$/i.test(text);
    const moment = new Date(withoutZone ? text + "Z" : text);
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
    const card = el("article", null, "feedback-card");
    const profile = el("header", null, "feedback-profile");
    const who = el("div", null, "feedback-who");
    who.append(el("strong", item.user_name), el("small",
      [item.user_email, day(item.created_at)].filter(Boolean).join(" · ")));
    profile.append(identity(item), who);
    const content = el("div", null, "feedback-content");
    if (!isContact) content.append(stars(item.rating));
    if (isContact && item.subject) content.append(el("h3", item.subject, "feedback-subject"));
    content.append(el("p", item.message, "feedback-excerpt"));
    // No administrator is named: replies belong to the Signrest team.
    const state = el("span", item.reply ? "Answered" : "Needs reply", "giving-status");
    state.dataset.state = item.reply ? "answered" : "pending";
    const open = el("button", item.reply ? "Read" : "Reply", "giving-btn");
    open.type = "button";
    open.addEventListener("click", () => detail(item));
    const footer = el("footer", null, "feedback-card-footer");
    footer.append(state, open);
    card.append(profile, content, footer);
    return card;
  }

  function emptyCopy(sectionKind) {
    const subject = sectionKind === "contact" ? "contact messages" : "learner feedback";
    if (dateFilter.value) return "No entries match the filters for this date.";
    if (query()) return sectionKind === "contact"
      ? "No contact messages match this search."
      : "No learner feedback matches this search.";
    if (filter === "pending") return `No ${subject} waiting for a reply.`;
    if (filter === "answered") return `No answered ${subject}.`;
    return `No ${subject} yet.`;
  }

  function render(focusSection) {
    const {section, list} = sections.find(section => section.kind === kind);
    const cards = rows.map(row);
    list.replaceChildren(...(cards.length ? cards : [el("p", emptyCopy(kind), "feedback-empty")]));
    pagination.hidden = page === 0 && !nextBefore;
    pageLabel.textContent = `Page ${page + 1}`;
    if (focusSection) section.focus();
  }

  function paintSection() {
    kindButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.kind === kind)));
    sections.forEach(({section, kind: sectionKind}) => { section.hidden = sectionKind !== kind; });
  }

  function query() {
    return (search.value || "").trim();
  }

  function applyDate(params) {
    if (!dateFilter.value) return;
    const nextDate = dateFilter.valueAsDate;
    nextDate.setUTCDate(nextDate.getUTCDate() + 1);
    const start = new Date(`${dateFilter.value}T00:00:00`);
    const end = new Date(`${nextDate.toISOString().split("T")[0]}T00:00:00`);
    params.set("created_from", start.toISOString());
    params.set("created_before", end.toISOString());
  }

  function paintTotal(counts) {
    const labels = {pending: "waiting for a reply", answered: "answered", all: "in total"};
    const count = counts?.[filter] ?? 0;
    total.textContent = `${count} ${count === 1 ? "entry" : "entries"} ${labels[filter]}`;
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

  async function load({reset = false, targetPage = page, cursor = pageCursors[targetPage], linkedId = null} = {}) {
    clearTimeout(searchTimer);
    const ticket = ++request;
    const focusSection = !reset && targetPage !== page;
    previous.disabled = next.disabled = true;
    pagination.setAttribute("aria-busy", "true");
    if (reset) {
      page = targetPage = 0;
      cursor = null;
      pageCursors = [null];
      rows = [];
      nextBefore = null;
      pagination.hidden = true;
      status.textContent = "";
      total.textContent = "Loading inbox…";
      paintSection();
      sections.forEach(({list}) => list.replaceChildren());
    }
    try {
      let linkedEntry;
      if (linkedId) {
        const exact = new URLSearchParams({status: "all", entry: linkedId});
        const inbox = await api(`/api/admin/feedback?${exact}`);
        if (ticket !== request) return;
        linkedEntry = inbox.items?.find(item => String(item.feedback_id) === linkedId);
        if (linkedEntry) {
          kind = linkedEntry.kind === "contact" ? "contact" : "feedback";
          paintSection();
        }
      }

      const params = new URLSearchParams({status: filter, kind, limit: pageSize});
      if (query()) params.set("q", query());
      applyDate(params);
      if (cursor) params.set("before", cursor);
      let data = await api(`/api/admin/feedback?${params}`);
      if (ticket !== request) return;
      // Replies or other live changes can empty the last page.
      while (!data.items.length && targetPage > 0) {
        targetPage -= 1;
        cursor = pageCursors[targetPage];
        if (cursor) params.set("before", cursor);
        else params.delete("before");
        data = await api(`/api/admin/feedback?${params}`);
        if (ticket !== request) return;
      }
      page = targetPage;
      pageCursors[page] = cursor;
      rows = data.items;
      nextBefore = data.next_before;
      paintTotal(data.counts);
      render(focusSection);
      return linkedEntry;
    } catch (error) {
      if (ticket !== request) return;
      if (focusSection) status.textContent = error.message;
      else total.textContent = error.message;
    } finally {
      if (ticket === request) {
        previous.disabled = page === 0;
        next.disabled = !nextBefore;
        pagination.removeAttribute("aria-busy");
      }
    }
  }

  tabs.forEach(tab => tab.addEventListener("click", () => {
    if (filter === tab.dataset.tab) return;
    filter = tab.dataset.tab;
    tabs.forEach(other => other.setAttribute("aria-pressed", String(other === tab)));
    load({reset: true});
  }));
  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    request += 1;
    previous.disabled = next.disabled = true;
    searchTimer = setTimeout(() => load({reset: true}), 200);
  });
  kindButtons.forEach(button => button.addEventListener("click", () => {
    if (kind === button.dataset.kind) return;
    kind = button.dataset.kind;
    load({reset: true});
  }));
  dateFilter.addEventListener("change", () => {
    clearDate.hidden = !dateFilter.value;
    load({reset: true});
  });
  clearDate.addEventListener("click", () => {
    dateFilter.value = "";
    dateFilter.focus();
    dateFilter.dispatchEvent(new Event("change"));
  });
  previous.addEventListener("click", () => {
    status.textContent = "";
    load({targetPage: page - 1});
  });
  next.addEventListener("click", () => {
    status.textContent = "";
    load({targetPage: page + 1, cursor: nextBefore});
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
  const hasRequestedKind = requestedKind === "feedback" || requestedKind === "contact";
  if (hasRequestedKind) kind = requestedKind;
  if (wanted) {
    filter = "all";
    tabs.forEach(tab => tab.setAttribute("aria-pressed", String(tab.dataset.tab === "all")));
  }
  window.adminPageReady = load({
    reset: true,
    linkedId: wanted,
  }).then(item => {
    if (item) detail(item);
  });
})();
