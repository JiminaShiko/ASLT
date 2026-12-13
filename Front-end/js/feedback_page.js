(() => {
  const page = document.querySelector(".feedback-page");
  if (!page) return;
  const form = page.querySelector("[data-feedback-form]");
  if (!form) return;
  const rabbit = page.querySelector("[data-rabbit]");
  const poses = Array.from(rabbit.querySelectorAll("[data-rabbit-pose]"));
  const stars = Array.from(page.querySelectorAll("[data-rating]"));
  const group = page.querySelector("[data-stars]");
  const back = page.querySelector("[data-feedback-back]");
  const cue = page.querySelector("[data-scroll-cue]");
  const historySection = page.querySelector("#feedbackHistory");
  const historyTitle = page.querySelector("#feedback-history-title");
  const textarea = form.elements.message;
  const counter = page.querySelector("[data-counter]");
  const statusLine = page.querySelector("[data-form-status]");
  const submit = form.querySelector("[type=submit]");
  const history = page.querySelector("[data-history]");
  const historyRefresh = page.querySelector("[data-history-refresh]");
  const historyType = page.querySelector("[data-history-type]");
  const historyFrom = page.querySelector("[data-history-from]");
  const historyTo = page.querySelector("[data-history-to]");
  const pager = page.querySelector("[data-history-pager]");
  const previousPage = page.querySelector("[data-history-prev]");
  const nextPage = page.querySelector("[data-history-next]");
  const pageLabel = page.querySelector("[data-history-page]");
  let historyPage = 1;
  let historyRequest = 0;
  let rating = 0;
  let token = crypto.randomUUID();

  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const controller = new AbortController();
  window.signrestFeedbackTracking?.abort();
  window.signrestFeedbackTracking = controller;
  const {signal} = controller;
  let reaction = 0;

  function setLook(x, y) {
    rabbit.style.setProperty("--rabbit-turn-x", `${x * 5}deg`);
    rabbit.style.setProperty("--rabbit-turn-y", `${y * -3}deg`);
    rabbit.style.setProperty("--rabbit-eye-x", `${x * 2.2}px`);
    rabbit.style.setProperty("--rabbit-eye-y", `${y * 1.7}px`);
  }

  function trackLook(event) {
    if (!page.isConnected) {
      controller.abort();
      return;
    }
    if (reaction || motion.matches || event.pointerType === "touch") return;
    const box = rabbit.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const clamp = number => Math.max(-1, Math.min(1, number));
    setLook(clamp((event.clientX - box.left - box.width / 2) / (box.width / 2)),
            clamp((event.clientY - box.top - box.height * .59) / (box.height / 2)));
  }

  window.addEventListener("pointermove", trackLook, {passive: true, signal});
  window.addEventListener("blur", () => setLook(0, 0), {signal});

  function paint(value) {
    reaction = value;
    rabbit.dataset.reaction = String(value);
    poses.forEach(pose => { pose.hidden = Number(pose.dataset.rabbitPose) !== value; });
    if (!value) setLook(0, 0);
    stars.forEach(star => {
      const chosen = Number(star.dataset.rating);
      star.classList.toggle("is-on", chosen <= value);
      star.setAttribute("aria-checked", String(chosen === rating));
      star.tabIndex = chosen === (rating || 1) ? 0 : -1;
    });
  }

  function popStars() {
    group.classList.remove("is-popping");
    void group.offsetWidth;
    group.classList.add("is-popping");
    window.setTimeout(() => group.classList.remove("is-popping"), 560);
  }

  stars.forEach(star => {
    const value = Number(star.dataset.rating);
    star.addEventListener("pointerenter", event => {
      if (event.pointerType !== "touch") paint(value);
    });
    star.addEventListener("focus", () => paint(value));
    star.addEventListener("click", () => {
      rating = value;
      paint(rating);
      popStars();
    });
  });
  group.addEventListener("keydown", event => {
    const index = stars.indexOf(document.activeElement);
    const direction = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1}[event.key];
    if (index < 0 || !direction) return;
    event.preventDefault();
    rating = (index + direction + stars.length) % stars.length + 1;
    stars[rating - 1].focus();
    paint(rating);
  });
  group.addEventListener("pointerleave", () => paint(rating));
  group.addEventListener("focusout", event => {
    if (!group.contains(event.relatedTarget)) paint(rating);
  });

  back.addEventListener("click", () => {
    // The dashboard pushes a history entry per page, so Back returns to the page
    // the reader came from; a direct visit falls back to the translation home.
    if (window.history.state) {
      window.history.back();
      return;
    }
    const translation = document.querySelector('.dock-circle-btn[data-page-link="translation"]');
    if (translation) translation.click();
    else window.location.assign("/home?page=translation");
  });

  cue.addEventListener("click", () => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    historySection.scrollIntoView({behavior: reduce ? "auto" : "smooth", block: "start"});
    historyTitle.focus({preventScroll: true});
  });

  function count() {
    counter.textContent = `${textarea.value.length} / ${textarea.maxLength}`;
  }
  textarea.addEventListener("input", count);

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function day(value) {
    const text = String(value || "").replace(" ", "T");
    const utc = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?$/.test(text) ? text + "Z" : text;
    const moment = new Date(utc);
    return Number.isNaN(moment.getTime())
      ? String(value || "").slice(0, 10)
      : moment.toLocaleDateString(undefined, {year: "numeric", month: "short", day: "numeric"});
  }

  function entry(item) {
    // Contact Us mail shares this history: it has a subject instead of a star rating.
    const contact = item.kind === "contact";
    const box = el("article", null, "feedback-entry");
    const heading = el("header", null, "feedback-entry-head");
    const meta = el("div", null, "feedback-entry-meta");
    meta.append(el("span", contact ? "Contact message" : "Feedback", contact
      ? "feedback-entry-kind is-contact" : "feedback-entry-kind"));
    if (!contact && Number.isInteger(item.rating) && item.rating >= 1 && item.rating <= 5) {
      const score = el("span", null, "feedback-entry-stars");
      const star = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      star.setAttribute("viewBox", "0 0 64 64");
      star.setAttribute("aria-hidden", "true");
      const shape = document.createElementNS("http://www.w3.org/2000/svg", "use");
      shape.setAttribute("href", "#fbStarPath");
      star.append(shape);
      score.append(star, el("span", `${item.rating}/5`));
      score.setAttribute("aria-label", `${item.rating} out of 5 stars`);
      meta.append(score);
    }
    const when = el("time", day(item.created_at));
    if (item.created_at) when.dateTime = String(item.created_at);
    heading.append(meta, when);
    box.append(heading);
    if (contact && item.subject) box.append(el("h3", item.subject, "feedback-entry-subject"));
    box.append(el("p", item.message, "feedback-entry-body"));
    if (item.reply) {
      const reply = el("div", null, "feedback-reply");
      reply.append(el("h4", "Signrest reply"), el("p", item.reply));
      box.append(reply);
    } else {
      box.append(el("p", "Waiting for reply", "feedback-entry-state"));
    }
    return box;
  }

  function render(items, filtered) {
    if (!items.length) {
      history.replaceChildren(el("p", filtered
        ? "No messages match these filters."
        : "You haven’t sent feedback or a contact message yet.", "feedback-empty"));
      return;
    }
    history.replaceChildren(...items.map(entry));
  }

  async function loadHistory(requestedPage = historyPage) {
    const current = ++historyRequest;
    const from = historyFrom.value;
    const to = historyTo.value;
    const filters = new URLSearchParams();
    if (historyType.value !== "all") filters.set("kind", historyType.value);
    if (from && to && from > to) {
      pager.hidden = true;
      history.removeAttribute("aria-busy");
      historyRefresh.removeAttribute("aria-busy");
      historyRefresh.disabled = false;
      history.replaceChildren(el("p", "The start date must be on or before the end date.", "feedback-empty"));
      return;
    }
    if (from) filters.set("created_from", new Date(from + "T00:00:00").toISOString());
    if (to) {
      const end = new Date(to + "T00:00:00");
      end.setDate(end.getDate() + 1);
      filters.set("created_before", end.toISOString());
    }
    const filtered = filters.size > 0;
    filters.set("page", String(requestedPage));
    const query = filters.toString();
    previousPage.disabled = nextPage.disabled = true;
    history.setAttribute("aria-busy", "true");
    historyRefresh.setAttribute("aria-busy", "true");
    historyRefresh.disabled = true;
    try {
      const response = await fetch("/api/feedback?" + query, {cache: "no-store"});
      if (!response.ok) throw new Error("unavailable");
      const data = await response.json();
      if (current === historyRequest) {
        historyPage = data.page;
        pager.hidden = data.page_count <= 1;
        pageLabel.textContent = "Page " + historyPage + " of " + data.page_count;
        previousPage.disabled = historyPage <= 1;
        nextPage.disabled = historyPage >= data.page_count;
        render(Array.isArray(data.feedback) ? data.feedback : [], filtered);
      }
    } catch {
      if (current === historyRequest) {
        pager.hidden = true;
        history.replaceChildren(el("p", "Your earlier feedback could not be loaded right now.", "feedback-empty"));
      }
    } finally {
      if (current === historyRequest) {
        history.removeAttribute("aria-busy");
        historyRefresh.removeAttribute("aria-busy");
        historyRefresh.disabled = false;
      }
    }
  }

  historyRefresh.addEventListener("click", () => {
    historyType.value = "all";
    historyFrom.value = "";
    historyTo.value = "";
    loadHistory(1);
  });
  previousPage.onclick = () => loadHistory(historyPage - 1);
  nextPage.onclick = () => loadHistory(historyPage + 1);
  for (const control of [historyType, historyFrom, historyTo]) {
    control.addEventListener("change", () => loadHistory(1));
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const message = textarea.value.trim();
    statusLine.textContent = "";
    if (!message) {
      statusLine.textContent = "Write a message before sending.";
      textarea.focus();
      return;
    }
    if (!rating) {
      statusLine.textContent = "Choose a star rating before sending.";
      stars[0].focus();
      return;
    }
    submit.disabled = true;
    submit.setAttribute("aria-busy", "true");
    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: {"Content-Type": "application/json", "X-Signrest-Request": "feedback"},
        body: JSON.stringify({message, rating, token}),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || "Could not send your feedback. Please try again.");
      token = crypto.randomUUID();
      textarea.value = "";
      count();
      rating = 0;
      paint(rating);
      window.SignrestInform?.show("Thanks — your feedback reached the team.", {
        image: "/assets/images/feedback-rabbit-happy.webp", compactArt: true,
      });
      await loadHistory(1);
    } catch (error) {
      statusLine.textContent = error.message;
    } finally {
      submit.disabled = false;
      submit.removeAttribute("aria-busy");
    }
  });

  // An administrator replying notifies this account, which also refreshes the history
  // so the answer appears without a reload. feedback.html is re-mounted on every
  // dashboard navigation, so replace the previous handler instead of stacking them.
  if (window.signrestFeedbackLiveHandler) {
    window.removeEventListener("signrest-notification", window.signrestFeedbackLiveHandler);
  }
  window.signrestFeedbackLiveHandler = (event) => {
    if (String((event.detail || {}).type || "").indexOf("feedback_") === 0) loadHistory();
  };
  window.addEventListener("signrest-notification", window.signrestFeedbackLiveHandler);

  paint(rating);
  count();
  loadHistory();
})();
