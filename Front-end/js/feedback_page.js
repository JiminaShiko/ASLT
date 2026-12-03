(() => {
  const page = document.querySelector(".feedback-page");
  if (!page) return;
  const form = page.querySelector("[data-feedback-form]");
  if (!form) return;
  const face = page.querySelector(".feedback-face svg");
  const moods = Array.from(face.querySelectorAll("[data-mood]"));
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
  let rating = 3;
  let token = crypto.randomUUID();

  // The eyes follow the pointer: every mood's iris + catchlights sit in a
  // [data-look] group that slides inside the eye white, eased so it glides.
  const lookers = Array.from(face.querySelectorAll("[data-look]"));
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const lookNow = {x: 0, y: 0};
  const lookTo = {x: 0, y: 0};
  let lookFrame = 0;

  function placeLook() {
    lookers.forEach(node => {
      node.style.transform = `translate(${lookNow.x.toFixed(2)}px, ${lookNow.y.toFixed(2)}px)`;
    });
  }

  function glideLook() {
    lookFrame = 0;
    lookNow.x += (lookTo.x - lookNow.x) * 0.2;
    lookNow.y += (lookTo.y - lookNow.y) * 0.2;
    const settled = Math.abs(lookTo.x - lookNow.x) < 0.02 && Math.abs(lookTo.y - lookNow.y) < 0.02;
    if (settled) {
      lookNow.x = lookTo.x;
      lookNow.y = lookTo.y;
    }
    placeLook();
    if (!settled) lookFrame = window.requestAnimationFrame(glideLook);
  }

  function queueLook() {
    if (!lookFrame) lookFrame = window.requestAnimationFrame(glideLook);
  }

  function trackLook(event) {
    const box = face.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const clamp = value => Math.max(-1, Math.min(1, value));
    // Anchored between the eyes, so the gaze travels with the whole face.
    lookTo.x = clamp((event.clientX - (box.left + box.width * 0.5)) / (box.width * 0.5)) * 7;
    lookTo.y = clamp((event.clientY - (box.top + box.height * 0.458)) / (box.height * 0.5)) * 5;
    if (reducedMotion.matches) {
      lookNow.x = lookTo.x;
      lookNow.y = lookTo.y;
      placeLook();
      return;
    }
    queueLook();
  }

  window.addEventListener("pointermove", trackLook, {passive: true});
  window.addEventListener("pointerdown", trackLook, {passive: true});
  window.addEventListener("blur", () => {
    lookTo.x = 0;
    lookTo.y = 0;
    queueLook();
  });
  placeLook();

  function paint(value) {
    const shown = Math.max(1, Math.min(5, Number(value) || 3));
    // classList, not the hidden property: SVG elements do not reflect `hidden`.
    moods.forEach(mood => mood.classList.toggle("is-on", Number(mood.dataset.mood) === shown));
    face.classList.toggle("is-crying", shown === 1);
    face.classList.toggle("is-happy", shown >= 4);
    face.classList.toggle("is-starry", shown === 5);
    stars.forEach(star => {
      const chosen = Number(star.dataset.rating);
      star.classList.toggle("is-on", chosen <= shown);
      star.setAttribute("aria-checked", String(chosen === rating));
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
    star.addEventListener("pointerenter", () => paint(value));
    star.addEventListener("focus", () => paint(value));
    star.addEventListener("click", () => {
      rating = value;
      paint(rating);
      popStars();
    });
  });
  group.addEventListener("pointerleave", () => paint(rating));
  group.addEventListener("focusout", event => {
    if (!group.contains(event.relatedTarget)) paint(rating);
  });

  back.addEventListener("click", () => {
    // The dashboard pushes a history entry per page, so Back returns to the page
    // the reader came from; a direct visit falls back to the translation home.
    if (history.state) {
      history.back();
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
    const moment = new Date(String(value || "").replace(" ", "T"));
    return Number.isNaN(moment.getTime())
      ? String(value || "").slice(0, 10)
      : moment.toLocaleDateString(undefined, {year: "numeric", month: "short", day: "numeric"});
  }

  function entry(item) {
    // Contact Us mail shares this history: it has a subject instead of a star rating.
    const contact = item.kind === "contact";
    const box = el("article", null, "feedback-entry" + (item.reply ? " is-answered" : "")
      + (contact ? " is-contact" : ""));
    const head = el("div", null, "feedback-entry-head");
    if (contact) {
      head.append(el("span", "Contact message", "feedback-entry-kind"));
    } else {
      const starsText = "★".repeat(item.rating) + "☆".repeat(5 - item.rating);
      const score = el("span", starsText, "feedback-entry-stars");
      score.setAttribute("aria-label", `${item.rating} out of 5 stars`);
      head.append(score);
    }
    const when = el("time", day(item.created_at));
    if (item.created_at) when.dateTime = String(item.created_at);
    head.append(when);
    box.append(head);
    if (contact && item.subject) box.append(el("p", item.subject, "feedback-entry-subject"));
    box.append(el("p", item.message, "feedback-entry-body"));
    box.append(el("span", item.reply ? "Answered" : "Waiting for reply", "feedback-entry-state"));
    if (item.reply) {
      const reply = el("div", null, "feedback-reply");
      // Replies are attributed to the team, never to an individual administrator.
      reply.append(el("strong", "Reply from Signrest team"), document.createTextNode(item.reply));
      box.append(reply);
    }
    return box;
  }

  function render(items) {
    if (!items.length) {
      history.replaceChildren(el("p", "You haven’t sent feedback or a contact message yet.", "feedback-empty"));
      return;
    }
    history.replaceChildren(...items.map(entry));
  }

  async function loadHistory() {
    try {
      const response = await fetch("/api/feedback", {cache: "no-store"});
      if (!response.ok) throw new Error("unavailable");
      const data = await response.json();
      render(Array.isArray(data.feedback) ? data.feedback : []);
    } catch {
      history.replaceChildren(el("p", "Your earlier feedback could not be loaded right now.", "feedback-empty"));
    }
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
      rating = 3;
      paint(rating);
      window.SignrestInform?.show("Thanks — your feedback reached the team.", {
        image: "/assets/images/green_element_17.png", compactArt: true,
      });
      await loadHistory();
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
