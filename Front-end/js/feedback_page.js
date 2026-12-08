(() => {
  const page = document.querySelector(".feedback-page");
  if (!page) return;
  const form = page.querySelector("[data-feedback-form]");
  if (!form) return;
  const face = page.querySelector(".fb-expression");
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
  const historyRefresh = page.querySelector("[data-history-refresh]");
  const historyType = page.querySelector("[data-history-type]");
  const historyFrom = page.querySelector("[data-history-from]");
  const historyTo = page.querySelector("[data-history-to]");
  let historyRequest = 0;
  let rating = 3;
  let token = crypto.randomUUID();

  // The eyes follow the pointer: every mood's iris + catchlights sit in a
  // [data-look] group that slides inside the eye white, eased so it glides.
  const lookers = Array.from(face.querySelectorAll("[data-look]"));
  const arms = Array.from(page.querySelectorAll("[data-arm]"), arm => ({
    side: Number(arm.dataset.arm),
    stem: arm.querySelector(".fb-twig"),
    fingers: arm.querySelector(".fb-twig-fingers"),
  }));
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const lookNow = {x: 0, y: 0, curl: 0, pose: 0};
  const lookTo = {...lookNow};
  let lookFrame = 0;

  function placeLook() {
    lookers.forEach(node => {
      node.style.transform = `translate(${lookNow.x.toFixed(2)}px, ${lookNow.y.toFixed(2)}px)`;
    });
  }

  function placeArms() {
    const {pose} = lookNow;
    const {x, y, curl} = reducedMotion.matches ? {x:0, y:0, curl:0} : lookNow;
    const raised = Math.max(0, pose);
    const lowered = Math.max(0, -pose);
    for (const {side, stem, fingers} of arms) {
      const shoulderX = 300 + side * 185;
      const shoulderY = 272;
      const restingHandX = 300 + side * (251 + raised * 23);
      const restingHandY = 260 + lowered * 87 - raised * 122;

      // Apply the cursor movement to the rating pose, with more reach at the fingers.
      const armShiftX = x - side * curl * 10;
      const armShiftY = y * 2;
      const handX = restingHandX + x * 2.6 - side * curl * 17;
      const handY = restingHandY + y * 4 - curl * 8;
      const shoulderControlX = 300 + side * 222 + armShiftX;
      const shoulderControlY = shoulderY + lowered * 12 - raised * 9 + armShiftY;
      const handControlX = restingHandX - side * (24 - lowered * 15 - raised * 12) + armShiftX;
      const handControlY = restingHandY + 7 - lowered * 39 + raised * 46 + armShiftY - curl * 16;
      stem.setAttribute("d", `M${shoulderX} ${shoulderY}
        C${shoulderControlX} ${shoulderControlY} ${handControlX} ${handControlY} ${handX} ${handY}`);

      // Follow the curve's tangent so the fingers continue the arm's motion.
      const wristLength = Math.hypot(handX - handControlX, handY - handControlY);
      const forwardX = (handX - handControlX) / wristLength;
      const forwardY = (handY - handControlY) / wristLength;
      const branches = [-7, 0, 7].map((spread, index) => {
        const offset = spread * side;
        const length = [8, 13, 10][index];
        const tipX = handX + forwardX * length - forwardY * offset;
        const tipY = handY + forwardY * length + forwardX * offset;
        return `M${handX} ${handY} Q${handX + forwardX * 4 - forwardY * offset * .35}
          ${handY + forwardY * 4 + forwardX * offset * .35} ${tipX} ${tipY}`;
      });
      fingers.setAttribute("d", branches.join(" "));
    }
  }

  function glideLook() {
    lookFrame = 0;
    lookNow.x += (lookTo.x - lookNow.x) * 0.2;
    lookNow.y += (lookTo.y - lookNow.y) * 0.2;
    lookNow.curl += (lookTo.curl - lookNow.curl) * 0.2;
    lookNow.pose += (lookTo.pose - lookNow.pose) * 0.2;
    const settled = Math.abs(lookTo.x - lookNow.x) < 0.02 &&
      Math.abs(lookTo.y - lookNow.y) < 0.02 && Math.abs(lookTo.curl - lookNow.curl) < 0.005 &&
      Math.abs(lookTo.pose - lookNow.pose) < 0.005;
    if (settled) {
      lookNow.x = lookTo.x;
      lookNow.y = lookTo.y;
      lookNow.curl = lookTo.curl;
      lookNow.pose = lookTo.pose;
    }
    placeLook();
    placeArms();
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
    const dx = (event.clientX - (box.left + box.width * 0.5)) / (box.width * 0.5);
    const dy = (event.clientY - (box.top + box.height * 0.458)) / (box.height * 0.5);
    lookTo.x = clamp(dx) * 7;
    lookTo.y = clamp(dy) * 5;
    lookTo.curl = Math.max(0, 1 - Math.hypot(dx, dy) * 0.7);
    if (reducedMotion.matches) {
      // Apply rating poses without pointer-driven movement.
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
    lookTo.curl = 0;
    if (!reducedMotion.matches) queueLook();
  });
  placeLook();
  placeArms();

  function paint(value) {
    const shown = Math.max(1, Math.min(5, Number(value) || 3));
    lookTo.pose = shown <= 2 ? -1 : shown >= 4 ? 1 : 0;
    if (reducedMotion.matches) {
      lookNow.pose = lookTo.pose;
      placeArms();
    } else if (lookNow.pose !== lookTo.pose) {
      queueLook();
    }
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
    meta.append(el("span", contact ? "Contact us" : "Feedback", "feedback-entry-kind"));
    if (!contact && Number.isInteger(item.rating) && item.rating >= 1 && item.rating <= 5) {
      const score = el("span", `★ ${item.rating}/5`, "feedback-entry-stars");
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

  async function loadHistory() {
    const current = ++historyRequest;
    const from = historyFrom.value;
    const to = historyTo.value;
    const filters = new URLSearchParams();
    if (historyType.value !== "all") filters.set("kind", historyType.value);
    if (from && to && from > to) {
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
    const query = filters.toString();
    history.setAttribute("aria-busy", "true");
    historyRefresh.setAttribute("aria-busy", "true");
    historyRefresh.disabled = true;
    try {
      const response = await fetch(query ? `/api/feedback?${query}` : "/api/feedback", {cache: "no-store"});
      if (!response.ok) throw new Error("unavailable");
      const data = await response.json();
      if (current === historyRequest) render(Array.isArray(data.feedback) ? data.feedback : [], Boolean(query));
    } catch {
      if (current === historyRequest) {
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
    loadHistory();
  });
  for (const control of [historyType, historyFrom, historyTo]) {
    control.addEventListener("change", loadHistory);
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
