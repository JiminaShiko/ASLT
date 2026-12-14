(function givingPage() {
  "use strict";
  const root = document.querySelector("[data-giving]");
  if (!root) return;
  const mode = root.dataset.giving;
  const admin = mode === "admin";
  const inbox = mode.endsWith("inbox");
  const donor = mode === "donor";
  const list = root.querySelector("[data-list]");
  const dialog = root.querySelector("dialog");
  const dialogBody = dialog?.querySelector("[data-dialog-body]");
  const feedback = root.querySelector("[data-feedback]");
  const close = dialog?.querySelector(".giving-close");
  const filter = root.querySelector("[data-filter]");
  const logFilters = root.querySelector("[data-log-filters]");
  const logPayment = logFilters?.querySelector('[name="payment"]');
  const donationFrom = root.querySelector('[data-donation-from], [data-log-filters] [name="from"]');
  const donationTo = root.querySelector('[data-donation-to], [data-log-filters] [name="to"]');
  const clearDonationDates = root.querySelector("[data-clear-donation-dates]");
  const logPager = root.querySelector("[data-log-pager]");
  const logPrevious = logPager?.querySelector("[data-log-previous]");
  const logNext = logPager?.querySelector("[data-log-next]");
  const logPageLabel = logPager?.querySelector("[data-log-page]");
  const statusNames = {pending:"Pending review", confirmed:"Confirmed", rejected:"Rejected", awaiting_evidence:"Evidence requested", evidence_received:"Evidence received"};
  const adminInbox = mode === "admin-inbox";
  let markingNotices = false;
  let account = {};
  let rows = [];
  let donationPage = 0;
  const donationsPerPage = 8;
  let expiryTimer;
  let inboxRequest = 0;
  let donationRequest = 0;
  let busy = false;
  let dialogVersion = 0;
  function el(tag, text, cls) {
    const element = document.createElement(tag);
    if (cls) element.className = cls;
    if (text != null) element.textContent = text;
    return element;
  }
  function button(label, fn, primary = false) {
    const b = el("button", label, "giving-btn" + (primary ? " primary" : ""));
    b.type = "button";
    b.addEventListener("click", fn);
    return b;
  }
  function link(label, url, newTab = false) {
    const a = el("a", label);
    a.href = url;
    if (newTab) { a.target = "_blank"; a.rel = "noopener"; }
    return a;
  }
  async function api(path, options) {
    const headers = new Headers(options?.headers);
    if (admin) headers.set("X-Signrest-Request", "admin");
    const res = await fetch(path, {cache:"no-store", ...options, headers});
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const error = new Error(data.error || data.message || "Could not complete this request. Please try again.");
      error.status = res.status;
      throw error;
    }
    return data;
  }
  function open(title) {
    dialogVersion++;
    dialog.querySelector("[data-dialog-title]").textContent = title;
    dialogBody.replaceChildren();
    if (!dialog.open) dialog.showModal();
    return dialogVersion;
  }
  root.querySelector("[data-open-donation-guide]")?.addEventListener("click", () => {
    const template = root.querySelector("[data-donation-guide-template]");
    open("Donation guide");
    dialogBody.append(template.content.cloneNode(true));

    const guide = dialogBody.querySelector(".giving-guide");
    const pages = Array.from(guide.querySelectorAll("[data-guide-page]"));
    const previous = guide.querySelector("[data-guide-prev]");
    const next = guide.querySelector("[data-guide-next]");
    const count = guide.querySelector("[data-guide-count]");
    const nextLabel = guide.querySelector("[data-guide-next-label]");
    const dots = pages.map(() => el("span"));
    const progressTrack = guide.querySelector("[data-guide-dots]");
    progressTrack.replaceChildren(...dots);
    let page = 0;

    function showPage(index) {
      page = Math.max(0, Math.min(index, pages.length - 1));
      pages.forEach((panel, position) => { panel.hidden = position !== page; });
      const focused = document.activeElement;
      previous.disabled = page === 0;
      const lastPage = page === pages.length - 1;
      nextLabel.textContent = lastPage ? "Done" : "";
      next.setAttribute("aria-label", lastPage ? "Finish donation guide" : "Next page");
      dots.forEach((dot, position) => {
        dot.classList.toggle("is-reached", position <= page);
        dot.classList.toggle("is-current", position === page);
      });
      progressTrack.style.setProperty("--guide-progress-fill", String(page / Math.max(1, pages.length - 1)));
      count.textContent = `Page ${page + 1} of ${pages.length}`;
      if (focused === previous && previous.disabled) next.focus({preventScroll: true});
    }

    previous.addEventListener("click", () => showPage(page - 1));
    next.addEventListener("click", () => {
      if (page === pages.length - 1) dialog.close();
      else showPage(page + 1);
    });
    guide.addEventListener("keydown", event => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      showPage(page + (event.key === "ArrowRight" ? 1 : -1));
    });
    showPage(0);
    dialog.scrollTop = 0;
    next.focus({preventScroll: true});
  });
  if (close) close.onclick = () => dialog.close();
  // The dimmed area is part of the dialog element, so a press that starts there
  // (never on the card) dismisses it unless a request is in flight.
  dialog?.addEventListener("mousedown", event => {
    if (event.target === dialog && !busy) dialog.close();
  });
  dialog?.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
  dialog?.addEventListener("close", () => { dialogVersion++; });
  function say(message) {
    if (window.SignrestInform) window.SignrestInform.show(message);
    else if (feedback) feedback.textContent = message;
  }
  function sayPayment(message) {
    if (!window.SignrestInform) {
      say(message);
      return;
    }
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.SignrestInform.show(message, {
      image: still ? "/assets/images/donation-turtle-post.png" : "/assets/gif/donation-turtle-post.gif",
      compactArt: true,
    });
  }
  function alertText(message) {
    const line = el("p", message, "giving-error");
    line.setAttribute("role","alert");
    return line;
  }
  async function action(b, work) {
    if (busy) return;
    busy = true;
    b.disabled = close.disabled = true;
    b.setAttribute("aria-busy","true");
    root.querySelectorAll(".giving-error").forEach(n => n.remove());
    try { await work(); }
    catch (err) { (dialog.open ? dialogBody : feedback).append(alertText(err.message)); }
    finally {
      busy = false;
      b.disabled = close.disabled = false;
      b.removeAttribute("aria-busy");
    }
  }
  function amount(row) {
    const value = Number(row.amount);
    return `${row.currency === "USD" ? value.toFixed(2) : value.toLocaleString()} ${row.currency}`;
  }
  function donationDate(value) {
    const stamp = String(value || "").replace(/^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d(?:\.\d+)?)$/, "$1T$2Z");
    return new Date(stamp);
  }
  function dateOf(value) {
    const moment = donationDate(value);
    return Number.isNaN(moment.getTime()) ? String(value || "").slice(0, 10) :
      moment.toLocaleDateString(undefined, {year:"numeric", month:"long", day:"numeric"});
  }
  /* One certificate per completed tree, showing what the ten donations totalled. */
  function certificate(tree) {
    const card = link("", `/api/donations/certificate/${tree.index}`, true);
    card.className = "giving-certificate";
    card.setAttribute("aria-label", `Open the certificate for tree ${tree.index}, ${tree.total_label}`);
    card.innerHTML = '<img class="giving-certificate-frame" src="/assets/images/donation-certificate-frame.webp" width="700" height="692" alt="" loading="lazy" decoding="async">'
      + '<span class="giving-certificate-paper">'
      + '<span class="giving-certificate-brand">SIGNREST</span>'
      + '<span class="giving-certificate-kind">Grove Milestone Certificate</span>'
      + '<span class="giving-certificate-name"></span>'
      + '<span class="giving-certificate-amount"></span>'
      + '<span class="giving-certificate-date"></span></span>';
    card.querySelector(".giving-certificate-name").textContent = account.name || "Signrest supporter";
    card.querySelector(".giving-certificate-amount").textContent = tree.total_label;
    card.querySelector(".giving-certificate-date").textContent =
      `Tree ${tree.index} · ${dateOf(tree.completed_at)}`;
    return card;
  }
  function certificates() {
    const box = root.querySelector("[data-certificates]");
    if (!box) return;
    const trees = [...(account.certificates || [])].sort((a, b) =>
      donationDate(b.completed_at) - donationDate(a.completed_at) || b.index - a.index
    );
    if (!trees.length) {
      const empty = el("section", null, "giving-certificate-empty");
      empty.setAttribute("aria-label", "Certificate progress");
      empty.innerHTML = '<div class="certificate-empty-art" aria-hidden="true">'
        + '<span class="certificate-sun"></span><span class="certificate-hill certificate-hill-back"></span>'
        + '<span class="certificate-hill certificate-hill-front"></span>'
        + '<span class="certificate-sapling"><i></i><i></i><b></b></span></div>'
        + '<div class="certificate-empty-copy"><span class="certificate-empty-kicker">A little forest is growing</span>'
        + '<h3>Your first tree certificate is on its way</h3>'
        + '<p>A certificate appears here once ten confirmed donations have grown a full tree.</p>'
        + '<div class="certificate-growth" role="img" aria-label="Certificate progress: 0 of 10 confirmed donations">'
        + Array.from({length:10}, () => '<i></i>').join('') + '</div>'
        + '<span class="certificate-growth-label">10 confirmed donations · 1 full tree</span></div>';
      box.replaceChildren(empty);
      return;
    }
    box.replaceChildren(...trees.map(certificate));
  }
  /* Views of the donor page: the tree home, the log, certificates and collections. */
  const views = new Map(Array.from(root.querySelectorAll("[data-view]"), view => [view.dataset.view, view]));
  const qrForm = root.querySelector("[data-donation-form]");
  function fillQR() {
    if (!qrForm) return;
    const name = qrForm.elements.namedItem("name");
    const email = qrForm.elements.namedItem("email");
    if (name) name.value = account.name || "";
    if (email) email.value = account.email || "";
  }
  /* One card, two payment methods, switched by the capsule at the top. */
  const payTabs = Array.from(root.querySelectorAll("[data-pay-tab]"));
  const payThumb = root.querySelector(".giving-pay-thumb");
  function showPayPanel(name) {
    payThumb?.classList.toggle("is-right", name === "mmqr");
    payTabs.forEach(tab => {
      const on = tab.dataset.payTab === name;
      tab.classList.toggle("is-on", on);
      tab.setAttribute("aria-selected", String(on));
    });
    root.querySelectorAll("[data-pay-panel]").forEach(panel => {
      panel.hidden = panel.dataset.payPanel !== name;
    });
    if (name === "mmqr") fillQR();
  }
  payTabs.forEach(tab => tab.addEventListener("click", () => showPayPanel(tab.dataset.payTab)));

  const themeOrb = root.querySelector("[data-grove-theme]");
  if (themeOrb) {
    const themeRoot = document.documentElement;
    const grove = themeOrb.closest(".giving-tree-column");
    const stageArt = grove.querySelector("[data-tree-main]");
    const orbitingIcons = themeOrb.querySelector(".giving-theme-icons");
    let inOrbit = false;
    const dockThemeButton = document.getElementById("themeSlotBtn");
    function applyLocalTheme(theme) {
      document.body.classList.toggle("dark-mode", theme === "dark");
      themeRoot.dataset.theme = theme;
      localStorage.setItem("signrest_theme", theme);
    }
    if (!dockThemeButton && !themeRoot.dataset.theme) {
      applyLocalTheme(localStorage.getItem("signrest_theme") === "dark" ? "dark" : "light");
    }
    themeOrb.addEventListener("click", async () => {
      if (inOrbit) return;
      const nextTheme = themeRoot.dataset.theme === "dark" ? "light" : "dark";
      const switchTheme = () => {
        if (themeRoot.dataset.theme === nextTheme) return;
        if (dockThemeButton) dockThemeButton.click();
        else applyLocalTheme(nextTheme);
      };
      if (!orbitingIcons.animate || matchMedia("(prefers-reduced-motion: reduce)").matches) {
        switchTheme();
        return;
      }

      const scene = (stageArt.hidden ? grove : stageArt).getBoundingClientRect();
      const orb = themeOrb.getBoundingClientRect();
      const rest = -Math.PI / 5;
      const radiusX = Math.max(orb.left + orb.width / 2 - scene.left - scene.width / 2, 1) / Math.cos(rest);
      const radiusY = Math.max(40, Math.min(140, scene.height * .37));
      const arc = (start, end, fadeIn) => Array.from({length: 13}, (_, index) => {
        const progress = index / 12;
        const angle = start + (end - start) * progress;
        const x = radiusX * (Math.cos(angle) - Math.cos(rest));
        const y = radiusY * (Math.sin(angle) - Math.sin(rest));
        const opacity = fadeIn ? Math.min(1, progress * 2.5) : Math.min(1, (1 - progress) * 2.5);
        return {transform: `translate(${x}px, ${y}px)`, opacity};
      });

      // The icons disappear for the far side of the orbit, where the theme changes.
      inOrbit = true;
      const out = orbitingIcons.animate(arc(rest, rest - Math.PI * .54, false), {
        duration: 285, easing: "ease-in", fill: "forwards"
      });
      let enter;
      try {
        await out.finished;
        switchTheme();
        if (!grove.isConnected) return;
        const lap = rest - Math.PI * 2;
        enter = orbitingIcons.animate(arc(lap + Math.PI * .28, rest - Math.PI * 2, true), {
          duration: 275, easing: "ease-out"
        });
        out.cancel();
        await enter.finished;
      } catch {
        switchTheme();
      } finally {
        out.cancel();
        enter?.cancel();
        inOrbit = false;
      }
    });
  }

  if (donor && typeof ResizeObserver === "function") {
    const paymentCard = root.querySelector(".giving-pay-card");
    const stageNav = root.querySelector(".tree-stage-nav");
    const treeColumn = stageNav?.closest(".giving-tree-column");
    if (paymentCard && treeColumn) {
      const alignPayment = new ResizeObserver(() => {
        if (!root.isConnected) {
          alignPayment.disconnect();
          return;
        }
        const nav = stageNav.getBoundingClientRect();
        if (!nav.height) {
          paymentCard.style.removeProperty("--payment-card-height");
          return;
        }
        const cardTop = paymentCard.getBoundingClientRect().top;
        // The edge below the card contributes 4px to its visible height.
        const height = Math.round(nav.top + nav.height / 2 - cardTop - 4);
        if (height > 0) paymentCard.style.setProperty("--payment-card-height", `${height}px`);
      });
      alignPayment.observe(treeColumn);
      alignPayment.observe(stageNav);
    }
  }

  /* The tree: one confirmed donation is one stage, ten stages make one tree. */
  let tree = null;
  let previewStage = 0;
  let savingSeed = false;
  const treeTypes = {
    oak: {name: "Oak", fact: "Oak acorns are snacks for squirrels, jays, and many other forest animals."},
    "japanese-maple": {name: "Japanese maple", fact: "Its seeds grow in winged pairs called samaras."},
    "christmas-fir": {name: "Christmas fir", fact: "Fir branches keep their needles through winter, giving the tree its evergreen color."},
    willow: {name: "Willow", fact: "Long, drooping branches give this willow a curtain of soft green leaves.", artExtension: "webp"},
    "blue-hydrangea": {name: "Blue Hydrangea", fact: "Rounded clusters of powder-blue and periwinkle blossoms grow above broad green leaves.", artExtension: "webp"},
    "pink-hydrangea": {name: "Pink Hydrangea", fact: "Soft pink and rose-colored blossoms gather into rounded clusters.", artExtension: "webp"},
  };
  const seedPicker = root.querySelector("[data-seed-picker]");
  const offeredTypes = Object.keys(treeTypes);
  const seedOptions = seedPicker ? offeredTypes.map(type => {
    const choice = el("button");
    choice.type = "button";
    choice.dataset.seedOption = type;
    choice.append(collectionArtwork("giving-seed-preview", 0, type, "span"),
                  el("span", treeTypes[type].name));
    return choice;
  }) : [];
  seedPicker?.querySelector(".giving-seed-options").append(...seedOptions);
  seedOptions.forEach(choice => choice.addEventListener("click", async () => {
    if (!tree || savingSeed) return;
    savingSeed = true;
    donationRequest++;
    seedOptions.forEach(option => { option.disabled = true; });
    const error = seedPicker.querySelector("[data-seed-error]");
    const treeType = choice.dataset.seedOption;
    const cycle = Number(tree.trees_collected);
    error.replaceChildren();
    try {
      let saved;
      try {
        const data = await api("/api/donations/tree/seed", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({tree_type: treeType, cycle})
        });
        saved = data.tree;
      } catch (err) {
        // The write may have committed even if its response was interrupted.
        if (!err.status || err.status >= 500 || err.status === 409) {
          const latest = await api("/api/donations/tree").catch(() => null);
          if (latest?.tree) {
            renderTree(latest.tree);
            if (latest.tree.trees_collected === cycle && latest.tree.tree_type === treeType) {
              saved = latest.tree;
            }
          }
        }
        if (!saved) throw err;
      }
      if (!saved || saved.trees_collected !== cycle || saved.tree_type !== treeType) {
        throw new Error("Your seed selection could not be verified. Please try again.");
      }
      renderTree(saved);
      root.querySelector("[data-tree-name]").focus({preventScroll: true});
      say(`${treeTypes[treeType].name} seed planted.`);
    } catch (err) {
      const message = err.status === 404
        ? "Seed selection is unavailable on this server. Reload after the server has been updated."
        : err.message;
      const target = seedPicker.hidden ? feedback : error;
      target.append(alertText(message));
      if (err.status === 401) target.append(link("Sign in again", "/login"));
    } finally {
      savingSeed = false;
      seedOptions.forEach(option => { option.disabled = false; });
    }
  }));
  const previousStage = root.querySelector("[data-stage-prev]");
  const nextStage = root.querySelector("[data-stage-next]");
  const claimButton = root.querySelector("[data-tree-claim]");
  const claimName = claimButton?.querySelector("[data-tree-claim-name]");
  previousStage?.addEventListener("click", () => showStage(previewStage - 1));
  nextStage?.addEventListener("click", () => showStage(previewStage + 1));

  function showStage(requested) {
    if (!tree) return;
    const earned = Number(tree.stage) || 0;
    const total = Number(tree.stages) || 10;
    previewStage = Math.max(0, Math.min(requested, total));
    const locked = previewStage > earned;
    const holder = root.querySelector("[data-tree-main]");
    const selectSeed = tree.seed_required;
    seedPicker.hidden = !selectSeed;
    holder.hidden = selectSeed;
    claimButton.hidden = selectSeed || !tree.claimable || previewStage !== earned;
    if (!claimButton.hidden) {
      claimName.textContent = tree.next_tag;
      claimButton.setAttribute("aria-label", `Claim the ${tree.next_tag} tag`);
    }
    root.querySelector(".giving-tree-progress").hidden = selectSeed;
    const name = treeTypes[tree.tree_type]?.name || treeTypes.oak.name;
    if (selectSeed) {
      seedPicker.querySelector("h2").textContent = tree.trees_collected
        ? "Choose your next seed" : "Choose your first seed";
      const saved = Number(tree.saved_growth) || 0;
      seedPicker.querySelector("[data-seed-progress]").textContent = saved
        ? `${saved} confirmed donation${saved === 1 ? " is" : "s are"} ready to grow this tree.`
        : "One confirmed donation grows one stage.";
      return;
    }
    holder.classList.toggle("locked-preview", locked);
    root.querySelector("[data-tree-name]").textContent = name;
    const stageLabel = previewStage === 0 ? "Planted seed" : `Stage ${previewStage} of ${total}`;
    holder.setAttribute("aria-label", `${name}, ${stageLabel}${locked ? ", locked" : ""}`);
    window.SignrestTree?.render(holder, previewStage, tree.tree_type || "oak");
    previousStage.disabled = previewStage === 0;
    nextStage.disabled = previewStage === total;
    root.querySelector("[data-tree-lock]").hidden = !locked;
    const dots = root.querySelector("[data-tree-dots]");
    while (dots.children.length < total) dots.append(el("i"));
    Array.from(dots.children).forEach((dot, i) => {
      dot.classList.toggle("is-grown", i < earned);
      dot.classList.toggle("is-preview", i + 1 === previewStage);
    });
    const complete = earned === total;
    const level = root.querySelector("[data-tree-level]");
    level.classList.toggle("is-complete", complete && previewStage === total);
    const growthMessage = locked
      ? "This stage unlocks with more confirmed donations."
      : complete
        ? `Your ${name} is fully grown.`
        : earned === 0
          ? `Your first of ${total} growth stages unlocks with a confirmed donation.`
          : `${tree.donations_to_next} more confirmed donations to reach full growth.`;
    level.textContent = `${stageLabel}. ${growthMessage}`;
  }

  function renderTree(state) {
    if (!state) return;
    tree = state;
    showStage(Number(state.stage) || 0);
    const caption = root.querySelector("[data-tree-caption]");
    const collectedTrees = Number(state.trees_collected) || 0;
    if (caption) { caption.hidden = !collectedTrees; caption.textContent = collectedTrees
      ? `${state.trees_collected} tree${state.trees_collected === 1 ? "" : "s"} collected · ${state.confirmed} confirmed donation${state.confirmed === 1 ? "" : "s"}`
      : ""; }
  }
  if (claimButton) claimButton.addEventListener("click", () => action(claimButton, async () => {
    donationRequest++;
    const data = await api("/api/donations/tree/claim", {method:"POST"});
    renderTree(data.tree);
    say(`Special tag claimed: ${data.claimed_tag}. Choose a seed for your next tree.`);
    seedPicker.querySelector("[data-seed-option]")?.focus({preventScroll: true});
  }));
  function collectionArtwork(className, stage, type, tag = "div") {
    const art = el(tag, null, className);
    art.dataset.tree = "";
    art.dataset.treeType = type;
    const frame = el("img");
    frame.dataset.treeFrame = "";
    frame.alt = "";
    frame.hidden = true;
    frame.decoding = "async";
    art.append(frame);
    if (window.SignrestTree) {
      window.SignrestTree.render(art, stage, type);
    } else {
      const folder = type !== "oak" && Object.hasOwn(treeTypes, type) ? `${type}/` : "";
      const extension = treeTypes[type]?.artExtension || "png";
      frame.src = `/assets/images/tree/${folder}tree_stage_${stage}.${extension}`;
      frame.hidden = false;
    }
    return art;
  }

  root.querySelector("[data-tree-info]")?.addEventListener("click", () => {
    open("Available trees");
    const catalog = el("div", null, "giving-tree-catalog");
    const inventory = el("div", null, "giving-seed-inventory");
    const gallery = el("div", null, "giving-tree-guide");
    inventory.append(gallery);
    const companion = el("div", null, "giving-seed-companion");
    const bubble = el("div", null, "giving-seed-thought");
    const thoughtName = el("strong");
    const thoughtFact = el("p");
    bubble.append(thoughtName, thoughtFact);
    const meadow = el("div", null, "giving-seed-meadow");
    meadow.setAttribute("aria-hidden", "true");
    const insects = el("div", null, "tree-insects");
    insects.setAttribute("aria-hidden", "true");
    insects.append(...Array.from({length:3}, () => el("span")));
    const rabbit = el("div", null, "giving-seed-rabbit");
    for (const part of ["body", "head"]) {
      const image = el("img", null, `giving-seed-rabbit-${part}`);
      image.src = "/assets/images/signrest-rabbit.png";
      image.alt = "";
      image.width = 832;
      image.height = 768;
      image.draggable = false;
      rabbit.append(image);
    }
    companion.append(bubble, meadow, rabbit, insects);
    const entries = offeredTypes.map(type => [type, treeTypes[type]]);
    const pageSize = 6;
    const pageCount = Math.ceil(entries.length / pageSize);
    let page = 0;
    let selectedSeed;
    let hoveredSeed;
    let focusedSeed;
    const pageLabel = el("span");
    pageLabel.setAttribute("aria-live", "polite");
    const previous = button("‹", () => showPage(page - 1));
    const next = button("›", () => showPage(page + 1));
    previous.setAttribute("aria-label", "Previous seed page");
    next.setAttribute("aria-label", "Next seed page");
    if (pageCount > 1) {
      const pager = el("nav", null, "giving-log-pager giving-seed-pager");
      pager.setAttribute("aria-label", "Seed catalog pages");
      pager.append(previous, pageLabel, next);
      inventory.append(pager);
    }

    function showSeedFact() {
      const seed = hoveredSeed || focusedSeed || selectedSeed;
      const {name, fact} = treeTypes[seed];
      thoughtName.textContent = name;
      thoughtFact.textContent = fact;
    }

    function showPage(index) {
      page = Math.max(0, Math.min(index, pageCount - 1));
      const visible = entries.slice(page * pageSize, (page + 1) * pageSize);
      gallery.replaceChildren();
      selectedSeed = visible[0][0];
      hoveredSeed = focusedSeed = null;
      for (const [type, {name, fact}] of visible) {
        const item = button("", () => { selectedSeed = type; showSeedFact(); });
        item.className = "giving-seed-tile";
        const description = el("span", fact, "giving-seed-description");
        description.id = `giving-catalog-fact-${type}`;
        item.setAttribute("aria-label", name);
        item.setAttribute("aria-describedby", description.id);
        item.append(collectionArtwork("giving-seed-preview", 0, type, "span"),
                    el("span", name, "giving-seed-caption"), description);
        item.addEventListener("pointerenter", () => { hoveredSeed = type; showSeedFact(); });
        item.addEventListener("pointerleave", () => { hoveredSeed = null; showSeedFact(); });
        item.addEventListener("focus", () => { focusedSeed = type; showSeedFact(); });
        item.addEventListener("blur", () => { focusedSeed = null; showSeedFact(); });
        gallery.append(item);
      }
      const focused = document.activeElement;
      previous.disabled = page === 0;
      next.disabled = page === pageCount - 1;
      pageLabel.textContent = `Page ${page + 1} of ${pageCount}`;
      if (previous.disabled && focused === previous) next.focus();
      if (next.disabled && focused === next) previous.focus();
      showSeedFact();
    }
    showPage(0);
    catalog.addEventListener("pointermove", event => {
      if (event.pointerType === "touch" || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      const bounds = rabbit.getBoundingClientRect();
      const x = Math.max(-1, Math.min(1, (event.clientX - bounds.left - bounds.width / 2) / 180));
      const y = Math.max(-1, Math.min(1, (event.clientY - bounds.top - bounds.height / 2) / 130));
      rabbit.style.setProperty("--rabbit-turn", `${x * 6}deg`);
      rabbit.style.setProperty("--rabbit-look-x", `${x * 2}px`);
      rabbit.style.setProperty("--rabbit-look-y", `${y * 2}px`);
    });
    catalog.addEventListener("pointerleave", () => {
      for (const property of ["--rabbit-turn", "--rabbit-look-x", "--rabbit-look-y"]) {
        rabbit.style.removeProperty(property);
      }
    });
    catalog.append(inventory, companion);
    dialogBody.append(catalog);
  });

  function collections() {
    const box = root.querySelector("[data-collection]");
    if (!box) return;
    const collected = tree ? Number(tree.trees_collected) || 0 : 0;
    const caption = root.querySelector("[data-collections-caption]");
    if (caption) { caption.hidden = !collected; caption.textContent = collected
      ? `${collected} complete tree${collected === 1 ? "" : "s"} · ten confirmed donations grow one`
      : ""; }
    box.classList.toggle("is-empty", !collected);
    if (!collected) {
      const tag = el("figure", null, "giving-tag");
      const paper = el("img");
      paper.src = "/assets/images/paper_mail_bgremove_2.png";
      paper.alt = "";
      paper.setAttribute("aria-hidden", "true");
      tag.append(paper, el("figcaption", "No trees collected yet — your first is growing on the donation page."));
      box.replaceChildren(tag);
      return;
    }
    const cards = [];
    for (let index = 0; index < collected; index += 1) {
      const card = el("div", null, "giving-collected");
      const type = tree.collected_tree_types?.[index] || "oak";
      const art = collectionArtwork("giving-collected-tree", 10, type);
      card.append(art, el("span", `${(treeTypes[type] || treeTypes.oak).name} · Tree ${index + 1}`));
      cards.push(card);
    }
    box.replaceChildren(...cards);
  }
  function showView(name) {
    if (!views.has(name)) return;
    views.forEach((view, key) => { view.hidden = key !== name; });
    if (name === "donations") donations();
    if (name === "certificates") certificates();
    if (name === "trees") collections();
  }
  root.querySelectorAll("[data-open-view]").forEach(trigger => {
    trigger.addEventListener("click", () => showView(trigger.dataset.openView));
  });
  if (qrForm) qrForm.onsubmit = event => {
    event.preventDefault();
    action(event.submitter, async () => {
      await api("/api/donations", {method:"POST", body:new FormData(qrForm)});
      qrForm.reset();
      fillQR();
      sayPayment("Donation submitted for admin review.");
      showView("donations");
      await load();
    });
  };
  const stripeForm = root.querySelector("[data-stripe-form]");
  if (stripeForm) stripeForm.onsubmit = event => {
    event.preventDefault();
    action(event.submitter, async () => {
      const usd = Number(stripeForm.elements.amount.value);
      if (!(usd >= 1)) throw Error("Enter at least 1 USD.");
      if (usd > 10000) throw Error("Enter at most 10,000 USD.");
      const data = await api("/api/donations/stripe/checkout", {
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({amount:usd.toFixed(2),note:stripeForm.elements.note.value})
      });
      location.assign(data.url);
    });
  };
  /* The snail crawls along the cabinet and thanks the donor every ten seconds. */
  const snail = root.querySelector("[data-snail]");
  if (snail) {
    const bubble = snail.querySelector("[data-snail-bubble]");
    const thanks = [() => `Thanks, ${(account.name || "").trim().split(/\s+/)[0] || "friend"}!`,
      () => "Thanks for caring.", () => "Thanks for the love."];
    let said = 0;
    setInterval(() => {
      bubble.textContent = thanks[said++ % thanks.length]();
      bubble.hidden = false;
      setTimeout(() => { bubble.hidden = true; }, 4500);
    }, 10000);
  }
  function evidenceForm(ident) {
    const form = el("form");
    form.innerHTML = `<h3>Add payment evidence</h3>
      <label>Explanation<textarea name="note" maxlength="4000" rows="3"></textarea></label>
      <label>Up to four JPG, PNG or PDF files (8 MB each)<input type="file" name="files" multiple accept="image/jpeg,image/png,application/pdf"></label>
      <small>You can send this form once. Include a note, files, or both.</small>
      <div><button class="giving-btn primary">Send evidence</button></div>`;
    form.onsubmit = e => {
      e.preventDefault();
      action(e.submitter, async () => {
        const files = form.elements.files.files;
        if (files.length > 4 || [...files].some(f=>f.size > 8*1024*1024)) throw Error("Choose up to four files of 8 MB each.");
        if (!files.length && !form.elements.note.value.trim()) throw Error("Add a note or file first.");
        await api(`/api/donations/${ident}/evidence`, {method:"POST",body:new FormData(form)});
        dialog.close();
        say("Evidence sent for final review.");
        await load();
      });
    };
    return form;
  }
  function reviewForm(row) {
    const form = el("form");
    const initial = row.status === "pending";
    form.innerHTML = `<label>Thank-you message (printed on the voucher and shown in the notification)<textarea rows="2" maxlength="255" name="message" placeholder="Thank you for supporting Signrest."></textarea></label>
      <label>Review reason (used when requesting evidence or rejecting)<textarea rows="2" maxlength="${initial ? 500 : 255}" name="reason"></textarea></label>
      <div class="giving-actions"><button value="confirm" class="giving-btn primary">Confirm donation</button>
      <button value="${initial?"request_evidence":"reject"}" class="giving-btn">${initial?"Request more evidence":"Reject donation"}</button></div>`;
    form.onsubmit = e => {
      e.preventDefault();
      const decision = e.submitter.value;
      const reason = form.elements.reason.value.trim();
      const message = form.elements.message.value.trim();
      action(e.submitter, async () => {
        if (decision !== "confirm" && !reason) throw Error("Add the reason the donor should receive.");
        const data = await api(`/api/admin/donations/${row.donation_id}/review`, {
          method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action:decision,reason,message})
        });
        dialog.close();
        feedback.textContent = data.email_sent ? "Review saved. The donor was notified by email and in Signrest." :
          "Review saved and in-app notification delivered. Email failed. Open the donation under All donations to retry.";
        await load();
      });
    };
    return form;
  }
  function donationLoader(label, size) {
    const templateName = size === "is-payment-proof" ? "data-receipt-loader-template" : "data-giving-loader-template";
    const template = root.querySelector(`[${templateName}]`);
    if (!template) return el("p", label);
    const loader = template.content.firstElementChild.cloneNode(true);
    loader.classList.add(size);
    loader.querySelector("p").textContent = label;
    return loader;
  }

  function donorReceipt(id, row) {
    const receipt = el("div", null, "checkout-receipt");
    receipt.classList.toggle("is-rejected", row.status === "rejected");
    const donorName = el("dl", null, "checkout-donor");
    donorName.append(el("dt", "Donor"), el("dd", row.username || account.name || row.email));
    receipt.append(
      el("strong", amount(row), "checkout-amount"),
      el("span", statusNames[row.status] || row.status, "giving-status"),
      donorName
    );
    if (row.receipt_image) {
      const proofUrl = `/api/donations/${id}/proof/0`;
      const figure = el("figure", null, "receipt-preview");
      const image = el("img");
      image.alt = "Payment screenshot";
      image.hidden = true;
      const state = donationLoader("Loading payment screenshot…", "is-payment-proof");
      image.addEventListener("load", () => {
        image.hidden = false;
        state.remove();
      }, {once:true});
      image.addEventListener("error", () => {
        image.remove();
        const unavailable = el("p", "Preview unavailable.");
        unavailable.setAttribute("role", "status");
        state.replaceWith(unavailable);
      }, {once:true});
      image.src = proofUrl + "?preview=1";
      figure.append(el("figcaption", "Payment screenshot"), state, image,
                    link("Open payment screenshot", proofUrl, true));
      receipt.append(figure);
    }
    if (row.status === "confirmed") {
      const voucher = link("View voucher", `/api/donations/${id}/voucher`, true);
      voucher.className = "checkout-voucher";
      receipt.append(voucher);
    }
    dialogBody.replaceChildren(receipt);

    // Keep review reasons and the evidence form accessible from the donation inbox link.
    const notes = el("div", null, "giving-receipt-notes");
    const attachments = el("div", null, "giving-evidence-files");
    (row.evidence_files || []).forEach((file, index) => {
      attachments.append(link(file.name, `/api/donations/${id}/proof/${index + 1}`, true));
    });
    const entries = [
      ["Evidence requested", row.evidence_request_reason],
      ["Your evidence note", row.evidence_note, attachments],
      ["Review decision", row.review_note]
    ];
    for (const [heading, message, files] of entries) {
      if (!message && !files?.childElementCount) continue;
      const section = el("section");
      section.append(el("h3", heading));
      if (message) section.append(el("p", message));
      if (files?.childElementCount) section.append(files);
      notes.append(section);
    }
    if (notes.childElementCount) dialogBody.append(notes);
    if (row.status === "awaiting_evidence") dialogBody.append(evidenceForm(id));
  }

  async function detail(id, {checkout = false} = {}) {
    const version = open(checkout ? "Donation confirmation" : "Donation details");
    dialogBody.replaceChildren(donationLoader("Loading donation…", "is-donation-details"));
    try {
      const row = await api(`/api/donations/${id}`);
      if (version !== dialogVersion || !dialog.open) return;
      if (!admin) {
        donorReceipt(id, row);
        if (checkout) {
          const message = row.status === "confirmed"
            ? "Payment received. Your voucher is in the donations log."
            : "Your payment is awaiting confirmation.";
          dialog.addEventListener("close", () => sayPayment(message), {once:true});
        }
        return;
      }
      const info = el("dl");
      const fields = [["Donor",row.username || row.email],["Amount",amount(row)],["Status",statusNames[row.status]],["Payment app",row.mm_provider],["Transaction ID",row.transaction_ref],["Donor note",row.donor_note],["Evidence requested",row.evidence_request_reason],["Donor response",row.evidence_note],["Final reason",row.review_note],["Voucher",row.voucher_no]];
      for (const [key,value] of fields) {
        if (!value) continue;
        const field = el("div");
        field.append(el("dt", key), el("dd", value));
        info.append(field);
      }
      dialogBody.replaceChildren(info);
      const primaryActions = el("div", null, "donation-detail-actions");
      if (row.status === "confirmed") {
        const voucher = link("View voucher", `/api/donations/${id}/voucher`, true);
        voucher.className = "giving-btn primary";
        primaryActions.append(voucher);
      }
      if (["confirmed","rejected","awaiting_evidence"].includes(row.status)) {
        const resend=button("Resend review email",()=>action(resend,async()=>{
          const data=await api(`/api/admin/donations/${id}/email`,{method:"POST"});
          if(!data.email_sent) throw Error("Email delivery failed. Please check the mail service and try again.");
          resend.textContent="Email sent";
        }));
        primaryActions.append(resend);
      }
      if (row.receipt_image) {
        const receipt = link("Payment screenshot", `/api/donations/${id}/proof/0`, true);
        receipt.className = "giving-btn";
        primaryActions.append(receipt);
      }
      const attachments = el("div",null,"giving-actions");
      row.evidence_files.forEach((f,i)=>attachments.append(link(f.name,`/api/donations/${id}/proof/${i+1}`,true)));
      if (attachments.childElementCount) dialogBody.append(attachments);
      if (primaryActions.childElementCount) dialogBody.append(primaryActions);
      if (row.payment_method==="mm_qr" && ["pending","evidence_received"].includes(row.status)) dialogBody.append(reviewForm(row));
    } catch (err) { if (version === dialogVersion) dialogBody.replaceChildren(alertText(err.message)); }
  }
  const submittedAtFormat = new Intl.DateTimeFormat(undefined, {
    year:"numeric", month:"short", day:"numeric", hour:"numeric", minute:"2-digit", timeZoneName:"short"
  });
  function donorIdentity(row) {
    const name = row.username?.trim() || "Learner";
    const identity = el("div", null, "donation-identity");
    const initial = Array.from(name)[0].toLocaleUpperCase();
    const avatar = el("span", initial, "donation-avatar");
    avatar.setAttribute("aria-hidden", "true");
    if (row.profile_photo) {
      const photo = el("img");
      photo.alt = "";
      photo.width = photo.height = 42;
      const url = URL.parse(row.profile_photo, location.origin);
      if (url && (url.protocol === "https:" || url.origin === location.origin)) {
        photo.addEventListener("error", () => avatar.replaceChildren(initial), {once:true});
        photo.src = url.href;
        avatar.replaceChildren(photo);
      }
    }
    const text = el("div");
    text.append(el("strong", name));
    const submitted = donationDate(row.created_at);
    if (Number.isFinite(submitted.getTime())) {
      const time = el("time", submittedAtFormat.format(submitted));
      time.dateTime = submitted.toISOString();
      text.append(time);
    }
    identity.append(avatar, text);
    return identity;
  }

  function syncDonationDates(changed) {
    if (!admin || !donationFrom || !donationTo) return;
    const current = new Date();
    const today = [current.getFullYear(), current.getMonth() + 1, current.getDate()]
      .map(part => String(part).padStart(2, "0")).join("-");
    const todayNumber = Date.parse(today);
    const from = donationFrom.valueAsNumber;
    const to = donationTo.valueAsNumber;
    if (from > to && from <= todayNumber) {
      if (changed === "from") donationTo.value = donationFrom.value;
      if (changed === "to") donationFrom.value = donationTo.value;
    }
    donationTo.max = today;
    donationFrom.max = donationTo.valueAsNumber < todayNumber ? donationTo.value : today;
    donationTo.min = donationFrom.valueAsNumber <= todayNumber ? donationFrom.value : "";
    return todayNumber;
  }

  function donations(changedDate) {
    list.replaceChildren();
    const today = syncDonationDates(changedDate);
    const from = donationFrom?.value ? donationFrom.valueAsNumber : -Infinity;
    const to = donationTo?.value ? donationTo.valueAsNumber : Infinity;
    const hasDateFilter = Number.isFinite(from) || Number.isFinite(to);
    if (clearDonationDates) clearDonationDates.hidden = !hasDateFilter;
    const payment = logPayment?.value || "";
    const status = filter?.value || "all";
    const hasFutureDate = (Number.isFinite(from) && from > today) || (Number.isFinite(to) && to > today);
    if (hasFutureDate || from > to) {
      if (logPager) logPager.hidden = true;
      const error = el("p", hasFutureDate ? "Choose dates on or before today."
        : "Choose a From date on or before the To date.");
      error.setAttribute("role", "status");
      list.append(error);
      return;
    }
    const matching = rows.filter(row => {
      if (status !== "all") {
        const matchesStatus = status === "review"
          ? ["pending", "evidence_received"].includes(row.status)
          : row.status === status;
        if (!matchesStatus) return false;
      }
      if (payment && row.payment_method !== payment) return false;
      if (!hasDateFilter) return true;
      const date = donationDate(row.created_at);
      const day = Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
      return day >= from && day <= to;
    });
    let pageRows = matching;
    if (logPager) {
      const pages = Math.ceil(matching.length / donationsPerPage);
      donationPage = Math.max(0, Math.min(donationPage, pages - 1));
      const start = donationPage * donationsPerPage;
      pageRows = matching.slice(start, start + donationsPerPage);
      logPager.hidden = pages <= 1;
      logPrevious.disabled = donationPage === 0;
      logNext.disabled = donationPage >= pages - 1;
      logPageLabel.textContent = pages > 1 ? "Page " + (donationPage + 1) + " of " + pages : "";
    }
    for (const row of pageRows) {
      const line=el("article",null,"giving-row");
      if (admin) {
        line.append(donorIdentity(row), el("strong", amount(row), "donation-amount"));
        line.append(el("span",statusNames[row.status],"giving-status"),button("Details",()=>detail(row.donation_id)));
      } else {
        const main=el("div",null,"log-main");
        const method = { stripe: "Stripe", mm_qr: "MM QR Pay" }[row.payment_method];
        const summary = [dateOf(row.created_at), method].filter(Boolean).join(" · ");
        main.append(el("strong", amount(row)), el("small", summary));
        const open = el("button", "Details", "log-open");
        open.type="button";
        open.addEventListener("click",()=>detail(row.donation_id));
        const status = el("span", statusNames[row.status], "giving-status");
        status.dataset.status = row.status;
        status.classList.toggle("is-rejected", row.status === "rejected");
        line.append(main, status, open);
      }
      list.append(line);
    }
    if (!list.children.length) {
      list.textContent = hasDateFilter || payment || status !== "all"
        ? "No donations match these filters."
        : admin ? "No donations yet." : "Your first donation will appear here.";
    }
  }
  function announceInboxChange() {
    const shell = mode === "admin-inbox" ? window.parent : window;
    shell.dispatchEvent(new Event("signrest-inbox-updated"));
  }

  async function markAllNotices() {
    if (markingNotices || !rows.some(n => !n.is_read)) return;
    const {markAll, status} = inboxTools;
    markingNotices = true;
    status.textContent = "";
    markAll.setAttribute("aria-busy", "true");
    notices();
    try {
      await api("/api/notifications/read-all", {method:"POST"});
      rows.forEach(n => { n.is_read = true; });
      announceInboxChange();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      markingNotices = false;
      markAll.removeAttribute("aria-busy");
      notices();
    }
  }

  async function deleteOneNotice(notificationId) {
    if (markingNotices || !inboxTools) return;
    const {status} = inboxTools;
    markingNotices = true;
    status.textContent = "";
    notices();
    try {
      await api("/api/notifications/delete", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({ids:[notificationId]}),
      });
      ++inboxRequest;
      rows = rows.filter(row => row.notification_id !== notificationId);
      announceInboxChange();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      markingNotices = false;
      notices();
    }
  }

  const trashIcon = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>';

  async function clearNotices() {
    if (markingNotices || !rows.length) return;
    const {status} = inboxTools;
    markingNotices = true;
    status.textContent = "";
    notices();
    try {
      // The server deletes every notification this account owns, so unread rows
      // cannot be left behind by a list that was loaded a moment earlier.
      await api("/api/notifications/clear-all", {method:"POST"});
      ++inboxRequest;
      rows = [];
      list.scrollTop = 0;
      announceInboxChange();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      markingNotices = false;
      notices();
    }
  }

  function setupInboxTools() {
    const controls = el("div", null, "notice-tools");
    const actions = el("div", null, "notice-select-actions");
    const markAll = button("Mark all read", markAllNotices);
    const confirmation = el("dialog", null, "notice-clear-dialog");
    const question = el("h2");
    question.id = "notice-clear-question";
    confirmation.setAttribute("aria-labelledby", question.id);
    const form = el("form", null, "notice-clear-actions");
    form.method = "dialog";
    const cancel = el("button", "Cancel", "giving-btn");
    cancel.type = "submit";
    cancel.value = "cancel";
    cancel.autofocus = true;
    const confirm = el("button", "Delete all", "giving-btn");
    confirm.type = "submit";
    confirm.value = "delete";
    form.append(cancel, confirm);
    confirmation.append(question, form);
    let onConfirm;
    form.addEventListener("submit", event => {
      event.preventDefault();
      if (!confirmation.open) return;
      const action = onConfirm;
      onConfirm = null;
      confirmation.close();
      if (event.submitter === confirm) action();
    });
    function confirmDeletion(message, label, action) {
      if (markingNotices || confirmation.open) return;
      question.textContent = message;
      confirm.textContent = label;
      onConfirm = action;
      confirmation.showModal();
    }
    const clearAll = button("Clear all", () => {
      if (!rows.length) return;
      const message = rows.length === 1 ? "Delete 1 notification?" : `Delete all ${rows.length} notifications?`;
      confirmDeletion(message, "Delete all", clearNotices);
    });
    markAll.disabled = clearAll.disabled = true;
    actions.append(markAll, clearAll);
    const status = el("p", null, "notice-selection-status");
    status.setAttribute("role", "status");
    controls.append(actions, status);
    list.before(controls);
    list.after(confirmation);
    return {markAll, clearAll, status, confirmDeletion};
  }

  const inboxTools = adminInbox ? setupInboxTools() : null;

  // The whole inbox is one scrollable list; no pages and no date filter.
  function notices() {
    const count = root.querySelector(".noti-count");
    if (count) count.textContent = rows.length > 99 ? "99+" : rows.length || "";
    if (inboxTools) {
      inboxTools.markAll.disabled = markingNotices || !rows.some(n => !n.is_read);
      inboxTools.clearAll.disabled = markingNotices || !rows.length;
    }
    const previous = new Map();
    for (const head of list.querySelectorAll(".giving-notice-head")) {
      previous.set(head.getAttribute("aria-controls"), head.getAttribute("aria-expanded") === "true");
    }
    list.replaceChildren();
    for (const n of rows) {
      const line=el("article",null,n.is_read?"giving-notice":"giving-notice is-unread");
      const bodyId=`giving-notice-${n.notification_id}`;
      const wasOpen = previous.get(bodyId) === true;
      const head=el("button",null,"giving-notice-head");
      head.type="button";
      head.setAttribute("aria-expanded",String(wasOpen));
      head.setAttribute("aria-controls",bodyId);
      head.append(el("span",n.title,"giving-notice-title"));
      // The admin card puts a delete button where the arrow was; the whole row
      // then opens the notice.
      if (!adminInbox) head.append(el("span",null,"giving-notice-chevron"));
      head.append(
        el("span",donationDate(n.created_at).toLocaleDateString(undefined,{day:"numeric",month:"short",year:"numeric"}),"giving-notice-date"));
      const panel=el("div",null,"giving-notice-body");
      panel.id=bodyId;
      panel.hidden=!wasOpen;
      panel.append(el("p",n.message));
      function mark() {
        if (n.is_read) return;
        n.is_read=true;
        line.classList.remove("is-unread");
        const shell = mode === "admin-inbox" ? window.parent : window;
        api(`/api/notifications/${n.notification_id}/read`,{method:"POST",keepalive:true})
          .catch(()=>{})
          .finally(()=>shell.dispatchEvent(new Event("signrest-inbox-updated")));
      }
      if (n.reference_id && n.type.startsWith("donation_")) {
        const url=mode==="admin-inbox"?`/admin-dashboard/donations.html?donation=${n.reference_id}`:
          n.has_voucher?`/api/donations/${n.reference_id}/voucher`:`/home?page=donation&donation=${n.reference_id}`;
        const a=link(n.has_voucher?"View voucher":n.type==="donation_awaiting_evidence"?"Add evidence":"View donation",url,!!n.has_voucher);
        a.addEventListener("click",mark);
        const actions=el("div",null,"giving-actions");
        actions.append(a);
        panel.append(actions);
      }
      if (n.reference_id && n.type.startsWith("contact_")) {
        const url = mode === "admin-inbox" ?
          `/admin-dashboard/feedback.html?kind=contact&feedback=${n.reference_id}` : "/home?page=contact";
        const a = link("Read message", url);
        a.addEventListener("click", mark);
        const actions = el("div", null, "giving-actions");
        actions.append(a);
        panel.append(actions);
      }
      if (n.reference_id && n.type.startsWith("feedback_")) {
        const url = mode === "admin-inbox" ? `/admin-dashboard/feedback.html?feedback=${n.reference_id}` :
          "/home?page=feedback";
        const a = link(n.type === "feedback_reply" ? "Open your feedback" : "Read and reply", url);
        a.addEventListener("click", mark);
        const actions = el("div", null, "giving-actions");
        actions.append(a);
        panel.append(actions);
      }
      head.addEventListener("click",()=>{
        const expanded=head.getAttribute("aria-expanded")==="true";
        head.setAttribute("aria-expanded",String(!expanded));
        panel.hidden=expanded;
        if (!expanded) mark();
      });
      line.append(head,panel);
      if (adminInbox) {
        const trash = el("button", null, "notice-delete");
        trash.type = "button";
        trash.title = "Delete notification";
        trash.setAttribute("aria-label", `Delete notification: ${n.title}`);
        trash.innerHTML = trashIcon;
        trash.disabled = markingNotices;
        trash.addEventListener("click", () => {
          inboxTools.confirmDeletion(`Delete “${n.title}”?`, "Delete", () => deleteOneNotice(n.notification_id));
        });
        line.append(trash);
      }
      list.append(line);
    }
    if (!rows.length) list.textContent = "You’re all caught up.";
  }
  async function load() {
    if (inbox) {
      const version = ++inboxRequest;
      const data = await api("/api/notifications");
      if (version !== inboxRequest || !root.isConnected) return;
      rows = data.notifications;
      clearTimeout(expiryTimer);
      if (data.refresh_after_ms != null) {
        expiryTimer = setTimeout(refreshInbox, data.refresh_after_ms);
      }
      notices();
    } else {
      const version = ++donationRequest;
      const data = await api(admin ? "/api/admin/donations" : "/api/donations");
      if (version !== donationRequest || !root.isConnected) return;
      account = data;
      rows = account.donations;
      if (!admin) renderTree(account.tree);
      donations();
    }
  }
  function resetDonationPage(changedDate) {
    donationPage = 0;
    donations(changedDate);
  }
  filter?.addEventListener("change", () => resetDonationPage());
  logPayment?.addEventListener("change", () => resetDonationPage());
  logFilters?.addEventListener("submit", event => event.preventDefault());
  logFilters?.addEventListener("reset", () => setTimeout(resetDonationPage, 0));
  logPrevious?.addEventListener("click", () => {
    donationPage--;
    donations();
  });
  logNext?.addEventListener("click", () => {
    donationPage++;
    donations();
  });
  syncDonationDates();
  donationFrom?.addEventListener("focus", () => syncDonationDates());
  donationTo?.addEventListener("focus", () => syncDonationDates());
  donationFrom?.addEventListener("change", () => resetDonationPage("from"));
  donationTo?.addEventListener("change", () => resetDonationPage("to"));
  clearDonationDates?.addEventListener("click", () => {
    donationFrom.value = donationTo.value = "";
    resetDonationPage();
    donationFrom.focus();
  });
  logFilters?.addEventListener("submit", event => event.preventDefault());
  logFilters?.addEventListener("reset", () => setTimeout(resetDonationPage, 0));
  logPayment?.addEventListener("change", () => resetDonationPage());
  logPrevious?.addEventListener("click", () => {
    donationPage--;
    donations();
  });
  logNext?.addEventListener("click", () => {
    donationPage++;
    donations();
  });
  // account_realtime.js announces a submitted or reviewed donation; reload the list
  // (never under an open dialog, which may hold a form the reader is filling in).
  function refreshDonations() {
    if (inbox || busy || savingSeed || !root.isConnected || dialog?.open) return;
    load().catch(()=>{});
  }
  window.addEventListener("signrest-donations-changed", refreshDonations);
  function refreshInbox() {
    if (!inbox || !root.isConnected || dialog?.open || document.hidden || (root.hasAttribute("popover") && !root.matches(":popover-open"))) return;
    load().catch(()=>{});
  }
  window.addEventListener("signrest-notification", refreshInbox);
  document.addEventListener("visibilitychange", refreshInbox);
  window.addEventListener("message", event => {
    if (event.origin !== location.origin || event.source !== window.parent) return;
    if (event.data && event.data.type === "signrest-admin-notification") refreshInbox();
    if (event.data && event.data.type === "signrest-admin-donation") refreshDonations();
  });
  async function init() {
    if (donor) { showView("cabinet"); showPayPanel("mmqr"); }
    try {
      await load();
      if (!root.isConnected) return;
      const url = new URL(location.href);
      const outcome = url.searchParams.get("stripe");
      const id = url.searchParams.get("donation");
      if (donor && outcome) {
        url.searchParams.delete("stripe");
        url.searchParams.delete("donation");
        history.replaceState(history.state, "", url);
        if (outcome === "success" && id && /^\d+$/.test(id)) {
          await detail(id, {checkout:true});
        } else if (outcome === "success") {
          sayPayment("Payment received. You can find your voucher in the donations log.");
        } else if (outcome === "cancelled") {
          say("Stripe checkout was cancelled. Nothing was charged.");
        } else if (outcome === "error") {
          say("The Stripe payment could not be confirmed yet. Check your donations log in a moment.");
        }
      } else if (!inbox && id && /^\d+$/.test(id)) {
        await detail(id);
      }
    } catch(err) {
      root.querySelector(".giving-tree")?.setAttribute("aria-busy","false");
      const target = donor ? feedback : list;
      target.replaceChildren(alertText(err.message),button("Retry",init));
    }
  }
  if (root.hasAttribute("popover")) {
    root.addEventListener("toggle", event => {
      if (event.newState === "open") {
        list.scrollTop = 0;
        list.textContent = "Loading notifications…";
        init();
      }
    });
  } else {
    init();
  }
})();
