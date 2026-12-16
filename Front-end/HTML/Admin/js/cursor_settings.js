(() => {
  const byId = (id) => document.getElementById(id);
  const effectsUrl = "/api/admin/cursor-effects";
  const coverUrl = "/api/admin/profile-cover-video";
  const types = { trail: "Trail", click: "Click burst", both: "Trail and click burst", pointer: "Cursor arrow" };
  const addEffect = byId("add-effect");
  const changeCover = byId("change-cover");
  const search = byId("search");
  const filters = document.querySelectorAll(".effect-filter");
  const effectList = byId("effect-list");
  const effectPager = byId("effect-pagination");
  const effectPageInfo = byId("effect-page-info");
  const effectPagePrev = byId("effect-page-prev");
  const effectPageNext = byId("effect-page-next");
  const EFFECT_PAGE_SIZE = 9;
  const effectsMessage = byId("effects-message");
  const coverMessage = byId("cover-message");
  const effectDialog = byId("effect-dialog");
  const effectStatusDialog = byId("effect-status-dialog");
  const deleteDialog = byId("delete-dialog");
  const coverDialog = byId("cover-dialog");
  const effectForm = byId("effect-form");
  const coverForm = byId("cover-form");
  const effectFile = byId("effect-file");
  const effectType = byId("effect-type");
  const adjustPointer = byId("adjust-effect-pointer");
  const alignmentDialog = byId("csAlignDialog");
  const coverFile = byId("cover-file");
  const effectPreview = byId("effect-preview");
  const coverPreview = byId("cover-preview");
  const draftCoverPreview = byId("draft-cover-preview");
  const coverHistory = byId("cover-history");
  const coverHistoryList = byId("cover-history-list");
  const savedCoverDialog = byId("saved-cover-dialog");
  const savedCoverPreview = byId("saved-cover-preview");
  document.querySelectorAll(".settings-dialog:not(.cs-align-dialog), .profile-border-editor:not(.cs-align-dialog)").forEach((dialog) => {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      const outside = event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom;
      if (outside) dialog.close();
    });
  });
  const coverDateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
  const draftUrls = new Map();
  let effects = [];
  let statusFilter = "";
  let effectPage = 1;
  let catalogLoaded = false;
  let editingEffect = null;
  let draftAlignment = null;
  let effectStatusChange = null;
  let deletingEffect = null;
  let hasCustomCover = false;
  let selectedCoverId;

  let lastSelfChange = 0;

  async function request(path, method = "GET", body) {
    // A change made here already reloads the catalog; skip the echo of our own event.
    if (method !== "GET") lastSelfChange = Date.now();
    const response = await fetch(path, {
      method,
      body,
      cache: "no-store",
      headers: { "X-Signrest-Request": "admin" }
    });
    const result = await response.json().catch(() => ({}));
    if (response.status === 401) {
      window.top.location.assign("/login");
      throw new Error("Your session has ended. Please sign in again.");
    }
    if (!response.ok) {
      throw new Error(result.message || result.error || `The request failed (HTTP ${response.status}).`);
    }
    return result;
  }

  function message(element, text = "", isError = false) {
    element.textContent = text;
    element.classList.toggle("error", isError);
  }

  function effectTile(effect) {
      const tile = byId("effect-template").content.firstElementChild.cloneNode(true);
      const image = tile.querySelector("img");
      const fallback = tile.querySelector(".effect-art-fallback");
      const showFallback = () => {
        image.hidden = true;
        fallback.hidden = false;
      };
      if (effect.effect_path) {
        image.addEventListener("error", showFallback, { once: true });
        image.src = effect.effect_path;
        image.hidden = false;
      } else {
        showFallback();
      }
      tile.querySelector("h3").textContent = effect.effect_name;
      tile.querySelector(".effect-type").textContent = types[effect.effect_type];
      const status = tile.querySelector(".effect-status");
      const active = effect.status === "active";
      status.textContent = active ? "Active" : "Inactive";
      status.classList.toggle("active", active);
      const edit = tile.querySelector(".edit-effect");
      edit.setAttribute("aria-label", `Edit ${effect.effect_name}`);
      edit.addEventListener("click", () => openEffect(effect));
      const statusAction = tile.querySelector(".effect-status-action");
      const actionLabel = active ? "Inactivate" : "Activate";
      statusAction.textContent = actionLabel;
      statusAction.setAttribute("aria-label", `${actionLabel} ${effect.effect_name}`);
      statusAction.addEventListener("click", () => {
        effectStatusChange = { id: effect.effect_id, action: actionLabel.toLowerCase() };
        byId("effect-status-title").textContent = `${actionLabel} cursor effect?`;
        byId("effect-status-description").textContent = active
          ? `“${effect.effect_name}” will be removed from the cursor options and cleared from users’ selections.`
          : `“${effect.effect_name}” will be available for users to select again.`;
        const submit = byId("effect-status-submit");
        submit.textContent = `${actionLabel} effect`;
        submit.classList.toggle("danger", active);
        submit.classList.toggle("primary", !active);
        effectStatusDialog.showModal();
      });
      const remove = tile.querySelector(".delete-effect");
      remove.setAttribute("aria-label", `Delete ${effect.effect_name}`);
      remove.addEventListener("click", () => {
        deletingEffect = effect;
        byId("delete-description").textContent =
          `“${effect.effect_name}” will be deleted from the catalog and cleared from users’ selections.`;
        deleteDialog.showModal();
      });
      const defaultAction = tile.querySelector(".effect-default-action");
      defaultAction.hidden = !active;
      defaultAction.disabled = Boolean(effect.is_default);
      if (effect.is_default) defaultAction.textContent = "New-user default";
      else defaultAction.setAttribute("aria-label", `Set ${effect.effect_name} as the default for new accounts`);
      defaultAction.addEventListener("click", () => setDefaultEffect(effect));
    return tile;
  }

  async function setDefaultEffect(effect) {
    if (!Object.hasOwn(effect, "is_default")) {
      message(effectsMessage, "Restart the backend with the updated code to set the default for new accounts.", true);
      return;
    }
    effectList.inert = true;
    message(effectsMessage, "Updating the default for new accounts…");
    try {
      const result = await request(`${effectsUrl}/${effect.effect_id}/default`, "PUT");
      if (result.effect_id !== effect.effect_id) {
        throw new Error("The server did not confirm the new default. Reload the page and try again.");
      }
      await loadEffects(`“${effect.effect_name}” is now the default for new accounts.`);
      if (catalogLoaded) search.focus();
    } catch (error) {
      message(effectsMessage, error.message, true);
      effectList.inert = false;
    }
  }

  function renderEffectPager(pages, total) {
    effectPager.hidden = total <= EFFECT_PAGE_SIZE;
    if (effectPager.hidden) { effectPageInfo.textContent = ""; return; }
    effectPageInfo.textContent = `Page ${effectPage} of ${pages}`;
    effectPagePrev.disabled = effectPage <= 1;
    effectPageNext.disabled = effectPage >= pages;
    effectPagePrev.onclick = () => { effectPage -= 1; renderEffects(); };
    effectPageNext.onclick = () => { effectPage += 1; renderEffects(); };
  }

  function renderEffects() {
    const term = search.value.trim().toLowerCase();
    const matches = effects.filter((effect) =>
      (!statusFilter || statusFilter === effect.status) &&
      effect.effect_name.toLowerCase().includes(term)
    );
    const pages = Math.max(1, Math.ceil(matches.length / EFFECT_PAGE_SIZE));
    effectPage = Math.min(Math.max(1, effectPage), pages);
    const start = (effectPage - 1) * EFFECT_PAGE_SIZE;
    effectList.replaceChildren(...matches.slice(start, start + EFFECT_PAGE_SIZE).map(effectTile));
    renderEffectPager(pages, matches.length);
    return matches.length;
  }

  function filterEffects() {
    if (!catalogLoaded) return;
    message(effectsMessage, renderEffects() ? "" : "No matching cursor effects.");
    effectList.scrollTop = 0;
  }

  async function loadEffects(successMessage) {
    const retry = byId("retry-effects");
    if (retry) retry.hidden = true;
    catalogLoaded = false;
    addEffect.disabled = true;
    effectList.inert = true;
    message(effectsMessage, successMessage || "Loading cursor effects…");
    try {
      const result = await request(effectsUrl);
      effects = result.items;
      const count = renderEffects();
      catalogLoaded = true;
      addEffect.disabled = false;
      effectList.inert = false;
      const empty = effects.length ? "No matching cursor effects." : "No cursor effects have been added yet.";
      message(effectsMessage, [successMessage, count ? "" : empty].filter(Boolean).join(" "));
    } catch (error) {
      effectList.replaceChildren();
      effectPager.hidden = true;
      message(effectsMessage, [successMessage, error.message].filter(Boolean).join(" "), true);
      if (retry) retry.hidden = false;
    }
  }

  function openEffect(effect = null) {
    editingEffect = effect;
    draftAlignment = null;
    effectForm.reset();
    byId("effect-dialog-title").textContent = effect ? "Edit cursor effect" : "Add cursor effect";
    byId("effect-name").value = effect?.effect_name || "";
    effectType.value = effect?.effect_type || "both";
    effectFile.required = !effect;
    byId("effect-file-label").textContent = effect ? "Replace sticker image (optional)" : "Sticker image";
    previewFile(effectFile, effectPreview, effect?.effect_path);
    updateAdjustButton();
    effectDialog.showModal();
  }

  function showCover(cover) {
    hasCustomCover = cover.is_custom;
    coverPreview.src = cover.url;
    coverPreview.hidden = false;
    byId("cover-state").textContent = hasCustomCover ? "Published cover" : "Default cover";
    changeCover.textContent = hasCustomCover ? "Replace cover video" : "Upload cover video";
  }

  function showCoverHistory(history) {
    coverHistoryList.replaceChildren(...history.map((video) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = video.name;
      item.append(name);
      if (video.uploaded_at) {
        const date = document.createElement("time");
        date.dateTime = video.uploaded_at;
        date.textContent = coverDateFormat.format(new Date(video.uploaded_at));
        item.append(date);
      }
      const preview = document.createElement("button");
      preview.type = "button";
      preview.className = "settings-button";
      preview.textContent = "Preview & reuse";
      preview.setAttribute("aria-label", `Preview and reuse ${video.name}`);
      preview.addEventListener("click", () => {
        selectedCoverId = video.id;
        byId("saved-cover-name").textContent = video.name;
        savedCoverPreview.src = video.url;
        savedCoverDialog.showModal();
      });
      item.append(preview);
      return item;
    }));
    coverHistory.hidden = !history.length;
  }

  async function loadCover(successMessage = "") {
    const retry = byId("retry-cover");
    if (retry) retry.hidden = true;
    changeCover.disabled = true;
    coverHistory.inert = true;
    message(coverMessage, successMessage);
    byId("cover-state").textContent = "Loading the current cover…";
    try {
      const cover = await request(coverUrl);
      showCover(cover);
      if (!Array.isArray(cover.history)) {
        showCoverHistory([]);
        message(coverMessage, "Cover history is unavailable. Restart or redeploy the updated backend, then retry.", true);
        if (retry) retry.hidden = false;
        return;
      }
      showCoverHistory(cover.history);
      coverHistory.inert = false;
      changeCover.disabled = false;
    } catch (error) {
      byId("cover-state").textContent = "";
      message(coverMessage, [successMessage, error.message].filter(Boolean).join(" "), true);
      if (retry) retry.hidden = false;
    }
  }

  function previewFile(input, preview, fallback) {
    const oldUrl = draftUrls.get(preview);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    draftUrls.delete(preview);
    const file = input.files[0];
    let url = fallback;
    if (file) {
      url = URL.createObjectURL(file);
      draftUrls.set(preview, url);
    }
    if (url) preview.src = url;
    else preview.removeAttribute("src");
    preview.hidden = !url;
    if (preview instanceof HTMLVideoElement) preview.load();
  }

  function handleForm(form, save, onSaved) {
    const dialog = form.closest("dialog");
    const status = form.querySelector("[role=alert]");
    const buttons = Array.from(form.querySelectorAll("button"));
    let pending = false;
    form.querySelector(".cancel").addEventListener("click", () => dialog.close());
    dialog.addEventListener("cancel", (event) => {
      if (pending) event.preventDefault();
    });
    dialog.addEventListener("close", () => message(status));
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (pending) return;
      const data = new FormData(form);
      pending = true;
      form.setAttribute("aria-busy", "true");
      buttons.forEach((button) => { button.disabled = true; });
      message(status, "Saving…");
      try {
        const result = await save(data);
        if (result === false) {
          message(status);
          return;
        }
        dialog.close();
        onSaved(result);
      } catch (error) {
        message(status, error.message, true);
      } finally {
        pending = false;
        form.removeAttribute("aria-busy");
        buttons.forEach((button) => { button.disabled = false; });
      }
    });
  }

  function updateAdjustButton() {
    adjustPointer.hidden = effectType.value !== "pointer" || !(effectFile.files[0] || editingEffect?.effect_path);
  }

  function alignPointer(file) {
    const source = file || editingEffect?.effect_path;
    const initial = draftAlignment || (!file && editingEffect?.effect_type === "pointer" &&
      (editingEffect.pointer_alignment || {x: 0, y: 0, scale: 1})) || null;
    return window.alignSignrestCursor(alignmentDialog, source, 26, initial);
  }

  effectFile.addEventListener("change", () => {
    draftAlignment = null;
    previewFile(effectFile, effectPreview, editingEffect?.effect_path);
    updateAdjustButton();
  });
  effectType.addEventListener("change", updateAdjustButton);
  adjustPointer.addEventListener("click", async () => {
    const file = effectFile.files[0];
    const effect = editingEffect;
    const submit = effectForm.querySelector('[type="submit"]');
    adjustPointer.disabled = submit.disabled = true;
    try {
      const alignment = await alignPointer(file);
      if (alignment && effectDialog.open && editingEffect === effect && effectFile.files[0] === file) {
        draftAlignment = alignment;
        message(effectForm.querySelector("[role=alert]"), "Alignment ready. Save the effect to apply it.");
      }
    } catch (error) {
      message(effectForm.querySelector("[role=alert]"), error.message, true);
    } finally {
      adjustPointer.disabled = submit.disabled = false;
    }
  });
  coverFile.addEventListener("change", () => previewFile(coverFile, draftCoverPreview));
  effectDialog.addEventListener("close", () => {
    effectForm.reset();
    previewFile(effectFile, effectPreview);
  });
  coverDialog.addEventListener("close", () => {
    coverForm.reset();
    previewFile(coverFile, draftCoverPreview);
  });
  savedCoverDialog.addEventListener("close", () => {
    savedCoverPreview.removeAttribute("src");
    savedCoverPreview.load();
  });
  coverPreview.addEventListener("error", () => {
    message(coverMessage, "The current video preview could not be played.", true);
  });
  addEffect.addEventListener("click", () => openEffect());
  changeCover.addEventListener("click", () => {
    byId("cover-dialog-title").textContent = hasCustomCover ? "Replace profile cover video" : "Upload profile cover video";
    coverDialog.showModal();
  });
  search.addEventListener("input", () => { effectPage = 1; filterEffects(); });
  filters.forEach((filter) => {
    filter.addEventListener("click", () => {
      statusFilter = filter.dataset.status;
      effectPage = 1;
      filters.forEach((button) => button.setAttribute("aria-pressed", String(button === filter)));
      filterEffects();
    });
  });
  byId("retry-effects")?.addEventListener("click", () => loadEffects());
  byId("retry-cover")?.addEventListener("click", () => loadCover());

  handleForm(effectForm, async (data) => {
    if (data.get("effect_type") === "pointer") {
      const file = data.get("sticker");
      const needsAlignment = file.size > 0 || editingEffect?.effect_type !== "pointer";
      if (!draftAlignment && needsAlignment) {
        draftAlignment = await alignPointer(file.size ? file : null);
        if (!draftAlignment) return false;
      }
      if (draftAlignment) data.set("pointer_alignment", JSON.stringify(draftAlignment));
    }
    return editingEffect
      ? request(effectsUrl + "/" + editingEffect.effect_id, "PATCH", data)
      : request(effectsUrl, "POST", data);
  }, () => loadEffects(editingEffect ? "Effect updated." : "Effect added."));
  handleForm(byId("effect-status-form"),
    () => request(`${effectsUrl}/${effectStatusChange.id}/${effectStatusChange.action}`, "POST"),
    ({ status }) => {
      search.focus();
      return loadEffects(status === "active" ? "Effect activated." : "Effect inactivated.");
    });
  handleForm(byId("delete-form"),
    () => request(`${effectsUrl}/${deletingEffect.effect_id}`, "DELETE"),
    () => {
      search.focus();
      return loadEffects("Effect deleted.");
    });
  handleForm(coverForm, (data) => request(coverUrl, "PUT", data),
    () => loadCover("Profile cover video published."));
  handleForm(byId("saved-cover-form"),
    () => request(`${coverUrl}/history/${selectedCoverId}/publish`, "POST"),
    async () => {
      await loadCover("Saved cover video published.");
      (changeCover.disabled ? byId("retry-cover") : changeCover)?.focus();
    });

  // Another administrator editing the catalog reaches this open page too, unless a
  // dialog is being filled in or this page is the one that just saved the change.
  function liveRefresh() {
    if (Date.now() - lastSelfChange < 3000) return;
    if (effectDialog.open || effectStatusDialog.open || deleteDialog.open || coverDialog.open) return;
    loadEffects();
    loadCover();
  }
  window.addEventListener("message", (event) => {
    if (event.origin !== location.origin) return;
    const data = event.data || {};
    if (data.type === "signrest-admin-cursor") liveRefresh();
  });
  window.addEventListener("signrest-cursor-changed", liveRefresh);

  window.adminPageReady = Promise.all([loadEffects(), loadCover()]);
})();
