(function () {
  const byId = id => document.getElementById(id);
  const endpoint = "/api/admin/profile-borders";
  const api = (path = "", options = {}) => window.SignrestBorders.request(endpoint + path, {
    ...options,
    headers: { "X-Signrest-Request": "admin", ...options.headers }
  });
  const form = byId("profile-border-form");
  const dialog = byId("profile-border-editor");
  const stage = byId("profile-border-editor-stage");
  const title = byId("profile-border-editor-title");
  const name = byId("profile-border-name");
  const previewFile = byId("profile-border-preview-file");
  const previewImage = byId("profile-border-card-preview");
  const stickerFiles = byId("profile-border-sticker-files");
  const addStickers = byId("add-profile-stickers");
  const libraryTiles = byId("profile-sticker-tiles");
  const libraryStatus = byId("profile-sticker-status");
  const controls = byId("profile-sticker-controls");
  const size = byId("profile-sticker-size");
  const flipMenu = byId("profile-sticker-flip");
  const flipButtons = [...flipMenu.querySelectorAll("[data-flip-axis]")];
  const {mirror, addHandles} = window.SignrestElementTransform;
  const remove = byId("remove-profile-sticker");
  const cancel = byId("cancel-profile-border");
  const save = byId("publish-profile-border");
  const message = byId("profile-border-editor-message");
  const catalog = byId("profile-border-catalog");
  const catalogStatus = byId("profile-border-catalog-status");
  let effectId;
  let preview;
  let stickers = [];
  let selected;
  let busy = false;
  const library = new Map();

  function validateImage(file) {
    if (!/\.(png|jpe?g|webp|gif)$/i.test(file.name) || file.size > 25 * 1024 * 1024) {
      throw new Error("Choose PNG, JPG, WebP, or GIF images up to 25 MB each.");
    }
  }

  function release(asset) {
    if (asset?.local) URL.revokeObjectURL(asset.local);
  }

  function choose(sticker) {
    selected = sticker;
    controls.hidden = !sticker;
    if (sticker) {
      size.value = sticker.size;
      sticker.frame.append(handles);
      for (const button of flipButtons) {
        button.setAttribute("aria-pressed", String(Boolean(sticker[button.dataset.flipAxis === "x" ? "flip" : "flip_y"])));
      }
    } else {
      handles.remove();
      flipMenu.open = false;
    }
    stickers.forEach(item => item.frame.classList.toggle("is-selected", item === sticker));
    stickers.forEach(item => item.button.setAttribute("aria-pressed", String(item === sticker)));
  }

  function place(sticker) {
    Object.assign(sticker.frame.style, {
      left: sticker.x + "%", top: sticker.y + "%", width: sticker.size + "%", rotate: (sticker.rotation || 0) + "deg"
    });
    sticker.button.firstElementChild.style.scale = mirror(sticker.flip, sticker.flip_y);
  }

  const clamp = value => Math.max(0, Math.min(100, value));

  function addSticker(sticker) {
    const frame = document.createElement("div");
    frame.className = "profile-editor-sticker-frame";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "profile-editor-sticker";
    button.setAttribute("aria-label", sticker.name || "Sticker " + (stickers.length + 1));
    const img = document.createElement("img");
    img.src = sticker.url;
    img.alt = "";
    button.append(img);
    sticker.button = button;
    sticker.frame = frame;
    frame.append(button);
    stickers.push(sticker);
    stage.append(frame);
    place(sticker);

    let drag;
    button.onclick = () => { if (!busy) choose(sticker); };
    button.onpointerdown = event => {
      if (busy || event.button !== 0) return;
      const box = stage.getBoundingClientRect();
      drag = { x: event.clientX, y: event.clientY, left: sticker.x, top: sticker.y, box };
      choose(sticker);
      button.setPointerCapture(event.pointerId);
    };
    button.onpointermove = event => {
      if (!drag || !button.hasPointerCapture(event.pointerId)) return;
      sticker.x = clamp(drag.left + (event.clientX - drag.x) / drag.box.width * 100);
      sticker.y = clamp(drag.top + (event.clientY - drag.y) / drag.box.height * 100);
      place(sticker);
    };
    button.onlostpointercapture = () => { drag = undefined; };
    button.onkeydown = event => {
      const offset = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (!offset || busy) return;
      event.preventDefault();
      choose(sticker);
      sticker.x = clamp(sticker.x + offset[0]);
      sticker.y = clamp(sticker.y + offset[1]);
      place(sticker);
    };
  }

  function openEditor(effect) {
    if (busy || dialog.open) return;
    effectId = effect?.effect_id;
    title.textContent = effect ? "Edit profile border" : "Add profile border";
    form.reset();
    name.value = effect?.name || "";
    preview = effect ? { url: effect.preview_url } : undefined;
    previewImage.hidden = !preview;
    if (preview) previewImage.src = preview.url;
    for (const sticker of effect?.stickers || []) addSticker({ ...sticker });
    choose(undefined);
    message.textContent = "";
    dialog.showModal();
    loadLibrary();
  }

  async function loadCatalog() {
    try {
      const { items } = await api();
      catalog.replaceChildren(...items.map(effect => {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "settings-button";
        const image = document.createElement("img");
        image.src = effect.preview_url;
        image.alt = "";
        button.append(image, document.createTextNode(effect.name));
        button.onclick = () => openEditor(effect);
        item.append(button);
        return item;
      }));
      catalogStatus.textContent = items.length ? "" : "No custom borders yet.";
    } catch (error) {
      catalogStatus.textContent = error.message;
    }
  }

  byId("add-profile-border").onclick = () => openEditor();
  cancel.onclick = () => dialog.close();
  dialog.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
  dialog.addEventListener("close", () => {
    release(preview);
    preview = undefined;
    previewImage.removeAttribute("src");
    for (const sticker of stickers) sticker.frame.remove();
    stickers = [];
  });

  previewFile.onchange = () => {
    const file = previewFile.files[0];
    if (!file) return;
    try {
      validateImage(file);
      const asset = { file, local: URL.createObjectURL(file) };
      release(preview);
      preview = asset;
      previewImage.src = asset.local;
      previewImage.hidden = false;
      message.textContent = "";
    } catch (error) {
      message.textContent = error.message;
    }
    previewFile.value = "";
  };

  function renderLibrary() {
    libraryTiles.replaceChildren(...Array.from(library.values(), asset => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "profile-sticker-tile";
      button.title = asset.name;
      button.setAttribute("aria-label", "Place " + asset.name);
      button.disabled = busy;
      const image = document.createElement("img");
      image.src = asset.url;
      image.loading = "lazy";
      image.alt = "";
      button.append(image);
      button.onclick = () => {
        if (busy) return;
        if (stickers.length >= 16) {
          message.textContent = "A border can have up to 16 stickers.";
          return;
        }
        const offset = (stickers.length % 5) * 8;
        addSticker({ ...asset, x: 24 + offset, y: 20, size: 20 });
        choose(stickers.at(-1));
        selected.button.focus();
        message.textContent = "";
      };
      return button;
    }));
  }

  async function loadLibrary() {
    libraryStatus.textContent = "Loading stickers...";
    try {
      const { items } = await api("/stickers");
      for (const asset of items) library.set(asset.url, asset);
      renderLibrary();
      if (!busy) libraryStatus.textContent = "";
    } catch (error) {
      if (!busy) libraryStatus.textContent = error.message;
    }
  }

  addStickers.onclick = () => stickerFiles.click();
  stickerFiles.onchange = async () => {
    const files = Array.from(stickerFiles.files);
    stickerFiles.value = "";
    if (!files.length || busy) return;
    busy = true;
    addStickers.disabled = cancel.disabled = save.disabled = true;
    renderLibrary();
    libraryStatus.textContent = "Uploading stickers...";
    const failures = [];
    let uploaded = 0;
    try {
      for (const file of files) {
        try {
          validateImage(file);
          const body = new FormData();
          body.set("image", file);
          const asset = await api("/stickers", { method: "POST", body });
          library.set(asset.url, asset);
          uploaded++;
        } catch (error) {
          failures.push(file.name + ": " + error.message);
        }
      }
      const summary = uploaded ? uploaded + (uploaded === 1 ? " sticker added. " : " stickers added. ") : "";
      libraryStatus.textContent = summary + failures.join(" ");
    } finally {
      busy = false;
      addStickers.disabled = cancel.disabled = save.disabled = false;
      renderLibrary();
    }
  };

  const handles = addHandles(stage, () => ({rotation: selected.rotation || 0, size: selected.size}), (type, value) => {
    if (busy || !selected) return;
    if (type === "rotate") selected.rotation = value;
    else {
      size.value = Math.min(42, Math.max(8, value));
      selected.size = size.valueAsNumber;
    }
    place(selected);
  });
  handles.remove();

  for (const button of flipButtons) {
    button.addEventListener("click", () => {
      if (busy || !selected) return;
      const field = button.dataset.flipAxis === "x" ? "flip" : "flip_y";
      selected[field] = !selected[field];
      button.setAttribute("aria-pressed", String(selected[field]));
      place(selected);
    });
  }

  size.oninput = () => {
    selected.size = Number(size.value);
    place(selected);
  };
  remove.onclick = () => {
    selected.frame.remove();
    stickers = stickers.filter(sticker => sticker !== selected);
    choose(undefined);
  };

  async function upload(asset) {
    if (!asset.url) {
      const body = new FormData();
      body.set("image", asset.file);
      const result = await api("/assets", { method: "POST", body });
      asset.url = result.url;
    }
    return asset.url;
  }

  form.onsubmit = async event => {
    event.preventDefault();
    if (busy) return;
    if (!name.value.trim() || !preview || !stickers.length) {
      message.textContent = "Enter a name, choose a preview image, and add at least one sticker.";
      return;
    }
    const inputs = Array.from(form.elements);
    busy = true;
    inputs.forEach(input => { input.disabled = true; });
    message.textContent = "Saving border\u2026";
    try {
      const previewUrl = await upload(preview);
      const placements = stickers.map(({url, x, y, size, flip = false, flip_y = false, rotation = 0}) =>
        ({url, x, y, size, flip, flip_y, rotation}));
      await api(effectId ? "/" + effectId : "", {
        method: effectId ? "PUT" : "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.value.trim(), preview_url: previewUrl, stickers: placements })
      });
      dialog.close();
      loadCatalog();
    } catch (error) {
      message.textContent = error.message;
    } finally {
      busy = false;
      inputs.forEach(input => { input.disabled = false; });
      renderLibrary();
    }
  };
  loadCatalog();
})();
