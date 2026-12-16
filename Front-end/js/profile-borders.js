(function () {
  if (window.SignrestBorders) return;
  let savedEffect;
  let catalogRequest;

  function photo(raw) {
    const url = /^https:\/\/res\.cloudinary\.com\/[\w-]+\/image\/upload\/(?:v\d+\/)?signrest\/profiles\//.test(raw);
    return url ? raw.replace("/image/upload/", "/image/upload/c_limit,w_320,h_320,f_auto,q_auto/") : raw;
  }

  async function request(url, options) {
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not load profile borders.");
    return result;
  }

  function render(host, effect) {
    if (!host) return;
    host.querySelector(":scope > .avatar-border-layer")?.remove();
    host.classList.toggle("has-custom-border", Boolean(effect));
    if (!effect) return;
    const layer = document.createElement("span");
    layer.className = "avatar-border-layer";
    layer.setAttribute("aria-hidden", "true");
    effect.stickers.forEach((sticker, index) => {
      const image = document.createElement("img");
      image.alt = "";
      image.src = sticker.url;
      image.style.left = sticker.x + "%";
      image.style.top = sticker.y + "%";
      image.style.width = sticker.size + "%";
      image.style.rotate = (sticker.rotation || 0) + "deg";
      image.style.transform = "scale(" + (sticker.flip ? -1 : 1) + "," + (sticker.flip_y ? -1 : 1) + ")";
      image.style.setProperty("--twinkle-delay", (index % 6) * -0.19 + "s");
      layer.append(image);
    });
    host.append(layer);
  }

  function sync(effect) {
    savedEffect = effect;
    document.querySelectorAll("[data-saved-profile-border], #profileAvatarStage").forEach(host => render(host, effect));
  }

  function load(api = "", credentials = "same-origin") {
    if (!catalogRequest) {
      catalogRequest = request(api + "/api/profile/borders", { credentials }).then(data => {
        sync(data.items.find(effect => effect.effect_id === data.selected_id));
        return data;
      }).finally(() => { catalogRequest = undefined; });
    }
    return catalogRequest;
  }

  function mountPicker({ root, api, credentials, photo: currentPhoto, onSave }) {
    const dialog = root.querySelector("#profileBordersDialog");
    const preview = root.querySelector("#profileBorderPreview");
    const previewPhoto = preview.querySelector(".profile-photo");
    const options = root.querySelector("#profileBorderOptions");
    const status = root.querySelector("#profileBordersStatus");
    const save = root.querySelector("#saveProfileBorder");
    const pager = dialog.querySelector(".profile-border-pagination");
    const previous = root.querySelector("#profileBordersPrevious");
    const next = root.querySelector("#profileBordersNext");
    const pageLabel = root.querySelector("#profileBordersPage");
    const pageSize = 6;
    let catalog;
    let effects;
    let chosen;
    let page = 0;
    let opening = 0;
    const close = dialog.querySelector(".profile-border-close");
    dialog.addEventListener("cancel", event => { if (close.disabled) event.preventDefault(); });

    function updatePagination() {
      const pageCount = Math.ceil(effects.length / pageSize);
      pager.hidden = pageCount <= 1;
      pageLabel.textContent = pager.hidden ? "" : "Page " + (page + 1) + " of " + pageCount;
      previous.disabled = close.disabled || page === 0;
      next.disabled = close.disabled || page + 1 >= pageCount;
    }

    function paintOptions() {
      const start = page * pageSize;
      options.replaceChildren(...effects.slice(start, start + pageSize).map(effect => {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-pressed", String((effect?.effect_id ?? null) === chosen));
        if (effect) {
          const image = document.createElement("img");
          image.src = effect.preview_url;
          image.alt = "";
          button.append(image);
        } else {
          const mark = document.createElement("span");
          mark.className = "profile-border-default-mark";
          mark.setAttribute("aria-hidden", "true");
          for (let i = 0; i < 5; i++) {
            const star = document.createElement("i");
            star.textContent = "\u2726";
            mark.append(star);
          }
          button.append(mark);
        }
        const label = document.createElement("span");
        label.className = "profile-border-name";
        label.textContent = effect?.name || "Default sparkles";
        button.title = label.textContent;
        button.append(label);
        button.onclick = () => {
          chosen = effect?.effect_id ?? null;
          for (const option of options.children) option.setAttribute("aria-pressed", String(option === button));
          render(preview, effect);
          save.disabled = catalog.selected_id === chosen;
          status.textContent = "";
        };
        return button;
      }));
      updatePagination();
    }

    previous.onclick = () => {
      page--;
      paintOptions();
      if (previous.disabled) next.focus();
    };
    next.onclick = () => {
      page++;
      paintOptions();
      if (next.disabled) previous.focus();
    };

    previewPhoto.onerror = () => {
      if (!previewPhoto.src.endsWith("/mr-peach-still.png")) previewPhoto.src = "/assets/images/mr-peach-still.png";
    };
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      const outside = event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom;
      if (outside) dialog.close();
    });
    root.querySelector("#openProfileBordersBtn").onclick = async () => {
      previewPhoto.src = currentPhoto();
      render(preview, savedEffect);
      dialog.showModal();
      const active = ++opening;
      pager.hidden = true;
      options.setAttribute("aria-busy", "true");
      options.replaceChildren(...Array.from({ length: pageSize }, () => {
        const placeholder = document.createElement("div");
        placeholder.className = "profile-border-skeleton";
        placeholder.setAttribute("aria-hidden", "true");
        return placeholder;
      }));
      status.textContent = "";
      save.disabled = true;
      try {
        const result = await load(api, credentials);
        if (!dialog.open || opening !== active) return;
        catalog = result;
        effects = [null, ...catalog.items];
        chosen = catalog.selected_id;
        const selectedIndex = effects.findIndex(effect => (effect?.effect_id ?? null) === chosen);
        page = Math.floor(Math.max(0, selectedIndex) / pageSize);
        render(preview, effects[selectedIndex]);
        paintOptions();
        status.textContent = "";
      } catch (error) {
        if (opening === active) {
          options.replaceChildren();
          status.textContent = error.message;
        }
      } finally {
        if (opening === active) options.removeAttribute("aria-busy");
      }
    };

    save.onclick = async () => {
      const active = opening;
      save.disabled = true;
      close.disabled = true;
      updatePagination();
      for (const option of options.children) option.disabled = true;
      try {
        await request(api + "/api/profile/borders/selection", {
          method: "PUT", credentials, headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ effect_id: chosen })
        });
        catalog.selected_id = chosen;
        sync(catalog.items.find(effect => effect.effect_id === chosen));
        if (dialog.open && opening === active) {
          dialog.close();
          onSave?.();
        }
      } catch (error) {
        if (opening === active) {
          status.textContent = error.message;
          save.disabled = false;
        }
      } finally {
        close.disabled = false;
        if (opening === active) {
          updatePagination();
          for (const option of options.children) option.disabled = false;
        }
      }
    };
    render(root.querySelector("#profileAvatarStage"), savedEffect);
    load(api, credentials).catch(() => {});
  }

  window.SignrestBorders = { photo, request, render, load, mountPicker, refresh: () => sync(savedEffect) };
})();
