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

  function mountPicker({ root, api, credentials, photo: currentPhoto }) {
    const dialog = root.querySelector("#profileBordersDialog");
    const preview = root.querySelector("#profileBorderPreview");
    const previewPhoto = preview.querySelector(".profile-photo");
    const options = root.querySelector("#profileBorderOptions");
    const status = root.querySelector("#profileBordersStatus");
    const save = root.querySelector("#saveProfileBorder");
    let catalog;
    let chosen;
    let opening = 0;
    const close = dialog.querySelector(".profile-border-close");
    dialog.addEventListener("cancel", event => { if (close.disabled) event.preventDefault(); });

    function paintOptions() {
      const effects = [null, ...catalog.items];
      options.replaceChildren(...effects.map(effect => {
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
        button.append(document.createTextNode(effect?.name || "Default sparkles"));
        button.onclick = () => {
          chosen = effect?.effect_id ?? null;
          for (const option of options.children) option.setAttribute("aria-pressed", String(option === button));
          render(preview, effect);
          save.disabled = catalog.selected_id === chosen;
          status.textContent = "";
        };
        return button;
      }));
      render(preview, effects.find(effect => (effect?.effect_id ?? null) === chosen));
    }

    previewPhoto.onerror = () => {
      if (!previewPhoto.src.endsWith("/mr-peach-still.png")) previewPhoto.src = "/assets/images/mr-peach-still.png";
    };
    root.querySelector("#openProfileBordersBtn").onclick = async () => {
      previewPhoto.src = currentPhoto();
      render(preview, savedEffect);
      dialog.showModal();
      const active = ++opening;
      options.replaceChildren();
      status.textContent = "Loading borders\u2026";
      save.disabled = true;
      try {
        catalog = await load(api, credentials);
        if (!dialog.open || opening !== active) return;
        chosen = catalog.selected_id;
        paintOptions();
        status.textContent = "";
      } catch (error) {
        if (opening === active) status.textContent = error.message;
      }
    };

    save.onclick = async () => {
      const active = opening;
      save.disabled = true;
      close.disabled = true;
      for (const option of options.children) option.disabled = true;
      try {
        await request(api + "/api/profile/borders/selection", {
          method: "PUT", credentials, headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ effect_id: chosen })
        });
        catalog.selected_id = chosen;
        sync(catalog.items.find(effect => effect.effect_id === chosen));
        if (dialog.open && opening === active) status.textContent = "Border saved.";
      } catch (error) {
        if (opening === active) {
          status.textContent = error.message;
          save.disabled = false;
        }
      } finally {
        close.disabled = false;
        if (opening === active) for (const option of options.children) option.disabled = false;
      }
    };
    render(root.querySelector("#profileAvatarStage"), savedEffect);
    load(api, credentials).catch(() => {});
  }

  window.SignrestBorders = { photo, request, render, load, mountPicker, refresh: () => sync(savedEffect) };
})();
