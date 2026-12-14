/* Signrest frog cursor.
   The landing page's two-frame frog follows the pointer, switches pose over
   links/buttons, and hops on click. This shared copy puts that same cursor on
   every page (landing, auth, user dashboard, admin dashboard and admin pages). */
(function () {
  "use strict";

  if (window.__signrestFrogCursorInstalled) return;
  window.__signrestFrogCursorInstalled = true;

  var STORAGE_KEY = "signrestFrogPointer";
  const PREFERENCE_KEY = "signrest.cursor-pointer";
  var SPRITE_SRC = "/assets/images/cute-frog-and-mushroom-pack.png";
  var ACTION_SELECTOR = "a,button,[role='button'],input,select,textarea,summary,label";
  /* The frog runs over the whole page, modals included. Only a page that
     marks a part with data-native-cursor gets the normal pointer back. */
  var NATIVE_SELECTOR = "[data-native-cursor]";

  function install() {
    if (!window.matchMedia || !matchMedia("(hover:hover) and (pointer:fine)").matches) return;
    if (document.getElementById("signrestFrogPointer")) return;

    const adminFrame = document.getElementById("adminPageFrame");
    const insideAdminFrame = window.frameElement?.id === "adminPageFrame";
    // The shell and its iframe share session storage but use different viewport coordinates.
    const rememberPosition = !adminFrame && !insideAdminFrame;
    const hideAdminCursorEvent = "signrest-admin-cursor-hide";

    var pointer = document.createElement("canvas");
    pointer.id = "signrestFrogPointer";
    pointer.className = "frog-cursor";
    pointer.width = 327;
    pointer.height = 304;
    pointer.setAttribute("aria-hidden", "true");
    const customPointer = document.createElement("img");
    customPointer.className = "frog-cursor frog-cursor-custom";
    customPointer.alt = "";
    customPointer.draggable = false;
    document.body.append(pointer, customPointer);

    var ctx = pointer.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = true;

    var sprite = new Image();
    var spriteReady = false;
    var currentFrog = -1;
    var clickTimer = null;
    var overAction = false;
    var clicking = false;
    var lastX = null;
    var lastY = null;
    var root = document.documentElement;
    const defaultPreference = {effect: null, enabled: true, size: 22};
    let preference = readPreference();
    let preferenceReady = Boolean(preference);
    let preferenceRevision = 0;
    let preview = null;
    let active = defaultPreference;

    function selectPreference(target) {
      active = preview?.area.isConnected && target && preview.area.contains(target) ? preview : (preference || defaultPreference);
      const path = active.enabled && active.effect?.effect_path;
      if (path && customPointer.getAttribute("src") !== path) customPointer.src = path;
      pointer.style.width = active.size + "px";
      const {x: hotspotX = 0, y: hotspotY = 0, scale = 1, flip = false, flip_y: flipY = false, rotation = 0} = active.effect?.pointer_alignment || {};
      const width = customPointer.naturalWidth;
      const height = customPointer.naturalHeight;
      const longestSide = Math.max(1, width, height);
      customPointer.style.width = active.size * scale * width / longestSide + "px";
      customPointer.style.height = active.size * scale * height / longestSide + "px";
      customPointer.style.setProperty("--hotspot-x", hotspotX * 100 + "%");
      customPointer.style.setProperty("--hotspot-y", hotspotY * 100 + "%");
      customPointer.style.rotate = rotation + "deg";
      customPointer.style.setProperty("--flip-x", flip ? "-1" : "1");
      customPointer.style.setProperty("--flip-y", flipY ? "-1" : "1");
      customPointer.style.setProperty("--flip-offset-x", (flip ? 100 - 200 * hotspotX : 0) + "%");
      customPointer.style.setProperty("--flip-offset-y", (flipY ? 100 - 200 * hotspotY : 0) + "%");
    }

    function refreshPreference() {
      if (lastX === null) selectPreference(null);
      else showAt(lastX, lastY);
    }

    function pointerPreference(effect, enabled, size) {
      return {effect, enabled: enabled !== false, size: Math.max(16, Math.min(56, Number(size) || 26))};
    }

    function readPreference() {
      try {
        const cached = JSON.parse(localStorage.getItem(PREFERENCE_KEY));
        if (!cached || typeof cached.enabled !== "boolean") return null;
        return pointerPreference(cached.effect, cached.enabled, cached.size);
      } catch {
        return null;
      }
    }

    function clearPreference() {
      preference = defaultPreference;
      preferenceReady = true;
      preferenceRevision++;
      try { localStorage.removeItem(PREFERENCE_KEY); } catch { /* storage unavailable */ }
      refreshPreference();
    }

    window.setSignrestPointerEffect = (effect, enabled, size) => {
      preference = pointerPreference(effect, enabled, size);
      preferenceReady = true;
      preferenceRevision++;
      try { localStorage.setItem(PREFERENCE_KEY, JSON.stringify(preference)); } catch { /* storage unavailable */ }
      refreshPreference();
    };
    window.clearSignrestPointerEffect = clearPreference;

    async function syncSavedPreference() {
      const revision = preferenceRevision;
      try {
        const response = await fetch("/api/cursor-pointer", {cache: "no-store"});
        if (response.status === 401 || response.status === 404) {
          if (revision === preferenceRevision) clearPreference();
          return;
        }
        if (!response.ok) return;
        const data = await response.json();
        if (revision === preferenceRevision) {
          window.setSignrestPointerEffect(data.pointer_effect, data.pointer_effect_enabled, data.pointer_effect_size);
        }
      } catch {
        // A temporary connection failure can use the most recent local selection.
      } finally {
        if (!preferenceReady) {
          preferenceReady = true;
          refreshPreference();
        }
      }
    }

    window.setSignrestPointerPreview = (area, effect, enabled, size) => {
      preview = area ? {...pointerPreference(effect, enabled, size), area} : null;
      refreshPreference();
    };
    customPointer.addEventListener("load", refreshPreference);
    customPointer.addEventListener("error", refreshPreference);

    function drawFrog(index) {
      if (!sprite.complete || !sprite.naturalWidth || currentFrog === index) return;
      var half = Math.floor(sprite.naturalWidth / 2);
      var height = sprite.naturalHeight;
      var source = document.createElement("canvas");
      source.width = half;
      source.height = height;
      var sourceCtx = source.getContext("2d", { willReadFrequently: true });
      sourceCtx.imageSmoothingEnabled = true;
      sourceCtx.drawImage(sprite, index * half, 0, half, height, 0, 0, half, height);

      /* Trim the transparent padding so the frog sits right at the pointer. */
      var pixels = sourceCtx.getImageData(0, 0, half, height).data;
      var minX = half, minY = height, maxX = -1, maxY = -1;
      for (var y = 0; y < height; y++) {
        for (var x = 0; x < half; x++) {
          if (pixels[(y * half + x) * 4 + 3] > 8) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX) return;
      pointer.width = maxX - minX + 1;
      pointer.height = maxY - minY + 1;
      ctx.imageSmoothingEnabled = true;
      ctx.clearRect(0, 0, pointer.width, pointer.height);
      ctx.drawImage(source, minX, minY, pointer.width, pointer.height, 0, 0, pointer.width, pointer.height);
      currentFrog = index;
    }

    function updateFrog() {
      drawFrog(overAction || clicking ? 1 : 0);
      customPointer.classList.toggle("frog-cursor-pressed", clicking);
    }

    /* A real <dialog> is drawn in the browser's top layer, above every page
       element, so the frog would hide behind it. Move the frog inside the open
       dialog instead, where it paints above the dialog's own content. */
    function topDialogAt(target) {
      var dialog = target?.closest("dialog[open]");
      if (dialog) return dialog;
      var open = document.querySelectorAll("dialog[open]");
      return open.length ? open[open.length - 1] : null;
    }

    /* Hide the artwork and give the normal cursor back, without losing the
       last known position, so the frog comes back on the next move. */
    function showNativeCursor() {
      pointer.classList.remove("is-visible");
      customPointer.classList.remove("is-visible");
      root.classList.remove("frog-cursor-ready");
      root.classList.add("frog-cursor-native");
    }

    function clearNativeCursor() {
      root.classList.remove("frog-cursor-native");
    }

    /* After a dialog opens or closes, move the frog to the right layer and put
       it back under the pointer, so the person does not have to move the mouse
       to see the cursor again. */
    function syncDialogLayer() {
      if (lastX === null || lastY === null) return;
      showAt(lastX, lastY);
    }

    function showAt(x, y) {
      const target = document.elementFromPoint(x, y);
      if (!target || target.closest(NATIVE_SELECTOR)) {
        showNativeCursor();
        return;
      }
      selectPreference(target);
      const customPath = active.effect?.effect_path;
      const customReady = Boolean(customPath && customPointer.complete && customPointer.naturalWidth);
      const showCustom = active.enabled && customReady;
      const showFrog = active.enabled && !customPath && spriteReady && (preferenceReady || active === preview);
      // An open notification popover paints above everything in the page body.
      const popover = target?.closest(".notification-card[popover]");
      const openPopover = popover?.showPopover && popover.matches(":popover-open") ? popover : null;
      const layer = topDialogAt(target) || openPopover || document.body;
      if (pointer.parentElement !== layer) layer.append(pointer, customPointer);
      for (const art of [pointer, customPointer]) {
        art.style.left = x + "px";
        art.style.top = y + "px";
      }
      pointer.classList.toggle("is-visible", showFrog);
      customPointer.classList.toggle("is-visible", showCustom);
      root.classList.toggle("frog-cursor-ready", showFrog || showCustom);
      if (showFrog || showCustom) clearNativeCursor();
    }

    function savePosition(x, y) {
      try { sessionStorage.setItem(STORAGE_KEY, x + "," + y); } catch (err) { /* private mode */ }
    }

    function restorePointer() {
      if (!rememberPosition) return;
      try {
        var saved = sessionStorage.getItem(STORAGE_KEY);
        if (!saved) return;
        var parts = saved.split(",");
        var x = Number(parts[0]);
        var y = Number(parts[1]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        if (x < 0 || x > innerWidth || y < 0 || y > innerHeight) return;
        lastX = x;
        lastY = y;
        showAt(x, y);
      } catch (err) { /* ignore */ }
    }

    function hideFrog(clearSaved) {
      pointer.classList.remove("is-visible");
      customPointer.classList.remove("is-visible");
      lastX = lastY = null;
      overAction = false;
      clicking = false;
      root.classList.remove("frog-cursor-ready");
      if (clearSaved && rememberPosition) {
        try { sessionStorage.removeItem(STORAGE_KEY); } catch (err) { /* ignore */ }
      }
    }

    sprite.onload = function () {
      spriteReady = true;
      currentFrog = -1;
      updateFrog();
      if (lastX !== null) showAt(lastX, lastY);
      else restorePointer();
    };
    sprite.src = SPRITE_SRC;

    addEventListener("focus", restorePointer);
    addEventListener("pageshow", event => {
      restorePointer();
      if (event.persisted) syncSavedPreference();
    });
    addEventListener("storage", event => {
      if (event.key !== PREFERENCE_KEY) return;
      preference = readPreference() || defaultPreference;
      preferenceReady = true;
      preferenceRevision++;
      refreshPreference();
    });

    if (!rememberPosition) {
      addEventListener(hideAdminCursorEvent, () => hideFrog(false));
    }

    addEventListener("pointermove", function (event) {
      if (event.pointerType && event.pointerType !== "mouse") return;
      if (adminFrame && event.target === adminFrame) {
        hideFrog(false);
        return;
      }
      if (!rememberPosition && lastX === null) {
        const otherWindow = insideAdminFrame ? window.parent : adminFrame.contentDocument?.defaultView;
        otherWindow?.dispatchEvent(new Event(hideAdminCursorEvent));
      }
      lastX = event.clientX;
      lastY = event.clientY;
      if (rememberPosition) savePosition(lastX, lastY);
      showAt(lastX, lastY);
    }, { passive: true });

    document.addEventListener("pointerover", function (event) {
      if (event.target.closest && event.target.closest(ACTION_SELECTOR)) {
        overAction = true;
        updateFrog();
      }
      if (event.target.closest && event.target.closest(NATIVE_SELECTOR) && lastX !== null && lastY !== null) {
        showNativeCursor();
      }
    });

    document.addEventListener("pointerout", function (event) {
      if (event.pointerType === "mouse" && !event.relatedTarget) {
        hideFrog(true);
        updateFrog();
        return;
      }
      var from = event.target.closest && event.target.closest(ACTION_SELECTOR);
      var to = event.relatedTarget && event.relatedTarget.closest && event.relatedTarget.closest(ACTION_SELECTOR);
      if (from && !to) {
        overAction = false;
        updateFrog();
      }
    });

    document.addEventListener("pointerdown", function (event) {
      if (event.pointerType && event.pointerType !== "mouse") return;
      clicking = true;
      updateFrog();
      clearTimeout(clickTimer);
      clickTimer = setTimeout(function () {
        clicking = false;
        updateFrog();
      }, 500);
    });

    document.addEventListener("mouseleave", function () { hideFrog(true); });
    document.addEventListener("toggle", event => {
      if (event.target.matches?.(".notification-card[popover]") && lastX !== null) showAt(lastX, lastY);
    }, true);
    addEventListener("blur", function () { hideFrog(false); });
    addEventListener("resize", syncDialogLayer);

    if (window.MutationObserver) {
      new MutationObserver(syncDialogLayer).observe(document.body, {
        subtree: true,
        attributes: true,
        attributeFilter: ["open"]
      });
    }
    syncDialogLayer();
    refreshPreference();
    restorePointer();
    syncSavedPreference();
  }

  if (document.body) install();
  else document.addEventListener("DOMContentLoaded", install, { once: true });
})();
