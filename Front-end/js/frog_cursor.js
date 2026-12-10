/* Signrest frog cursor.
   The landing page's two-frame frog follows the pointer, switches pose over
   links/buttons, and hops on click. This shared copy puts that same cursor on
   every page (landing, auth, user dashboard, admin dashboard and admin pages). */
(function () {
  "use strict";

  if (window.__signrestFrogCursorInstalled) return;
  window.__signrestFrogCursorInstalled = true;

  var STORAGE_KEY = "signrestFrogPointer";
  var SPRITE_SRC = "/assets/images/cute-frog-and-mushroom-pack.png";
  var ACTION_SELECTOR = "a,button,[role='button'],input,select,textarea,summary,label";

  function install() {
    if (!window.matchMedia || !matchMedia("(hover:hover) and (pointer:fine)").matches) return;
    if (document.getElementById("signrestFrogPointer")) return;

    var pointer = document.createElement("canvas");
    pointer.id = "signrestFrogPointer";
    pointer.className = "frog-cursor";
    pointer.width = 327;
    pointer.height = 304;
    pointer.setAttribute("aria-hidden", "true");
    document.body.appendChild(pointer);

    var ctx = pointer.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = true;

    var sprite = new Image();
    var spriteReady = false;
    var currentFrog = -1;
    var clickTimer = null;
    var overAction = false;
    var clicking = false;
    var paused = false;
    var lastX = null;
    var lastY = null;
    var root = document.documentElement;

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
    }

    function dialogIsOpen() {
      return !!document.querySelector("dialog[open]");
    }

    function syncPause() {
      var wasPaused = paused;
      paused = dialogIsOpen();
      root.classList.toggle("frog-cursor-paused", paused);
      if (paused) {
        pointer.classList.remove("is-visible");
      } else if (wasPaused && lastX !== null && lastY !== null) {
        /* Put the frog back as soon as a dialog closes, without making the
           person move the mouse to find their cursor again. */
        showAt(lastX, lastY);
      }
    }

    function showAt(x, y) {
      if (paused) return;
      pointer.style.left = x + "px";
      pointer.style.top = y + "px";
      pointer.classList.add("is-visible");
      if (spriteReady) root.classList.add("frog-cursor-ready");
    }

    function savePosition(x, y) {
      try { sessionStorage.setItem(STORAGE_KEY, x + "," + y); } catch (err) { /* private mode */ }
    }

    function restorePointer() {
      try {
        var saved = sessionStorage.getItem(STORAGE_KEY);
        if (!saved) return;
        var parts = saved.split(",");
        var x = Number(parts[0]);
        var y = Number(parts[1]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        if (x < 0 || x > innerWidth || y < 0 || y > innerHeight) return;
        showAt(x, y);
      } catch (err) { /* ignore */ }
    }

    function hideFrog(clearSaved) {
      pointer.classList.remove("is-visible");
      overAction = false;
      clicking = false;
      root.classList.remove("frog-cursor-ready");
      if (clearSaved) {
        try { sessionStorage.removeItem(STORAGE_KEY); } catch (err) { /* ignore */ }
      }
    }

    sprite.onload = function () {
      spriteReady = true;
      currentFrog = -1;
      updateFrog();
      if (pointer.classList.contains("is-visible")) root.classList.add("frog-cursor-ready");
      restorePointer();
    };
    sprite.src = SPRITE_SRC;

    addEventListener("focus", restorePointer);
    addEventListener("pageshow", restorePointer);

    addEventListener("pointermove", function (event) {
      if (event.pointerType && event.pointerType !== "mouse") return;
      lastX = event.clientX;
      lastY = event.clientY;
      savePosition(lastX, lastY);
      if (paused) return;
      showAt(lastX, lastY);
    }, { passive: true });

    document.addEventListener("pointerover", function (event) {
      if (event.target.closest && event.target.closest(ACTION_SELECTOR)) {
        overAction = true;
        updateFrog();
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
      if (paused) return;
      clicking = true;
      updateFrog();
      clearTimeout(clickTimer);
      clickTimer = setTimeout(function () {
        clicking = false;
        updateFrog();
      }, 500);
    });

    document.addEventListener("mouseleave", function () { hideFrog(true); });
    addEventListener("blur", function () { hideFrog(true); });
    addEventListener("resize", syncPause);

    /* Native <dialog> elements live in the browser's top layer, above any
       z-index. Pause the custom cursor while one is open so the normal cursor
       (and text/not-allowed cursors) stays usable over the dialog. */
    if (window.MutationObserver) {
      new MutationObserver(syncPause).observe(root, {
        subtree: true,
        attributes: true,
        attributeFilter: ["open"]
      });
    }
    syncPause();
  }

  if (document.body) install();
  else document.addEventListener("DOMContentLoaded", install, { once: true });
})();
