/* Position an uploaded sprite around its actual click point before upload. */
(function () {
  "use strict";

  const clamp = value => Math.max(0, Math.min(1, value));

  window.alignSignrestCursor = async function (dialog, source, size, initial = null) {
    const stage = dialog.querySelector(".cs-align-stage");
    const frame = stage.querySelector(".cs-align-frame");
    const artwork = frame.querySelector(".cs-align-art");
    const zoom = dialog.querySelector("#csAlignScale");
    const scaleLabel = dialog.querySelector('output[for="csAlignScale"]');
    const flipMenu = dialog.querySelector(".element-flips");
    const flipX = flipMenu.querySelector('[data-flip-axis="x"]');
    const flipY = flipMenu.querySelector('[data-flip-axis="y"]');
    const {addHandles, localVector, mirror} = window.SignrestElementTransform;
    const local = source instanceof Blob;
    const url = local ? URL.createObjectURL(source) : source;
    const listeners = new AbortController();
    const {signal} = listeners;
    let x = .5;
    let y = .5;
    let flip = false;
    let flipYEnabled = false;
    let rotation = 0;
    let handles;
    let drag;

    try {
      artwork.src = url;
      try {
        await artwork.decode();
      } catch {
        throw new Error("This image could not be opened. Choose a PNG, WebP, or GIF.");
      }
      if (!dialog.isConnected) return null;

      const longestSide = Math.max(artwork.naturalWidth, artwork.naturalHeight);
      const displaySide = size * 4;
      const initialWidth = displaySide * artwork.naturalWidth / longestSide;
      const initialHeight = displaySide * artwork.naturalHeight / longestSide;
      const scale = () => zoom.valueAsNumber / 100;

      function render() {
        frame.style.width = initialWidth * scale() + "px";
        frame.style.height = initialHeight * scale() + "px";
        frame.style.translate = (-x * 100) + "% " + (-y * 100) + "%";
        frame.style.transformOrigin = (x * 100) + "% " + (y * 100) + "%";
        frame.style.rotate = rotation + "deg";
        artwork.style.scale = mirror(flip, flipYEnabled);
        flipX.setAttribute("aria-pressed", String(flip));
        flipY.setAttribute("aria-pressed", String(flipYEnabled));
        scaleLabel.textContent = zoom.value + "%";
        zoom.setAttribute("aria-valuetext", zoom.value + " percent");
      }

      function moveArtwork(dx, dy, startX = x, startY = y) {
        const delta = localVector(dx, dy, -rotation);
        x = clamp(startX - delta.x / frame.offsetWidth);
        y = clamp(startY - delta.y / frame.offsetHeight);
        render();
      }

      function reset() {
        x = y = .5;
        zoom.value = 100;
        flip = flipYEnabled = false;
        rotation = 0;
        render();
      }

      zoom.addEventListener("input", render, {signal});
      flipX.addEventListener("click", () => {
        flip = !flip;
        x = 1 - x;
        render();
      }, {signal});
      flipY.addEventListener("click", () => {
        flipYEnabled = !flipYEnabled;
        y = 1 - y;
        render();
      }, {signal});
      const hotspot = stage.querySelector(".cs-align-crosshair");
      handles = addHandles(frame, () => {
        const box = hotspot.getBoundingClientRect();
        return {rotation, size: zoom.valueAsNumber, pivot: {x: box.left + box.width / 2, y: box.top + box.height / 2}};
      }, (type, value) => {
        if (type === "rotate") rotation = value;
        else zoom.value = Math.min(400, Math.max(50, value));
        render();
      }, signal);
      dialog.querySelector("[data-align-reset]").addEventListener("click", reset, {signal});

      stage.addEventListener("pointerdown", event => {
        if (!event.isPrimary || event.button !== 0) return;
        drag = {id: event.pointerId, dataX: x, dataY: y, left: event.clientX, top: event.clientY, moved: false};
        stage.setPointerCapture(event.pointerId);
      }, {signal});

      stage.addEventListener("pointermove", event => {
        if (drag?.id !== event.pointerId) return;
        const dx = event.clientX - drag.left;
        const dy = event.clientY - drag.top;
        if (!drag.moved && Math.hypot(dx, dy) < 4) return;
        drag.moved = true;
        moveArtwork(dx, dy, drag.dataX, drag.dataY);
      }, {signal});

      stage.addEventListener("pointerup", event => {
        if (drag?.id !== event.pointerId) return;
        if (!drag.moved) {
          const box = hotspot.getBoundingClientRect();
          const delta = localVector(event.clientX - box.left - box.width / 2,
            event.clientY - box.top - box.height / 2, -rotation);
          const nextX = x + delta.x / frame.offsetWidth;
          const nextY = y + delta.y / frame.offsetHeight;
          if (nextX >= 0 && nextX <= 1 && nextY >= 0 && nextY <= 1) {
            x = nextX;
            y = nextY;
            render();
          }
        }
        drag = null;
      }, {signal});

      stage.addEventListener("lostpointercapture", () => { drag = null; }, {signal});
      stage.addEventListener("keydown", event => {
        const direction = {
          ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]
        }[event.key];
        if (!direction) return;
        event.preventDefault();
        const step = event.shiftKey ? 12 : 3;
        moveArtwork(direction[0] * step, direction[1] * step);
      }, {signal});

      reset();
      if (initial) {
        ({x, y, flip = false} = initial);
        flipYEnabled = initial.flip_y || false;
        rotation = initial.rotation || 0;
        zoom.value = initial.scale * 100;
        render();
      }
      flipMenu.open = false;
      dialog.returnValue = "";
      return await new Promise(resolve => {
        function finish(confirmed) {
          dialog.close();
          resolve(confirmed ? {x, y, scale: scale(), flip, flip_y: flipYEnabled, rotation} : null);
        }
        dialog.querySelector("[data-align-cancel]").addEventListener("click", () => finish(false), {signal});
        dialog.querySelector("[data-align-confirm]").addEventListener("click", () => finish(true), {signal});
        dialog.addEventListener("click", event => {
          if (event.target !== dialog) return;
          const box = dialog.getBoundingClientRect();
          const outside = event.clientX < box.left || event.clientX > box.right ||
            event.clientY < box.top || event.clientY > box.bottom;
          if (outside) finish(false);
        }, {signal});
        dialog.addEventListener("cancel", event => {
          event.preventDefault();
          finish(false);
        }, {signal});
        dialog.addEventListener("close", () => {
          if (!dialog.open) resolve(null);
        }, {signal});
        dialog.showModal();
        stage.focus();
      });
    } finally {
      listeners.abort();
      handles?.remove();
      artwork.removeAttribute("src");
      if (local) URL.revokeObjectURL(url);
    }
  };
})();
