/* Position an uploaded sprite around its actual click point before upload. */
(function () {
  "use strict";

  const clamp = value => Math.max(0, Math.min(1, value));

  window.alignSignrestCursor = async function (dialog, file, size) {
    const stage = dialog.querySelector(".cs-align-stage");
    const artwork = stage.querySelector(".cs-align-art");
    const zoom = dialog.querySelector("#csAlignScale");
    const scaleLabel = dialog.querySelector('output[for="csAlignScale"]');
    const url = URL.createObjectURL(file);
    const listeners = new AbortController();
    const {signal} = listeners;
    let x = .5;
    let y = .5;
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
        artwork.style.width = initialWidth * scale() + "px";
        artwork.style.height = initialHeight * scale() + "px";
        artwork.style.translate = `${-x * 100}% ${-y * 100}%`;
        scaleLabel.textContent = zoom.value + "%";
        zoom.setAttribute("aria-valuetext", zoom.value + " percent");
      }

      function moveArtwork(dx, dy, startX = x, startY = y) {
        x = clamp(startX - dx / (initialWidth * scale()));
        y = clamp(startY - dy / (initialHeight * scale()));
        render();
      }

      function reset() {
        x = y = .5;
        zoom.value = 100;
        render();
      }

      zoom.addEventListener("input", render, {signal});
      dialog.querySelector("[data-align-reset]").addEventListener("click", reset, {signal});
      dialog.querySelector("[data-align-cancel]").addEventListener("click", () => dialog.close(), {signal});
      dialog.querySelector("[data-align-confirm]").addEventListener("click", () => dialog.close("add"), {signal});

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
          const box = artwork.getBoundingClientRect();
          if (event.clientX >= box.left && event.clientX <= box.right &&
              event.clientY >= box.top && event.clientY <= box.bottom) {
            x = clamp((event.clientX - box.left) / box.width);
            y = clamp((event.clientY - box.top) / box.height);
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
      dialog.returnValue = "";
      dialog.showModal();
      stage.focus();
      await new Promise(resolve => dialog.addEventListener("close", resolve, {once: true, signal}));
      return dialog.returnValue === "add" ? {x, y, scale: scale()} : null;
    } finally {
      listeners.abort();
      artwork.removeAttribute("src");
      URL.revokeObjectURL(url);
    }
  };
})();
