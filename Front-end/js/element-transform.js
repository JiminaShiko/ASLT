(function () {
  function localVector(x, y, degrees) {
    const radians = degrees * Math.PI / 180;
    const cosine = Math.cos(radians);
    const sine = Math.sin(radians);
    return {x: x * cosine - y * sine, y: x * sine + y * cosine};
  }

  const normalize = degrees => Math.round((degrees % 360 + 540) % 360 - 180);
  const mirror = (horizontal, vertical) => (horizontal ? "-1" : "1") + (vertical ? " -1" : " 1");

  function addHandles(frame, getState, update, signal) {
    const handles = document.createElement("span");
    handles.className = "element-handles";
    for (const [name, x, y] of [["top left",-1,-1], ["top right",1,-1], ["bottom left",-1,1], ["bottom right",1,1]]) {
      addHandle("Resize from " + name, "resize", x, y);
    }
    addHandle("Rotate artwork", "rotate", 0, 1);
    frame.append(handles);
    return handles;

    function addHandle(label, type, xSign, ySign) {
      const handle = document.createElement("button");
      handle.type = "button";
      handle.className = "element-handle element-handle-" + type;
      handle.setAttribute("aria-label", label);
      handle.title = label;
      if (type === "rotate") handle.textContent = "\u21bb";
      else {
        handle.style.setProperty("--handle-x", xSign < 0 ? "0%" : "100%");
        handle.style.setProperty("--handle-y", ySign < 0 ? "0%" : "100%");
        handle.style.cursor = xSign === ySign ? "nwse-resize" : "nesw-resize";
      }
      handles.append(handle);

      let drag;
      handle.addEventListener("pointerdown", event => {
        if (!event.isPrimary || event.button !== 0) return;
        event.stopPropagation();
        const target = handles.parentElement;
        const box = target.getBoundingClientRect();
        const state = getState();
        const pivot = state.pivot || {x: box.left + box.width / 2, y: box.top + box.height / 2};
        drag = {...state, pivot, x: event.clientX, y: event.clientY, width: target.offsetWidth, height: target.offsetHeight};
        drag.angle = Math.atan2(drag.y - pivot.y, drag.x - pivot.x);
        handle.setPointerCapture(event.pointerId);
      }, {signal});
      handle.addEventListener("pointermove", event => {
        if (!drag || !handle.hasPointerCapture(event.pointerId)) return;
        if (type === "rotate") {
          const angle = Math.atan2(event.clientY - drag.pivot.y, event.clientX - drag.pivot.x);
          update(type, normalize(drag.rotation + (angle - drag.angle) * 180 / Math.PI));
          return;
        }
        const delta = localVector(event.clientX - drag.x, event.clientY - drag.y, -drag.rotation);
        const projection = delta.x * xSign * drag.width + delta.y * ySign * drag.height;
        const ratio = 1 + 2 * projection / (drag.width ** 2 + drag.height ** 2);
        update(type, Math.round(drag.size * ratio));
      }, {signal});
      handle.addEventListener("lostpointercapture", () => { drag = null; }, {signal});
      handle.addEventListener("keydown", event => {
        const direction = {ArrowLeft:-1, ArrowDown:-1, ArrowRight:1, ArrowUp:1}[event.key];
        if (!direction) return;
        event.preventDefault();
        event.stopPropagation();
        const state = getState();
        if (type === "rotate") update(type, normalize(state.rotation + direction * (event.shiftKey ? 15 : 5)));
        else update(type, state.size + direction * (event.shiftKey ? 5 : 1));
      }, {signal});
    }
  }

  window.SignrestElementTransform = {localVector, normalize, mirror, addHandles};
})();
