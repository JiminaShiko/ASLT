/* Donation tree: draws the 10 growth stages, or the supplied frame art when it exists. */
(function () {
  "use strict";
  var STAGES = 10;
  // Root centers and lower tips as percentages of the exported sprite canvases.
  // Day and night share these anchors so the artwork stays planted on a theme change.
  const ROOT_ANCHORS = {
    oak: [[49.7, 61.5], [49.8, 76.8], [52, 77.9], [51.1, 77.8], [51.1, 77.8], [50.8, 78.3],
      [50.9, 90.4], [51.4, 91.5], [51.4, 91.5], [51.4, 91.5], [51.4, 91.5]],
    "japanese-maple": [[49.7, 91], [48.6, 91.2], [48.7, 92.2], [48.3, 89.6], [50.2, 90.7], [47.9, 91.4],
      [48.4, 90], [47.3, 92.9], [47.3, 93.2], [47.4, 93.8], [48.3, 96]],
    "christmas-fir": [[47.5, 92], [49.1, 92], [49.5, 92], [49.8, 92], [49.4, 92], [47.9, 92],
      [47.4, 92], [47.4, 92], [47.2, 92], [47.7, 92], [47.9, 92]],
    willow: [[49, 92], [48.9, 92], [49.6, 92], [48.6, 92], [49.8, 91.8], [50.3, 91.8],
      [47.9, 91.8], [47, 91.8], [46.1, 91.8], [46.1, 91.8], [46.7, 91.6]],
    "blue-hydrangea": [[49.1, 92], [47.1, 91.8], [49.3, 92], [49.9, 91.8], [49.5, 91.8], [50.3, 91.8],
      [50.5, 91.8], [49.5, 91.8], [50.2, 91.8], [50.6, 91.8], [50.1, 91.8]],
    "pink-hydrangea": [[49.1, 91.8], [48.7, 91.8], [49.9, 92], [50.4, 92], [48.2, 91.8], [50.7, 91.8],
      [50.4, 92], [50.3, 91.8], [49.8, 92], [49.9, 92], [49.8, 92]]
  };
  const SQUARE_PLANT_TYPES = new Set(["willow", "blue-hydrangea", "pink-hydrangea"]);
  /* Leaf clusters, in growth order; stage N shows the first N of them. */
  var LEAVES = [
    [100, 196, 24], [80, 180, 21], [121, 176, 22], [99, 158, 23],
    [74, 146, 19], [126, 142, 20], [100, 124, 21], [82, 110, 17],
    [120, 106, 18], [101, 88, 19]
  ];
  var SHADES = ["#8fae5f", "#a9c47e", "#7c9b4d"];

  /* The theme lives on <html data-theme>, with a body.dark-mode fallback. */
  function isDark() {
    var root = document.documentElement;
    var theme = root.getAttribute("data-theme");
    if (theme === "dark" || theme === "light") return theme === "dark";
    if (document.body && document.body.classList.contains("dark-mode")) return true;
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function framePath(stage, dark, type) {
    const newPlant = SQUARE_PLANT_TYPES.has(type);
    const hasSpeciesFolder = newPlant || type === "japanese-maple" || type === "christmas-fir";
    const folder = "/assets/images/tree/" + (hasSpeciesFolder ? `${type}/` : "");
    const suffix = dark ? "_night" : "";
    return folder + "tree_stage_" + stage + suffix + (newPlant ? ".webp" : ".png");
  }

  /* Newest stage first: a missing picture falls back within the same species. */
  function sources(stage, dark, type) {
    if (stage === 0) return [framePath(0, dark, type)];
    var list = [];
    for (var s = stage; s >= 1; s -= 1) list.push(framePath(s, dark, type));
    return list;
  }

  function setFrameSource(image, path, type) {
    const stage = Number(path.match(/tree_stage_(\d+)/)[1]);
    const anchors = ROOT_ANCHORS[type] || ROOT_ANCHORS.oak;
    const [x, y] = anchors[stage];
    image.style.setProperty("--tree-root-x", `${x}%`);
    image.style.setProperty("--tree-root-y", `${y}%`);
    image.src = path;
  }

  function leaves(stage) {
    var markup = "";
    for (var index = 0; index < LEAVES.length; index += 1) {
      if (index >= stage) break;
      var leaf = LEAVES[index];
      markup += '<circle cx="' + leaf[0] + '" cy="' + leaf[1] + '" r="' + leaf[2]
        + '" fill="' + SHADES[index % SHADES.length] + '"/>';
    }
    return markup;
  }

  function markup(stage) {
    var grow = (0.34 + stage * 0.066).toFixed(3);
    return '<svg viewBox="0 0 200 250" role="img" aria-label="Donation tree at stage ' + stage + ' of ' + STAGES + '">'
      + '<ellipse cx="100" cy="233" rx="56" ry="7" fill="#38502b" opacity=".18"/>'
      + '<g transform="translate(100 233) scale(' + grow + ') translate(-100 -233)">'
      + '<path d="M96 233c3-30 1-58-2-84-2-16-6-30-12-44 9 12 14 25 17 40 1-20 0-38-4-56 6 17 9 35 9 56 3-14 8-27 16-40-6 16-9 31-10 47-2 27-3 54 0 81z" fill="#6a5b41"/>'
      + '<path d="M99 168c-9-10-22-16-36-19-8-2-15-6-21-12 8 5 16 7 24 8-5-6-8-12-10-19 5 9 11 15 18 19 10 5 19 12 25 23z" fill="#6a5b41"/>'
      + '<path d="M101 152c7-11 18-19 31-23 8-3 14-8 19-15-5 8-12 13-19 16 6-1 13-4 20-8-7 6-15 10-23 12-13 5-22 12-28 18z" fill="#6a5b41"/>'
      + leaves(stage)
      + "</g></svg>";
  }

  const groveRequests = new WeakMap();

  async function paintGrove(container, stage) {
    const locked = container.classList.contains("locked-preview");
    const paths = sources(stage, isDark(), container.dataset.treeType);
    const key = paths[0] + ":" + stage + ":" + locked;
    const request = {key};
    if (groveRequests.get(container)?.key === key) return;
    groveRequests.set(container, request);
    container.setAttribute("aria-busy", "true");
    let next;
    for (const path of paths) {
      const image = new Image();
      image.alt = "";
      image.className = "giving-tree-frame";
      setFrameSource(image, path, container.dataset.treeType);
      try {
        await image.decode();
        next = image;
      } catch { /* Try the preceding stage artwork. */ }
      if (groveRequests.get(container) !== request) return;
      if (next) break;
    }
    if (!next) {
      next = document.createElement("span");
      next.className = "tree-svg-holder";
      next.innerHTML = markup(stage);
    }
    next.toggleAttribute("data-blurred", locked);
    const old = container.querySelector("[data-tree-frame]");
    next.setAttribute("data-tree-frame", "");
    if (old) old.removeAttribute("data-tree-frame");
    container.append(next);
    container.setAttribute("aria-busy", "false");
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      old?.remove();
      return;
    }
    const timing = {duration: 220, easing: "ease-out"};
    next.animate([{opacity: 0}, {opacity: 1}], timing);
    if (old) {
      const fade = old.animate([{opacity: getComputedStyle(old).opacity}, {opacity: 0}], timing);
      fade.onfinish = () => old.remove();
    }
  }

  function paint(container) {
    var stage = Math.max(0, Math.min(STAGES, parseInt(container.dataset.stage, 10) || 0));
    container.dataset.stage = String(stage);
    if (container.classList.contains("giving-tree")) {
      paintGrove(container, stage);
      return;
    }

    var holder = container.querySelector("[data-tree-svg]");
    if (!holder) {
      holder = document.createElement("span");
      holder.className = "tree-svg-holder";
      holder.setAttribute("data-tree-svg", "");
      container.insertBefore(holder, container.firstChild);
    }
    holder.innerHTML = markup(stage);
    holder.hidden = false;

    var frame = container.querySelector("[data-tree-frame]");
    if (!frame) return;
    var list = sources(stage, isDark(), container.dataset.treeType);
    if (container.dataset.frame === list[0] && !frame.hidden) {
      holder.hidden = true;
      return;
    }
    frame.hidden = true;
    container.setAttribute("aria-busy","true");
    var attempt = 0;
    frame.onload = function () {
      container.setAttribute("aria-busy","false");
      frame.hidden = false;
      holder.hidden = true;
      container.dataset.frame = frame.getAttribute("src");
    };
    frame.onerror = function () {
      attempt += 1;
      if (attempt < list.length) setFrameSource(frame, list[attempt], container.dataset.treeType);
      else {
        frame.hidden = true;
        holder.hidden = false;
        container.setAttribute("aria-busy","false");
        delete container.dataset.frame;
      }
    };
    setFrameSource(frame, list[0], container.dataset.treeType);
  }

  function render(container, stage, type) {
    if (!container) return;
    if (type) container.dataset.treeType = type;
    container.dataset.stage = String(Math.max(0, Math.min(STAGES, parseInt(stage, 10) || 0)));
    paint(container);
  }

  /* Swap the art when the theme flips, without waiting for the next donation. */
  function repaintAll() {
    var trees = document.querySelectorAll("[data-tree]");
    for (var i = 0; i < trees.length; i += 1) {
      if (trees[i].dataset.stage !== undefined && !trees[i].closest("[hidden]")) paint(trees[i]);
    }
  }

  function watchTheme() {
    if (window.MutationObserver) {
      var observer = new MutationObserver(repaintAll);
      observer.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
      if (document.body) observer.observe(document.body, {attributes: true, attributeFilter: ["class"]});
    }
    if (window.matchMedia) {
      var query = window.matchMedia("(prefers-color-scheme: dark)");
      if (query.addEventListener) query.addEventListener("change", repaintAll);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", watchTheme);
  else watchTheme();

  window.SignrestTree = {render: render, framePath: framePath, stages: STAGES};
})();
