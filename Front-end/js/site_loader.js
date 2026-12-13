(function () {
  "use strict";

  var loader = document.getElementById("siteLoader");
  if (!loader) return;

  var startedAt = performance.now();
  var dismissed = false;

  function randomBetween(min, max) {
    return min + Math.random() * (max - min);
  }

  /* Match the landing page's quiet forest: floating leaves by day, a field of
     twinkling stars by night. Existing three leaves/stars stay where they are;
     these extras fill the empty sky around them. */
  function addDecorations() {
    var sky = loader.querySelector(".site-loader__sky");
    if (!sky) return;

    var small = window.matchMedia("(max-width: 560px)").matches;
    var leafSrc = "/assets/images/green_element_23.png";
    var leafCount = small ? 9 : 15;
    var fallingCount = small ? 2 : 4;
    var dotCount = small ? 14 : 26;
    var glyphCount = small ? 6 : 10;
    var i;

    for (i = 0; i < leafCount; i++) {
      var leaf = document.createElement("img");
      leaf.className = "site-loader__leaf";
      leaf.src = leafSrc;
      leaf.alt = "";
      leaf.style.left = randomBetween(3, 95).toFixed(2) + "%";
      leaf.style.top = randomBetween(6, 90).toFixed(2) + "%";
      leaf.style.width = randomBetween(17, 38).toFixed(1) + "px";
      leaf.style.opacity = randomBetween(0.42, 0.85).toFixed(2);
      leaf.style.animationDelay = (-Math.random() * 5).toFixed(2) + "s";
      leaf.style.animationDuration = randomBetween(4.5, 7.5).toFixed(2) + "s";
      sky.appendChild(leaf);
    }

    for (i = 0; i < fallingCount; i++) {
      var falling = document.createElement("img");
      falling.className = "site-loader__leaf site-loader__leaf--fall";
      falling.src = leafSrc;
      falling.alt = "";
      falling.style.left = randomBetween(4, 92).toFixed(2) + "%";
      falling.style.width = randomBetween(14, 26).toFixed(1) + "px";
      falling.style.setProperty("--fall-time", randomBetween(11, 19).toFixed(2) + "s");
      falling.style.setProperty("--fall-delay", (-Math.random() * 16).toFixed(2) + "s");
      sky.appendChild(falling);
    }

    for (i = 0; i < dotCount; i++) {
      var dot = document.createElement("i");
      dot.className = "site-loader__spark";
      dot.style.left = randomBetween(2, 97).toFixed(2) + "%";
      dot.style.top = randomBetween(3, 95).toFixed(2) + "%";
      var size = randomBetween(2, 5).toFixed(1);
      dot.style.width = size + "px";
      dot.style.height = size + "px";
      dot.style.animationDelay = (-Math.random() * 7).toFixed(2) + "s";
      dot.style.animationDuration = randomBetween(2.2, 5.5).toFixed(2) + "s";
      sky.appendChild(dot);
    }

    for (i = 0; i < glyphCount; i++) {
      var star = document.createElement("span");
      star.className = "site-loader__star";
      star.textContent = "\u2726";
      star.style.left = randomBetween(3, 93).toFixed(2) + "%";
      star.style.top = randomBetween(5, 92).toFixed(2) + "%";
      star.style.fontSize = randomBetween(13, 26).toFixed(1) + "px";
      star.style.animationDelay = (-Math.random() * 5).toFixed(2) + "s";
      star.style.animationDuration = randomBetween(1.6, 3.4).toFixed(2) + "s";
      sky.appendChild(star);
    }
  }

  var race = loader.querySelector(".site-loader__path");
  var reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var raceFrame;
  var progress = 0;
  var finishAt = 0;
  var finishFrom = 0;

  function moveRunners(now) {
    if (finishAt) {
      var elapsed = Math.min(1, (now - finishAt) / 290);
      progress = finishFrom + (1 - finishFrom) * (1 - Math.pow(1 - elapsed, 2));
    } else {
      progress = Math.min(.87, 1 - Math.exp(-(now - startedAt) / 2350));
    }
    race.style.setProperty("--race-progress", progress.toFixed(4));
    if (progress < 1) raceFrame = requestAnimationFrame(moveRunners);
  }

  if (race && !reducedMotion) raceFrame = requestAnimationFrame(moveRunners);

  function dismiss() {
    if (dismissed) return;
    dismissed = true;
    var holdFor = Math.max(0, 620 - (performance.now() - startedAt));
    setTimeout(function () {
      finishAt = performance.now();
      finishFrom = progress;
      loader.classList.add("is-leaving");
      setTimeout(function () {
        cancelAnimationFrame(raceFrame);
        loader.remove();
      }, 560);
    }, holdFor);
  }

  addDecorations();

  function dismissWhenReady() {
    if (document.readyState !== "complete") return;
    const page = loader.hasAttribute("data-wait-for-page") && document.getElementById("pagesContainer");
    if (page && page.getAttribute("aria-busy") === "true") return;
    dismiss();
  }

  window.addEventListener("load", dismissWhenReady, { once: true });
  if (loader.hasAttribute("data-wait-for-page")) {
    window.addEventListener("signrest:initial-page-settled", dismissWhenReady, { once: true });
  }
  dismissWhenReady();
  setTimeout(dismiss, 10000);
})();
