(function () {
  "use strict";

  var loader = document.getElementById("siteLoader");
  if (!loader) return;

  var startedAt = performance.now();
  var dismissed = false;

  /* Keep the moving green line inside the rounded progress bar. The runner
     stays a sibling of the clip so the rabbit can still hop above the bar. */
  function clipProgressFill() {
    var track = loader.querySelector(".site-loader__track");
    var fill = track && track.querySelector(".site-loader__fill");
    if (!track || !fill || fill.parentElement.classList.contains("site-loader__fill-clip")) return;
    var clip = document.createElement("span");
    clip.className = "site-loader__fill-clip";
    track.insertBefore(clip, fill);
    clip.appendChild(fill);
  }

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

  function dismiss() {
    if (dismissed) return;
    dismissed = true;
    var holdFor = Math.max(0, 620 - (performance.now() - startedAt));
    setTimeout(function () {
      loader.classList.add("is-leaving");
      setTimeout(function () { loader.remove(); }, 560);
    }, holdFor);
  }

  clipProgressFill();
  addDecorations();

  if (document.readyState === "complete") dismiss();
  else window.addEventListener("load", dismiss, { once: true });
  setTimeout(dismiss, 10000);
})();
