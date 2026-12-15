(() => {
  "use strict";
  const leafSrc = "/assets/images/green_element_23.png";

  function makeStars(host, count) {
    const frag = document.createDocumentFragment();
    for (let i = 0; i < count; i++) {
      const star = document.createElement("i");
      const size = 2 + Math.round(Math.random() * 2);
      star.style.width = size + "px";
      star.style.height = size + "px";
      star.style.left = (Math.random() * 97).toFixed(2) + "%";
      star.style.top = (Math.random() * 98).toFixed(2) + "%";
      star.style.setProperty("--t", (2.4 + Math.random() * 3.6).toFixed(2) + "s");
      star.style.setProperty("--d", (-Math.random() * 7).toFixed(2) + "s");
      frag.appendChild(star);
    }
    host.appendChild(frag);
  }

  function makeDaylife(host, count) {
    const frag = document.createDocumentFragment();
    const cols = Math.max(1, Math.ceil(Math.sqrt(count * 1.1)));
    const rows = Math.max(1, Math.ceil(count / cols));
    for (let i = 0; i < count; i++) {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const kind = i % 3;
      const item = document.createElement("span");
      item.className = kind === 0 ? "leaf" : (kind === 1 ? "spark" : "butterfly");
      const jitterX = (Math.random() - 0.5) * 0.55;
      const jitterY = (Math.random() - 0.5) * 0.55;
      item.style.left = (Math.min(96, Math.max(2, ((col + 0.5 + jitterX) / cols) * 100))).toFixed(2) + "%";
      item.style.top = (Math.min(95, Math.max(3, ((row + 0.5 + jitterY) / rows) * 100))).toFixed(2) + "%";
      item.style.setProperty("--t", (7 + (i % 5) * 1.3).toFixed(2) + "s");
      item.style.setProperty("--d", (-(i % 9)) + "s");
      if (kind === 0) {
        const leaf = document.createElement("img");
        leaf.src = leafSrc;
        leaf.alt = "";
        item.appendChild(leaf);
      } else if (kind === 1) {
        item.innerHTML = '<svg viewBox="0 0 24 24"><path d="M12 2.5 14.3 9.7 21.5 12l-7.2 2.3L12 21.5l-2.3-7.2L2.5 12l7.2-2.3Z"/><path d="M19 3v3M17.5 4.5h3M4 18v3M2.5 19.5h3"/></svg>';
      } else {
        item.innerHTML = '<svg viewBox="0 0 36 28" aria-hidden="true"><path class="wing wing-l" d="M17 13C12 1 2 2 3 10c.5 5 7 7 14 5Z" fill="#91c96a" stroke="currentColor" stroke-width="1.5"/><path class="wing wing-r" d="M19 13C24 1 34 2 33 10c-.5 5-7 7-14 5Z" fill="#b2d979" stroke="currentColor" stroke-width="1.5"/><path d="M18 11v11M18 12c-1-5-4-7-6-7M18 12c1-5 4-7 6-7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';
      }
      frag.appendChild(item);
    }
    host.appendChild(frag);
  }

  function buildSky(host, starCount, lifeCount) {
    if (!host || host.dataset.skyBuilt === "1") return;
    host.dataset.skyBuilt = "1";
    const stars = document.createElement("div");
    stars.className = "stars";
    const daylife = document.createElement("div");
    daylife.className = "daylife";
    makeStars(stars, starCount);
    makeDaylife(daylife, lifeCount);
    host.append(stars, daylife);
  }

  window.SignrestWoodland = {buildSky};

  document.addEventListener("DOMContentLoaded", () => {
    if (!document.querySelector(".woodland-sky")) {
      const sky = document.createElement("div");
      sky.className = "woodland-sky";
      sky.setAttribute("aria-hidden", "true");
      buildSky(sky, 110, 42);
      document.body.prepend(sky);
    }
    document.querySelectorAll("[data-woodland-sky]").forEach(host => {
      buildSky(host, Number(host.dataset.stars) || 34, Number(host.dataset.daylife) || 12);
    });
  });
})();
