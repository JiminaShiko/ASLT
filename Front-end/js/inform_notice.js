/* Signrest inform notice: one short message, five-second countdown, same card on every page. */
(function signrestInform() {
  "use strict";
  if (window.SignrestInform) return;

  const DEFAULT_IMAGE = "/assets/images/green_element_3.png";
  const STYLE_ID = "signrest-inform-styles";
  const CSS = `
.signrest-inform {position:fixed;top:78px;right:26px;z-index:12000;transform:translateX(132%);opacity:0;pointer-events:none;transition:transform .32s cubic-bezier(.22,1,.36,1),opacity .22s ease-out}
.signrest-inform.show {transform:translateX(0);opacity:1;pointer-events:auto}
.inform-card {width:400px;max-width:calc(100vw - 40px);padding:24px 46px 20px 118px}
.inform-mascot {position:absolute;top:-26px;left:-28px;width:118px;height:118px;object-fit:contain;pointer-events:none;filter:drop-shadow(0 8px 14px rgba(15,28,16,.24))}
.inform-text {margin:0;white-space:pre-line}
.signrest-inform.inline-art .inform-card {display:grid;grid-template-columns:76px minmax(0,1fr);align-items:center;gap:10px;padding:10px 42px 17px 12px}
.inform-art {display:contents}
.signrest-inform.inline-art .inform-art {display:grid;grid-template: minmax(0,1fr) / minmax(0,1fr);width:76px;height:76px;place-items:center}
.signrest-inform.inline-art .inform-art img {grid-area:1/1;width:100%;height:100%;object-fit:contain;pointer-events:none}
.signrest-inform.inline-art .inform-mascot {position:static;transform:none;filter:none}
.inform-art-fallback {display:none}
.signrest-inform.inline-art .inform-art-fallback:not([hidden]) {display:block}
.signrest-inform.inline-art .inform-mascot[hidden] {display:none}
@media (prefers-reduced-motion:reduce) {.signrest-inform{transition:none}}
@media (max-width:520px) {.signrest-inform{right:14px;top:68px}.inform-card{padding:22px 34px 18px 98px}.inform-mascot{left:-12px;top:-20px;width:100px;height:100px}}
.signrest-inform.compact-art .inform-card {box-sizing:border-box;min-height:74px;padding:22px 40px 22px 82px}
.signrest-inform.compact-art .inform-mascot {top:-37px;left:-26px;width:98px;height:98px;transform:rotate(-10deg);filter:drop-shadow(0 3px 5px #0f1c1633)}
@media (max-width:520px) {.signrest-inform.compact-art .inform-mascot{left:-18px}}

`;

  let host = null;
  let closeBtn = null;
  let textNode = null;
  let segments = [];
  let hideTimer = 0;
  let barTimer = 0;

  function ensure() {
    if (host) return;
    if (!document.getElementById(STYLE_ID)) {
      const style = document.createElement("style");
      style.id = STYLE_ID;
      style.textContent = CSS;
      document.head.append(style);
    }
    host = document.createElement("div");
    host.className = "signrest-inform";

    const card = document.createElement("div");
    card.className = "inform-card";
    card.setAttribute("role", "status");
    card.setAttribute("aria-live", "polite");

    const art = document.createElement("div");
    art.className = "inform-art";
    art.setAttribute("aria-hidden", "true");

    const fallback = document.createElement("img");
    fallback.className = "inform-art-fallback";
    fallback.alt = "";
    fallback.hidden = true;

    const mascot = document.createElement("img");
    mascot.className = "inform-mascot";
    mascot.alt = "";
    mascot.setAttribute("draggable", "false");
    mascot.src = DEFAULT_IMAGE;

    closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "inform-close";
    closeBtn.setAttribute("aria-label", "Dismiss message");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", hide);

    textNode = document.createElement("p");
    textNode.className = "inform-text";

    const bars = document.createElement("div");
    bars.className = "inform-bars";
    segments = [];
    for (let index = 0; index < 5; index += 1) {
      const segment = document.createElement("i");
      bars.append(segment);
      segments.push(segment);
    }

    art.append(fallback, mascot);
    card.append(art, closeBtn, textNode, bars);
    host.append(card);
    document.body.append(host);
  }

  function hide() {
    if (!host) return;
    window.clearTimeout(hideTimer);
    window.clearInterval(barTimer);
    host.classList.remove("show");
  }

  function show(message, options) {
    if (!message) return;
    ensure();
    const settings = options || {};
    const image = settings.image || DEFAULT_IMAGE;
    host.classList.toggle("compact-art", Boolean(settings.compactArt));
    host.classList.toggle("inline-art", Boolean(settings.inlineArt));
    const mascot = host.querySelector(".inform-mascot");
    const fallback = host.querySelector(".inform-art-fallback");
    const hasFallback = Boolean(settings.inlineArt && settings.fallbackImage && image !== settings.fallbackImage);
    fallback.hidden = !hasFallback;
    if (hasFallback && fallback.getAttribute("src") !== settings.fallbackImage) {
      fallback.src = settings.fallbackImage;
    }

    mascot.hidden = hasFallback;
    mascot.onload = hasFallback ? () => {
      mascot.hidden = false;
      fallback.hidden = true;
    } : null;
    mascot.onerror = !hasFallback && settings.fallbackImage && image !== settings.fallbackImage ? () => {
      mascot.onerror = null;
      mascot.src = settings.fallbackImage;
    } : null;
    if (image !== mascot.getAttribute("src")) {
      mascot.src = image;
    } else if (mascot.complete && mascot.naturalWidth > 0) {
      mascot.onload?.();
    }
    textNode.textContent = String(message);
    if (settings.label) closeBtn.setAttribute("aria-label", settings.label);

    segments.forEach(segment => segment.classList.remove("spent"));
    window.clearTimeout(hideTimer);
    window.clearInterval(barTimer);

    // Restart the slide-in even when a second message arrives while the card is open.
    host.classList.remove("show");
    void host.offsetWidth;
    host.classList.add("show");

    let remaining = 5;
    barTimer = window.setInterval(() => {
      remaining -= 1;
      if (remaining >= 0 && segments[remaining]) segments[remaining].classList.add("spent");
      if (remaining <= 0) window.clearInterval(barTimer);
    }, 1000);
    hideTimer = window.setTimeout(hide, 5000);
  }

  window.SignrestInform = { show, hide };
})();
