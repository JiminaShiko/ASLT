(() => {
  if (window.SignrestTags) return;

  function render(element, tag) {
    element.textContent = tag?.name || "";
    if (!tag?.level) return;
    const stars = document.createElement("span");
    stars.className = "special-tag-stars";
    stars.setAttribute("role", "img");
    stars.setAttribute("aria-label", "Level " + tag.level);
    for (let index = 0; index < tag.level; index++) {
      const star = document.createElement("i");
      star.setAttribute("aria-hidden", "true");
      stars.append(star);
    }
    element.append(stars);
  }

  window.SignrestTags = { render };
})();
