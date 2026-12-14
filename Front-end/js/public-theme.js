(() => {
  const root = document.documentElement;
  const storageKey = "signrest_theme";

  function savedTheme() {
    try {
      return localStorage.getItem(storageKey) === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  }

  root.dataset.theme = savedTheme();
  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.querySelector("[data-theme-toggle]");
    function apply(theme) {
      root.dataset.theme = theme;
      toggle.setAttribute("aria-pressed", String(theme === "dark"));
    }

    apply(root.dataset.theme);
    toggle.addEventListener("click", () => {
      const theme = root.dataset.theme === "dark" ? "light" : "dark";
      apply(theme);
      try { localStorage.setItem(storageKey, theme); } catch {}
    });
    window.addEventListener("storage", event => {
      if (event.key === storageKey || event.key === null) apply(savedTheme());
    });
  });
})();
