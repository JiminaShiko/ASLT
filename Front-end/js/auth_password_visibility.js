(() => {
  for (const input of document.querySelectorAll("input[data-password-reveal]")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "auth-password-toggle";
    button.setAttribute("aria-controls", input.id);
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">
      <path class="eye-closed" d="M4 9c4 7 12 7 16 0M7 13l-2 3m7-1v4m5-6 2 3"/>
      <path class="eye-open" d="M3 12s3-5 9-5 9 5 9 5-3 5-9 5-9-5-9-5Z"/>
      <circle class="eye-open" cx="12" cy="12" r="2"/>
    </svg>`;

    function setVisible(visible) {
      input.type = visible ? "text" : "password";
      button.classList.toggle("is-revealed", visible);
      const label = `${visible ? "Hide" : "Show"} ${input.dataset.passwordReveal}`;
      button.setAttribute("aria-label", label);
      button.title = label;
    }

    button.addEventListener("click", () => setVisible(input.type === "password"));
    input.form?.addEventListener("reset", () => setVisible(false));
    input.form?.addEventListener("signrest-auth-mode-changed", () => setVisible(false));
    setVisible(false);
    input.after(button);
  }
})();
