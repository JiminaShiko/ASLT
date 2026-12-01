(() => {
  const badge = document.querySelector("[data-unread-dot]");
  if (!badge) return;
  const bell = badge.closest("a,button");
  let requestNumber = 0;
  async function refresh() {
    if (document.hidden) return;
    const number = ++requestNumber;
    try {
      const response = await fetch("/api/notifications/unread", {cache:"no-store"});
      if (!response.ok) return;
      const {count} = await response.json();
      if (number !== requestNumber) return;
      badge.hidden = !count;
      bell.setAttribute("aria-label", count ? `Notifications (${count} unread)` : "Notifications");
    } catch { /* Keep the last known state while offline. */ }
  }
  window.addEventListener("signrest-inbox-updated", refresh);
  window.addEventListener("focus", refresh);
  document.addEventListener("visibilitychange", refresh);
  setInterval(refresh, 60000);
  refresh();
})();
