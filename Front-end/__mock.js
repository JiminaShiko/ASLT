/* Temporary preview mock: answers /api/* so the dashboard renders without Flask. */
(function () {
  const names = ["Josh Rees", "Mya Ko", "Aye Chan", "Thura Zaw", "Su Su", "Kyaw Min", "Nilar Win", "Htet Aung"];
  const tags = ["", "Grove Guardian", "", "Seedling Patron", "", "", "Forest Keeper", ""];
  function board(offset) {
    return Array.from({ length: 20 }, (_, index) => ({
      rank: index + 1,
      username: names[index % names.length] + " " + (index + 1),
      photo: null,
      special_tag: tags[index % tags.length],
      trees: Math.max(0, 9 - index)
    }));
  }
  const tree = {
    stage: 4, stages: 10, level_title: "Leafing Tree", confirmed: 4,
    donations_to_next: 6, trees_collected: 1, claimable: false,
    special_tag: "Seedling Patron", next_tag: "Grove Guardian"
  };
  const data = {
    "/api/user/me": { authenticated: true, username: "Aye Chan", profile_photo: null },
    "/api/cursor-effects": {},
    "/api/learning/rank": {
      learning_rank: 12, donation_rank: 27, learner_count: 48, donor_count: 31,
      learning_score: 61, learning_percent: 72, quiz_percent: 50
    },
    "/api/leaderboard": {
      learning: {
        title: "Learning", subtitle: "50% completion · 50% quizzes",
        top: board(0),
        me: { rank: 27, in_top: false, username: "Aye Chan", photo: null, special_tag: "Seedling Patron", trees: 1 },
        total: 48
      },
      donation: {
        title: "Donation", subtitle: "100% giving", top: board(0).slice(0, 12),
        me: { rank: 27, in_top: false, username: "Aye Chan", photo: null, special_tag: "Seedling Patron", trees: 1 },
        total: 31
      }
    },
    "/api/notifications": {
      notifications: [
        { notification_id: 1, title: "Donation confirmed", message: "Thank you — 25,000 MMK is confirmed and your certificate is ready.", is_read: 0, created_at: "2026-11-28 10:00:00", type: "donation_confirmed", reference_id: 3, has_voucher: true },
        { notification_id: 2, title: "Payment awaiting review", message: "We received your MM QR payment and are checking the receipt.", is_read: 0, created_at: "2026-11-27 09:12:00", type: "donation_pending", reference_id: 4, has_voucher: false },
        { notification_id: 3, title: "100% of ASL Fingerspelling is completed", message: "Congratulations on mastering all 26 letters.", is_read: 1, created_at: "2026-11-24 18:20:00", type: "learning" }
      ]
    },
    "/api/donations": {
      name: "Aye Chan",
      email: "aye@example.com",
      donations: [
        { donation_id: 3, amount: 25000, currency: "MMK", status: "confirmed", created_at: "2026-11-27 09:10:00" },
        { donation_id: 2, amount: 15000, currency: "MMK", status: "pending", created_at: "2026-11-20 12:00:00" }
      ],
      tree: tree
    },
    "/api/donations/tree": { tree: tree },
    "/api/donations/tree/claim": { tree: tree, claimed_tag: "Grove Guardian" },
    "/api/profile": { username: "Aye Chan", email: "aye@example.com", profile_photo: null }
  };

  const realFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const path = url.split("?")[0];
    if (!path.startsWith("/api/")) return realFetch(input, init);
    const body = data[path] || {};
    return Promise.resolve(new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json" }
    }));
  };
})();
