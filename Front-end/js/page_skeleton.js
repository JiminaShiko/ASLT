/* Per-page skeleton silhouettes for the learner dashboard.
   The dashboard fetches whole pages into #pagesContainer, so every route gets
   a matching placeholder while the request and the page scripts are running. */
(function () {
  "use strict";

  var line = function (width, extra) {
    return '<span class="sk-line' + (extra ? " " + extra : "") + '" style="width:' + width + '%"></span>';
  };
  var pill = function (width) {
    return '<span class="sk-pill" style="width:' + (width || 96) + 'px"></span>';
  };
  var chip = function (width) {
    return '<span class="sk-chip" style="width:' + (width || 58) + 'px"></span>';
  };
  var dot = function () {
    return '<span class="sk-dot"></span>';
  };
  var card = function (inner, extra) {
    return '<div class="sk-card' + (extra ? " " + extra : "") + '">' + inner + "</div>";
  };
  var row = function (inner, extra) {
    return '<div class="sk-row' + (extra ? " " + extra : "") + '">' + inner + "</div>";
  };
  var col = function (inner, extra) {
    return '<div class="sk-col' + (extra ? " " + extra : "") + '">' + inner + "</div>";
  };

  var tableRow = function (width) {
    return '<div class="sk-table-row">' +
      '<span class="sk-circle" style="width:26px;height:26px"></span>' +
      '<div class="sk-col sk-grow" style="gap:6px">' + line(width || 68) + line(34, "sk-tiny") + "</div>" +
      chip(54) +
      "</div>";
  };

  var bookCard = function (width) {
    return '<div class="sk-card sk-book">' +
      '<span class="sk-block sk-book-art"></span>' +
      '<div class="sk-col sk-grow">' +
        line(44, "sk-title") +
        line(width || 84) +
        line(56) +
        line(100, "sk-track") +
      "</div>" +
      "</div>";
  };

  var treeScene = function () {
    return '<div class="sk-tree-scene" aria-hidden="true">' +
      '<span class="sk-hill"></span>' +
      '<span class="sk-tree-canopy"></span>' +
      '<span class="sk-tree-trunk"></span>' +
      "</div>";
  };

  var statSlot = function () {
    return '<div class="sk-stat">' +
      '<span class="sk-block sk-stat-icon"></span>' +
      '<div class="sk-col sk-grow" style="gap:6px">' + line(64) + line(38, "sk-tiny") + "</div>" +
      "</div>";
  };

  var effectCard = function () {
    var stickers = "";
    for (var i = 0; i < 5; i += 1) stickers += '<span class="sk-sticker"></span>';
    return card(col(
      row(line(38, "sk-title") + row(chip(46) + chip(46)), "sk-between") +
      '<div class="sk-sticker-row">' + stickers + "</div>" +
      line(86) +
      row(dot() + line(30) + '<span class="sk-slider"></span>')
    ));
  };

  var noteCard = function (width) {
    return card(row(
      '<span class="sk-note-art"></span>' +
      col(line(42, "sk-title") + line(width || 86) + line(58), "sk-grow")
    ), "sk-note");
  };

  var templates = {
    translation: function () {
      return col(
        '<div class="sk-translation-top">' +
          pill(152) +
          row(chip(72) + chip(72) + chip(72)) +
          pill(112) +
        "</div>" +
        '<div class="sk-translate-grid">' +
          card(
            '<span class="sk-block sk-cam"></span>' +
            row(line(26, "sk-title") + row(chip(46) + chip(46) + chip(46)), "sk-between"),
            "sk-translate-cam"
          ) +
          '<div class="sk-translate-side">' +
            card(col(line(52, "sk-title") + line(92) + line(78) + line(46))) +
            '<div class="sk-grid-2">' +
              card(col(line(70) + line(44)), "sk-soft") +
              card(col(line(56) + line(78)), "sk-soft") +
            "</div>" +
            card(row('<span class="sk-block sk-key"></span>' + col(line(84) + line(58), "sk-grow")), "sk-soft") +
            row(pill(84) + pill(84) + pill(68)) +
          "</div>" +
        "</div>" +
        card(
          row('<span class="sk-pill" style="width:64px"></span>' + col(line(90) + line(62), "sk-grow") + pill(84)),
          "sk-translate-bar"
        )
      );
    },

    learning: function () {
      return col(
        row(line(30, "sk-title") + pill(132), "sk-between sk-page-head") +
        '<div class="sk-learning-grid">' +
          '<div class="sk-col">' + bookCard(84) + bookCard(72) + bookCard(78) + "</div>" +
          '<div class="sk-col">' +
            '<div class="sk-card sk-table-card">' +
              line(38, "sk-title") +
              tableRow(70) + tableRow(58) + tableRow(66) +
            "</div>" +
            '<div class="sk-card sk-table-card">' +
              line(32, "sk-title") +
              tableRow(64) + tableRow(52) + tableRow(60) +
            "</div>" +
          "</div>" +
        "</div>"
      );
    },

    donation: function () {
      return col(
        col(line(40, "sk-title") + line(22, "sk-tiny"), "sk-center sk-page-head") +
        '<div class="sk-donation-grid">' +
          card(col(
            '<span class="sk-block sk-tab"></span>' +
            '<span class="sk-block sk-qr"></span>' +
            line(62) +
            '<div class="sk-col">' +
              '<span class="sk-block sk-input"></span>' +
              '<span class="sk-block sk-input"></span>' +
              '<span class="sk-block sk-input"></span>' +
            "</div>" +
            '<span class="sk-block sk-btn"></span>'
          ), "sk-pay-card") +
          card(col(
            treeScene() +
            line(32, "sk-title") +
            line(54) +
            row(dot() + dot() + dot() + dot() + dot(), "sk-center")
          ), "sk-tree-card") +
        "</div>"
      );
    },

    profile: function () {
      return '<div class="sk-profile">' +
        '<div class="sk-card sk-profile-card">' +
          '<span class="sk-block sk-cover"></span>' +
          '<div class="sk-identity">' +
            '<span class="sk-avatar sk-avatar-lg"></span>' +
            col(line(38, "sk-title") + line(24), "sk-grow") +
            pill(104) +
          "</div>" +
          '<div class="sk-stats">' + statSlot() + statSlot() + statSlot() + "</div>" +
        "</div>" +
        card(col(treeScene() + row(line(28) + row(dot() + dot() + dot()), "sk-between")), "sk-tree-wide") +
        card(col(
          line(30, "sk-title") +
          '<div class="sk-grid-2">' +
            card(col(line(54) + '<span class="sk-block sk-input"></span>'), "sk-soft") +
            card(col(line(46) + '<span class="sk-block sk-input"></span>'), "sk-soft") +
            card(col(line(62) + '<span class="sk-block sk-input"></span>'), "sk-soft") +
            card(col(line(40) + '<span class="sk-block sk-input"></span>'), "sk-soft") +
          "</div>"
        ))
      + "</div>";
    },

    cursor: function () {
      return col(
        row(line(30, "sk-title") + pill(126), "sk-between sk-page-head") +
        card(col(
          row(line(28) + pill(64), "sk-between") +
          '<span class="sk-block sk-pad"></span>' +
          line(66)
        ), "sk-trial-pad") +
        '<div class="sk-effect-grid">' + effectCard() + effectCard() + "</div>"
      );
    },

    contact: function () {
      return card(
        row(line(28, "sk-title") + chip(72), "sk-between") +
        '<div class="sk-contact-grid">' +
          card(col(
            line(44, "sk-title") +
            line(92) + line(86) + line(80) + line(64) +
            '<div class="sk-row">' +
              card(col(line(40) + '<span class="sk-block sk-input"></span>'), "sk-soft sk-grow") +
              card(col(line(48) + '<span class="sk-block sk-input"></span>'), "sk-soft sk-grow") +
            "</div>" +
            '<span class="sk-block sk-textarea"></span>' +
            '<span class="sk-block sk-btn"></span>'
          ), "sk-letter sk-soft") +
          '<div class="sk-col">' + noteCard(86) + noteCard(70) + noteCard(78) + "</div>" +
        "</div>",
        "sk-contact-board"
      );
    },

    feedback: function () {
      return col(
        card(row(
          '<span class="sk-block sk-mascot"></span>' +
          col(line(32, "sk-title") + line(58), "sk-grow")
        ), "sk-feedback-head") +
        card(col(
          line(28, "sk-title") +
          row(dot() + dot() + dot() + dot() + dot(), "sk-stars") +
          line(92) + line(80) +
          '<span class="sk-block sk-textarea"></span>' +
          row(line(30) + pill(128), "sk-between")
        )) +
        card(col(
          line(24, "sk-title") +
          tableRow(72) + tableRow(58) + tableRow(64)
        ), "sk-table-card")
      );
    }
  };

  var labels = {
    translation: "translation studio",
    learning: "learning studio",
    donation: "donation page",
    profile: "profile page",
    cursor: "cursor settings",
    contact: "contact page",
    feedback: "feedback page"
  };

  window.SignrestPageSkeleton = {
    build: function (pageKey) {
      var key = Object.prototype.hasOwnProperty.call(templates, pageKey) ? pageKey : "translation";
      var skeleton = document.createElement("div");
      skeleton.className = "page-skeleton";
      skeleton.dataset.page = key;
      skeleton.setAttribute("role", "status");
      skeleton.setAttribute("aria-label", "Loading " + labels[key]);
      skeleton.innerHTML =
        '<span class="page-skeleton-label">Loading ' + labels[key] + "…</span>" +
        templates[key]();
      return skeleton;
    }
  };
})();
