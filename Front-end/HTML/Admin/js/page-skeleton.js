/* Page-shaped skeleton layouts for the shared admin shell. */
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

  var avatar = function (size) {
    return '<span class="sk-avatar"' + (size ? ' style="width:' + size + "px;height:" + size + 'px"' : "") + "></span>";
  };

  var metric = function () {
    return card(
      row(line(58) + '<span class="sk-block sk-metric-icon"></span>', "sk-between") +
      line(44, "sk-value") +
      line(68, "sk-tiny"),
      "sk-metric"
    );
  };

  var chart = function (heights) {
    var bars = "";
    for (var i = 0; i < heights.length; i += 1) {
      bars += '<span class="sk-chart-bar" style="height:' + heights[i] + '%"></span>';
    }
    return card(
      col(
        row(line(34, "sk-title") + chip(64), "sk-between") +
        line(24, "sk-tiny") +
        '<div class="sk-chart-plot">' + bars + "</div>" +
        row(line(20) + line(14), "sk-chart-foot")
      ),
      "sk-chart-card"
    );
  };

  var listRow = function (width) {
    return row(
      avatar(30) +
      col(line(width || 52) + line(32, "sk-tiny"), "sk-grow") +
      chip(56)
    );
  };

  var listPanel = function (titleWidth) {
    return card(col(
      row(line(titleWidth || 26, "sk-title") + chip(52), "sk-between") +
      listRow(54) + listRow(42) + listRow(48)
    ));
  };

  var evalCard = function () {
    return card(col(
      row(line(42) + '<span class="sk-block sk-metric-icon"></span>', "sk-between") +
      line(34, "sk-value") +
      line(62, "sk-tiny") +
      row(line(28) + line(24), "sk-between")
    ), "sk-eval");
  };

  var logRow = function () {
    return '<div class="sk-table-row">' +
      '<div class="sk-col sk-col-id">' + line(72) + line(48, "sk-tiny") + "</div>" +
      '<div class="sk-row sk-col-person">' + avatar(25) + line(62) + "</div>" +
      '<div class="sk-col sk-col-mode">' + line(56) + line(34, "sk-tiny") + "</div>" +
      '<div class="sk-col sk-col-output">' + line(72) + "</div>" +
      '<div class="sk-col-action">' + dot() + "</div>" +
      "</div>";
  };

  var logTable = function () {
    var rows = "";
    for (var i = 0; i < 5; i += 1) rows += logRow();
    return '<div class="sk-card sk-table-card">' +
      '<div class="sk-table-head">' +
        '<div class="sk-col-id">' + line(58) + "</div>" +
        '<div class="sk-col-person">' + line(50) + "</div>" +
        '<div class="sk-col-mode">' + line(46) + "</div>" +
        '<div class="sk-col-output">' + line(54) + "</div>" +
        '<div class="sk-col-action"></div>' +
      "</div>" +
      rows +
      "</div>";
  };

  var materialCard = function () {
    return '<div class="sk-card sk-material">' +
      '<span class="sk-block sk-material-media"></span>' +
      '<div class="sk-col sk-material-body">' +
        line(55, "sk-title") +
        line(92) +
        line(74) +
        row(chip(54) + chip(44), "sk-between") +
      "</div>" +
      "</div>";
  };

  var libraryRow = function () {
    return '<div class="sk-library-row">' +
      '<span class="sk-block sk-library-mark"></span>' +
      '<div class="sk-col sk-grow">' + line(34) + line(62, "sk-tiny") + "</div>" +
      chip(56) +
      "</div>";
  };

  var donationRow = function () {
    return '<div class="sk-donation-row">' +
      avatar() +
      '<div class="sk-col sk-donation-main">' + line(36) + line(56, "sk-tiny") + "</div>" +
      chip(58) +
      chip(64) +
      "</div>";
  };

  var feedRow = function () {
    return '<div class="sk-feed-row">' +
      avatar() +
      '<div class="sk-col sk-grow">' + line(38) + line(88) + line(62, "sk-tiny") + "</div>" +
      chip(58) +
      "</div>";
  };

  var userTile = function () {
    return card(col(
      row(line(44) + '<span class="sk-block sk-metric-icon"></span>', "sk-between") +
      line(34, "sk-value") +
      line(62, "sk-tiny")
    ), "sk-user-tile");
  };

  var effectTile = function () {
    return card(col(
      '<span class="sk-block sk-effect-art"></span>' +
      row(line(44) + dot(), "sk-between")
    ), "sk-effect-tile");
  };

  var field = function (width) {
    return '<div class="sk-field">' + line(width || 42) + '<span class="sk-block sk-input"></span></div>';
  };

  var templates = {
    overview: function () {
      return card(
          col(line(38, "sk-title") + line(56, "sk-tiny") + line(30, "sk-tiny")),
          "sk-hero"
        ) +
        '<div class="sk-metrics">' + metric() + metric() + metric() + metric() + "</div>" +
        '<div class="sk-chart-grid">' +
          chart([34, 56, 42, 72, 48, 64, 38]) +
          chart([62, 44, 76, 36, 58, 48, 70]) +
        "</div>" +
        '<div class="sk-two-col">' + listPanel(26) + listPanel(30) + "</div>";
    },

    logs: function () {
      return '<div class="sk-page-title">' + line(28, "sk-title") + line(44, "sk-tiny") + "</div>" +
        '<div class="sk-eval-grid">' + evalCard() + evalCard() + "</div>" +
        '<div class="sk-section-head">' + line(20, "sk-title") + chip(76) + "</div>" +
        logTable();
    },

    materials: function () {
      return row(line(26, "sk-title") + row(chip(104) + pill(112)), "sk-between sk-page-head") +
        '<div class="sk-toolbar">' + pill(62) + pill(74) + pill(68) + pill(80) + "</div>" +
        '<div class="sk-material-grid">' +
          materialCard() + materialCard() + materialCard() +
          materialCard() + materialCard() + materialCard() +
        "</div>";
    },

    quiz: function () {
      return card(
        row(
          col(line(22, "sk-title") + line(46, "sk-tiny")) +
          pill(98),
          "sk-between"
        ),
        "sk-quiz-hero"
      ) +
      '<div class="sk-stat-row">' + userTile() + userTile() + userTile() + "</div>" +
      card(col(
        line(22, "sk-title") +
        libraryRow() + libraryRow() + libraryRow() + libraryRow() + libraryRow()
      ));
    },

    donations: function () {
      return '<div class="sk-page-title">' + line(28, "sk-title") + line(40, "sk-tiny") + "</div>" +
        card(col(
          row(line(20, "sk-title") + row(chip(46) + chip(92)), "sk-between") +
          donationRow() + donationRow() + donationRow() + donationRow() + donationRow()
        ));
    },

    feedback: function () {
      return card(
        row(
          col(line(24, "sk-title") + line(46, "sk-tiny")) +
          row(chip(50) + chip(50)),
          "sk-between"
        ),
        "sk-feedback-hero"
      ) +
      '<div class="sk-tab-row">' + pill(92) + pill(116) + "</div>" +
      card(col(
        line(24, "sk-title") +
        feedRow() + feedRow() + feedRow() + feedRow()
      ));
    },

    notifications: function () {
      return '<div class="sk-page-title">' + line(26, "sk-title") + line(36, "sk-tiny") + "</div>" +
        card(col(feedRow() + feedRow() + feedRow() + feedRow() + feedRow() + feedRow()));
    },

    users: function () {
      return row(line(28, "sk-title") + pill(132), "sk-between sk-page-head") +
        '<div class="sk-tab-row">' + pill(92) + pill(104) + "</div>" +
        '<div class="sk-user-tiles">' + userTile() + userTile() + userTile() + "</div>" +
        logTable();
    },

    effects: function () {
      return '<div class="sk-page-title">' + line(26, "sk-title") + line(44, "sk-tiny") + "</div>" +
        card(col(
          row(line(22, "sk-title") + chip(52), "sk-between") +
          '<div class="sk-effect-grid">' + effectTile() + effectTile() + effectTile() + "</div>"
        )) +
        card(col(
          row(line(26, "sk-title") + chip(52), "sk-between") +
          '<div class="sk-effect-grid">' + effectTile() + effectTile() + effectTile() + "</div>"
        ));
    },

    profile: function () {
      return '<div class="sk-page-title">' + line(26, "sk-title") + line(40, "sk-tiny") + "</div>" +
        card(
          row(avatar(58) + col(line(32, "sk-title") + line(50, "sk-tiny"), "sk-grow") + pill(100)),
          "sk-summary"
        ) +
        '<div class="sk-settings-grid">' +
          card(col(
            line(28, "sk-title") +
            '<div class="sk-field-grid">' +
              field(44) + field(38) +
              field(52) + field(34) +
              '<div class="sk-field sk-field-wide">' + line(30) + '<span class="sk-block sk-input"></span></div>' +
            "</div>"
          ), "sk-settings-card") +
          card(col(
            line(32, "sk-title") +
            '<div class="sk-field-grid">' +
              field(38) + field(46) +
              field(42) + field(36) +
            "</div>" +
            row(line(24) + pill(118), "sk-between")
          ), "sk-settings-card") +
        "</div>";
    }
  };

  window.SignrestAdminSkeleton = {
    render: function (container, pageKey) {
      var key = Object.prototype.hasOwnProperty.call(templates, pageKey) ? pageKey : "overview";
      container.dataset.page = key;
      container.innerHTML = '<div class="sk-admin-page">' + templates[key]() + "</div>";
    }
  };
})();
