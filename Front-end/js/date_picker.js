/* Signrest date picker.
   Draws a small woodland calendar inside the page under every date field.
   The browser's own popup is not used, so the frog cursor can move over the
   calendar days. The field keeps type="date", so .value, .valueAsDate and the
   page's own code keep working. */
(function () {
  "use strict";

  if (window.__signrestDatePickerInstalled) return;
  window.__signrestDatePickerInstalled = true;

  var MONTHS = ["January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"];
  var WEEK = ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"];
  var CALENDAR_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
    '<rect x="3.5" y="5.5" width="17" height="15" rx="3"/>' +
    '<path d="M8 3.5v3M16 3.5v3M3.5 10.5h17"/></svg>';

  /* Start and end date fields that belong together. */
  var RANGE_PAIRS = [
    ['[data-log-filters] [name="from"]', '[data-log-filters] [name="to"]'],
    ['[data-donation-from]', '[data-donation-to]'],
    ['[data-history-from]', '[data-history-to]'],
    ['#historyFrom', '#historyTo']
  ];

  function pad(value) {
    return (value < 10 ? "0" : "") + value;
  }

  function iso(date) {
    return date.getFullYear() + "-" + pad(date.getMonth() + 1) + "-" + pad(date.getDate());
  }

  function parseIso(value) {
    var match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value || "");
    if (!match) return null;
    return new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3]));
  }

  function sameDay(a, b) {
    return a && b && a.getFullYear() === b.getFullYear() &&
      a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  }

  var popup = null;
  var grid = null;
  var weekRow = null;
  var monthLabel = null;
  var owner = null;
  var view = null;
  var cursor = null;

  function build() {
    popup = document.createElement("div");
    popup.className = "dp-popup";
    popup.setAttribute("role", "dialog");
    popup.setAttribute("aria-label", "Choose a date");
    popup.hidden = true;

    var head = document.createElement("div");
    head.className = "dp-head";

    var previous = document.createElement("button");
    previous.type = "button";
    previous.className = "dp-nav";
    previous.dataset.dpPrev = "";
    previous.setAttribute("aria-label", "Previous month");
    previous.textContent = "‹";

    monthLabel = document.createElement("div");
    monthLabel.className = "dp-month";
    monthLabel.setAttribute("aria-live", "polite");

    var next = document.createElement("button");
    next.type = "button";
    next.className = "dp-nav";
    next.dataset.dpNext = "";
    next.setAttribute("aria-label", "Next month");
    next.textContent = "›";

    head.append(previous, monthLabel, next);

    weekRow = document.createElement("div");
    weekRow.className = "dp-week";
    WEEK.forEach(function (name) {
      var cell = document.createElement("span");
      cell.textContent = name;
      weekRow.append(cell);
    });

    grid = document.createElement("div");
    grid.className = "dp-days";

    var foot = document.createElement("div");
    foot.className = "dp-foot";

    var today = document.createElement("button");
    today.type = "button";
    today.className = "dp-action";
    today.dataset.dpToday = "";
    today.textContent = "Today";

    var clear = document.createElement("button");
    clear.type = "button";
    clear.className = "dp-action";
    clear.dataset.dpClear = "";
    clear.textContent = "Clear";

    foot.append(today, clear);
    popup.append(head, weekRow, grid, foot);
    document.body.append(popup);

    popup.addEventListener("mousedown", function (event) { event.preventDefault(); });
    popup.addEventListener("click", function (event) {
      var button = event.target.closest("button");
      if (!button || !popup.contains(button)) return;
      event.preventDefault();
      if (button.dataset.dpPrev !== undefined) return shiftMonth(-1);
      if (button.dataset.dpNext !== undefined) return shiftMonth(1);
      if (button.dataset.dpToday !== undefined) return pick(new Date());
      if (button.dataset.dpClear !== undefined) return clearValue();
      if (button.dataset.date) pick(parseIso(button.dataset.date));
    });
    popup.addEventListener("keydown", onPopupKey);
  }

  function shiftMonth(step) {
    view = new Date(view.getFullYear(), view.getMonth() + step, 1);
    cursor = new Date(view.getFullYear(), view.getMonth(), Math.min(cursor.getDate(), 28));
    draw();
  }

  function setValue(input, value) {
    if (!input) return;
    input.value = value;
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.dispatchEvent(new Event("change", {bubbles: true}));
    close();
    input.focus({preventScroll: true});
  }

  function inRange(input, date) {
    if (!input) return true;
    var min = parseIso(input.min);
    var max = parseIso(input.max);
    if (min && date < min) return false;
    if (max && date > max) return false;
    return true;
  }

  function pick(date) {
    if (!owner || !date) return;
    if (!inRange(owner, date)) return;
    setValue(owner, iso(date));
  }

  function clearValue() {
    setValue(owner, "");
  }

  function draw() {
    monthLabel.textContent = MONTHS[view.getMonth()] + " " + view.getFullYear();
    grid.textContent = "";
    var selected = owner ? parseIso(owner.value) : null;
    var now = new Date();
    var first = new Date(view.getFullYear(), view.getMonth(), 1);
    var days = new Date(view.getFullYear(), view.getMonth() + 1, 0).getDate();
    var padCount = first.getDay();

    for (var i = 0; i < padCount; i++) {
      var blank = document.createElement("span");
      blank.className = "dp-empty";
      grid.append(blank);
    }
    for (var day = 1; day <= days; day++) {
      var date = new Date(view.getFullYear(), view.getMonth(), day);
      var button = document.createElement("button");
      button.type = "button";
      button.className = "dp-day";
      button.dataset.date = iso(date);
      button.textContent = String(day);
      if (sameDay(date, selected)) {
        button.classList.add("is-selected");
        button.setAttribute("aria-selected", "true");
      }
      if (sameDay(date, now)) button.classList.add("is-today");
      /* Days outside the field's range cannot be picked, the same way the
         admin page calendar locks them. */
      if (!inRange(owner, date)) {
        button.disabled = true;
        button.classList.add("is-disabled");
        button.setAttribute("aria-disabled", "true");
      }
      grid.append(button);
    }
  }

  function place() {
    if (!owner || !popup) return;
    var rect = owner.getBoundingClientRect();
    var width = popup.offsetWidth || 264;
    var height = popup.offsetHeight || 300;
    var left = Math.min(Math.max(8, rect.left), window.innerWidth - width - 8);
    var top = rect.bottom + 6;
    if (top + height > window.innerHeight - 8) top = Math.max(8, rect.top - height - 6);
    popup.style.left = left + "px";
    popup.style.top = top + "px";
  }

  function open(input, fromKeyboard) {
    if (!popup) build();
    if (owner === input && !popup.hidden) {
      close();
      return;
    }
    refreshRange(input);
    owner = input;
    var selected = parseIso(input.value) || new Date();
    view = new Date(selected.getFullYear(), selected.getMonth(), 1);
    cursor = selected;
    popup.hidden = false;
    popup.dataset.dpOpen = "";
    input.setAttribute("aria-expanded", "true");
    if (input.dpOpener) input.dpOpener.setAttribute("aria-expanded", "true");
    draw();
    place();
    /* A mouse click keeps the caret in the field, so people can still type the
       date. Keyboard opening moves focus into the calendar for arrow keys. */
    if (fromKeyboard) {
      var target = grid.querySelector('[data-date="' + iso(selected) + '"]') || grid.querySelector(".dp-day");
      if (target) target.focus({preventScroll: true});
    }
  }

  function close() {
    if (!popup) return;
    popup.hidden = true;
    delete popup.dataset.dpOpen;
    if (owner) {
      owner.setAttribute("aria-expanded", "false");
      if (owner.dpOpener) owner.dpOpener.setAttribute("aria-expanded", "false");
    }
    owner = null;
  }

  function onPopupKey(event) {
    if (event.key === "Escape") {
      event.preventDefault();
      var input = owner;
      close();
      if (input) input.focus({preventScroll: true});
      return;
    }
    var step = 0;
    if (event.key === "ArrowLeft") step = -1;
    else if (event.key === "ArrowRight") step = 1;
    else if (event.key === "ArrowUp") step = -7;
    else if (event.key === "ArrowDown") step = 7;
    else if (event.key === "PageUp") step = -30;
    else if (event.key === "PageDown") step = 30;
    if (!step) return;
    event.preventDefault();
    var next = new Date(cursor.getFullYear(), cursor.getMonth(), cursor.getDate() + step);
    if (!inRange(owner, next)) return;
    cursor = next;
    view = new Date(cursor.getFullYear(), cursor.getMonth(), 1);
    draw();
    var target = grid.querySelector('[data-date="' + iso(cursor) + '"]');
    if (target) target.focus({preventScroll: true});
  }

  function enhance(input) {
    if (input.dataset.dpReady || input.disabled) return;
    input.dataset.dpReady = "1";
    input.setAttribute("aria-haspopup", "dialog");
    input.setAttribute("aria-expanded", "false");

    /* The browser's own calendar button is hidden, so the field gets a small
       calendar button of its own that opens the woodland calendar. */
    var field = document.createElement("span");
    field.className = "dp-field";
    input.before(field);
    field.append(input);

    var opener = document.createElement("button");
    opener.type = "button";
    opener.className = "dp-open";
    opener.setAttribute("aria-label", "Open calendar");
    opener.setAttribute("title", "Open calendar");
    opener.setAttribute("aria-haspopup", "dialog");
    opener.setAttribute("aria-expanded", "false");
    opener.innerHTML = CALENDAR_ICON;
    field.append(opener);
    input.dpOpener = opener;

    /* Keep the caret in the field on mouse down, and open the calendar once. */
    opener.addEventListener("mousedown", function (event) { event.preventDefault(); });
    opener.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      open(input);
    });

    /* No preventDefault: the browser still selects a date part, so people can
       type the date. Only the calendar button is hidden, so the browser's own
       popup does not appear. */
    input.addEventListener("click", function () {
      open(input);
    });
    input.addEventListener("blur", function () {
      /* Tab away closes the calendar; a click on a day keeps focus in the field
         because the popup cancels its own mousedown. */
      setTimeout(function () {
        if (!popup || popup.hidden) return;
        var active = document.activeElement;
        if (active !== owner && !popup.contains(active)) close();
      }, 0);
    });
    input.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
        event.preventDefault();
        open(input, true);
      } else if (event.key === "Escape") {
        close();
      }
    });
  }

  function todayIso() {
    return iso(new Date());
  }

  /* The start field may not pass the end field, the end field may not come
     before the start field, and no day after today can be picked. */
  function syncRange(from, to) {
    var today = todayIso();
    to.max = today;
    from.max = to.value && to.value < today ? to.value : today;
    to.min = from.value || "";
    if (popup && !popup.hidden) draw();
  }

  /* A form reset or a page script can clear a date without telling the field,
     so the old limits must be rebuilt from the values before the calendar
     shows its days. */
  function refreshRange(input) {
    if (!input) return;
    var pair = input.dpRange;
    if (pair) syncRange(pair.from, pair.to);
  }

  function linkRange(from, to) {
    if (!from || !to || from.dpRangePartner) return;
    from.dpRangePartner = to;
    to.dpRangePartner = from;
    from.dpRange = to.dpRange = {from: from, to: to};
    function sync() {
      syncRange(from, to);
    }
    [from, to].forEach(function (input) {
      var form = input.form;
      if (!form || form.dpRangeReset) return;
      form.dpRangeReset = true;
      form.addEventListener("reset", function () {
        setTimeout(function () {
          refreshRange(from);
          refreshRange(to);
        }, 0);
      });
    });
    from.addEventListener("input", sync);
    from.addEventListener("change", sync);
    to.addEventListener("input", sync);
    to.addEventListener("change", sync);
    sync();
  }

  function linkRanges() {
    RANGE_PAIRS.forEach(function (pair) {
      linkRange(document.querySelector(pair[0]), document.querySelector(pair[1]));
    });
  }

  function scan(root) {
    var scope = root && root.querySelectorAll ? root : document;
    scope.querySelectorAll('input[type="date"]').forEach(enhance);
    linkRanges();
  }

  document.addEventListener("pointerdown", function (event) {
    if (!popup || popup.hidden) return;
    if (popup.contains(event.target) || event.target === owner) return;
    if (owner && owner.dpOpener === event.target) return;
    close();
  }, true);

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && popup && !popup.hidden) close();
  });

  window.addEventListener("resize", function () {
    if (popup && !popup.hidden) place();
  });

  window.addEventListener("scroll", function (event) {
    if (!popup || popup.hidden) return;
    if (popup.contains(event.target)) return;
    place();
  }, true);

  function start() {
    scan(document);
    if (window.MutationObserver) {
      new MutationObserver(function (records) {
        records.forEach(function (record) {
          record.addedNodes.forEach(function (node) {
            if (node.nodeType === 1) scan(node);
          });
        });
      }).observe(document.body, {childList: true, subtree: true});
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, {once: true});
  } else {
    start();
  }
})();
