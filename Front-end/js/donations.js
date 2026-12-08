(function givingPage() {
  "use strict";
  const root = document.querySelector("[data-giving]");
  if (!root) return;
  const mode = root.dataset.giving;
  const admin = mode === "admin";
  const inbox = mode.endsWith("inbox");
  const donor = mode === "donor";
  const list = root.querySelector("[data-list]");
  const dialog = root.querySelector("dialog");
  const dialogBody = dialog?.querySelector("[data-dialog-body]");
  const feedback = root.querySelector("[data-feedback]");
  const close = dialog?.querySelector(".giving-close");
  const filter = root.querySelector("[data-filter]");
  const statusNames = {pending:"Pending review", confirmed:"Confirmed", rejected:"Rejected", awaiting_evidence:"Evidence requested", evidence_received:"Evidence received"};
  const adminInbox = mode === "admin-inbox";
  const selectedNotices = new Set();
  let selectingNotices = false;
  let deletingNotices = false;
  let account = {};
  let rows = [];
  const noticesPerPage = 4;
  let noticePage = 0;
  let expiryTimer;
  let inboxRequest = 0;
  let busy = false;
  let dialogVersion = 0;
  function el(tag, text, cls) {
    const element = document.createElement(tag);
    if (cls) element.className = cls;
    if (text != null) element.textContent = text;
    return element;
  }
  function button(label, fn, primary = false) {
    const b = el("button", label, "giving-btn" + (primary ? " primary" : ""));
    b.type = "button";
    b.addEventListener("click", fn);
    return b;
  }
  function link(label, url, newTab = false) {
    const a = el("a", label);
    a.href = url;
    if (newTab) { a.target = "_blank"; a.rel = "noopener"; }
    return a;
  }
  async function api(path, options) {
    const headers = new Headers(options?.headers);
    if (admin) headers.set("X-Signrest-Request", "admin");
    const res = await fetch(path, {cache:"no-store", ...options, headers});
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Could not complete this request. Please try again.");
    return data;
  }
  function open(title) {
    dialogVersion++;
    dialog.querySelector("[data-dialog-title]").textContent = title;
    dialogBody.replaceChildren();
    if (!dialog.open) dialog.showModal();
    return dialogVersion;
  }
  if (close) close.onclick = () => dialog.close();
  // The dimmed area is part of the dialog element, so a press that starts there
  // (never on the card) dismisses it unless a request is in flight.
  dialog?.addEventListener("mousedown", event => {
    if (event.target === dialog && !busy) dialog.close();
  });
  dialog?.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
  dialog?.addEventListener("close", () => { dialogVersion++; });
  function say(message) {
    if (window.SignrestInform) window.SignrestInform.show(message);
    else if (feedback) feedback.textContent = message;
  }
  function alertText(message) {
    const line = el("p", message, "giving-error");
    line.setAttribute("role","alert");
    return line;
  }
  async function action(b, work) {
    if (busy) return;
    busy = true;
    b.disabled = close.disabled = true;
    b.setAttribute("aria-busy","true");
    root.querySelectorAll(".giving-error").forEach(n => n.remove());
    try { await work(); }
    catch (err) { (dialog.open ? dialogBody : feedback).append(alertText(err.message)); }
    finally {
      busy = false;
      b.disabled = close.disabled = false;
      b.removeAttribute("aria-busy");
    }
  }
  function amount(row) {
    const value = Number(row.amount);
    return `${row.currency === "USD" ? value.toFixed(2) : value.toLocaleString()} ${row.currency}`;
  }
  function dateOf(value) {
    const moment = new Date(String(value || "").replace(" ", "T"));
    return Number.isNaN(moment.getTime()) ? String(value || "").slice(0, 10) :
      moment.toLocaleDateString(undefined, {year:"numeric", month:"long", day:"numeric"});
  }
  /* One certificate per completed tree, showing what the ten donations totalled. */
  function certificate(tree) {
    const card = link("", `/api/donations/certificate/${tree.index}`, true);
    card.className = "giving-certificate";
    card.setAttribute("aria-label", `Open the certificate for tree ${tree.index}, ${tree.total_label}`);
    card.innerHTML = '<img class="giving-certificate-frame" src="/assets/images/border_6.png" alt="">'
      + '<span class="giving-certificate-paper">'
      + '<span class="giving-certificate-brand">SIGNREST</span>'
      + '<span class="giving-certificate-kind">Tree certificate</span>'
      + '<span class="giving-certificate-name"></span>'
      + '<span class="giving-certificate-amount"></span>'
      + '<span class="giving-certificate-date"></span></span>';
    card.querySelector(".giving-certificate-name").textContent = account.name || "Signrest supporter";
    card.querySelector(".giving-certificate-amount").textContent = tree.total_label;
    card.querySelector(".giving-certificate-date").textContent =
      `Tree ${tree.index} · ${dateOf(tree.completed_at)}`;
    return card;
  }
  function certificates() {
    const box = root.querySelector("[data-certificates]");
    if (!box) return;
    const trees = account.certificates || [];
    if (!trees.length) {
      const empty = el("section", null, "giving-certificate-empty");
      empty.setAttribute("aria-label", "Certificate progress");
      empty.innerHTML = '<div class="certificate-empty-art" aria-hidden="true">'
        + '<span class="certificate-sun"></span><span class="certificate-hill certificate-hill-back"></span>'
        + '<span class="certificate-hill certificate-hill-front"></span>'
        + '<span class="certificate-sapling"><i></i><i></i><b></b></span></div>'
        + '<div class="certificate-empty-copy"><span class="certificate-empty-kicker">A little forest is growing</span>'
        + '<h3>Your first tree certificate is on its way</h3>'
        + '<p>A certificate appears here once ten confirmed donations have grown a full tree.</p>'
        + '<div class="certificate-growth" role="img" aria-label="Certificate progress: 0 of 10 confirmed donations">'
        + Array.from({length:10}, () => '<i></i>').join('') + '</div>'
        + '<span class="certificate-growth-label">10 confirmed donations · 1 full tree</span></div>';
      box.replaceChildren(empty);
      return;
    }
    box.replaceChildren(...trees.map(certificate));
  }
  /* Views of the donor page: the tree home, the log, certificates and collections. */
  const views = new Map(Array.from(root.querySelectorAll("[data-view]"), view => [view.dataset.view, view]));
  const qrForm = root.querySelector("[data-donation-form]");
  function fillQR() {
    if (!qrForm) return;
    const name = qrForm.elements.namedItem("name");
    const email = qrForm.elements.namedItem("email");
    if (name) name.value = account.name || "";
    if (email) email.value = account.email || "";
  }
  /* One card, two payment methods, switched by the capsule at the top. */
  const payTabs = Array.from(root.querySelectorAll("[data-pay-tab]"));
  function showPayPanel(name) {
    payTabs.forEach(tab => {
      const on = tab.dataset.payTab === name;
      tab.classList.toggle("is-on", on);
      tab.setAttribute("aria-selected", String(on));
    });
    root.querySelectorAll("[data-pay-panel]").forEach(panel => {
      panel.hidden = panel.dataset.payPanel !== name;
    });
    if (name === "mmqr") fillQR();
  }
  payTabs.forEach(tab => tab.addEventListener("click", () => showPayPanel(tab.dataset.payTab)));

  /* The tree: one confirmed donation is one stage, ten stages make one tree. */
  let tree = null;
  let previewStage = 0;
  const previousStage = root.querySelector("[data-stage-prev]");
  const nextStage = root.querySelector("[data-stage-next]");
  previousStage?.addEventListener("click", () => showStage(previewStage - 1));
  nextStage?.addEventListener("click", () => showStage(previewStage + 1));

  function showStage(requested) {
    if (!tree) return;
    const earned = Number(tree.stage) || 0;
    const total = Number(tree.stages) || 10;
    previewStage = Math.max(0, Math.min(requested, total));
    const locked = previewStage > earned;
    const holder = root.querySelector("[data-tree]");
    holder.classList.toggle("locked-preview", locked);
    holder.setAttribute("aria-label", `Tree stage ${previewStage} of ${total}${locked ? ", locked" : ""}`);
    window.SignrestTree?.render(holder, previewStage);
    previousStage.disabled = previewStage === 0;
    nextStage.disabled = previewStage === total;
    root.querySelector("[data-tree-lock]").hidden = !locked;
    const dots = root.querySelector("[data-tree-dots]");
    while (dots.children.length < total) dots.append(el("i"));
    Array.from(dots.children).forEach((dot, i) => {
      dot.classList.toggle("is-grown", i < earned);
      dot.classList.toggle("is-preview", i + 1 === previewStage);
    });
    root.querySelector("[data-tree-level]").textContent = locked
      ? "Sorry, youu need to help us first to unlock this level."
      : `${tree.donations_to_next} more to grow a full tree, Fighting!`;
    const claim = root.querySelector("[data-tree-claim]");
    claim.hidden = !tree.claimable || previewStage !== earned;
    claim.textContent = `claim the ${tree.next_tag} tag`;
  }

  function renderTree(state) {
    if (!state) return;
    tree = state;
    showStage(Number(state.stage) || 0);
    const caption = root.querySelector("[data-tree-caption]");
    const collectedTrees = Number(state.trees_collected) || 0;
    if (caption) { caption.hidden = !collectedTrees; caption.textContent = collectedTrees
      ? `${state.trees_collected} tree${state.trees_collected === 1 ? "" : "s"} collected · ${state.confirmed} confirmed donation${state.confirmed === 1 ? "" : "s"}`
      : ""; }
  }
  const claimButton = root.querySelector("[data-tree-claim]");
  if (claimButton) claimButton.addEventListener("click", () => action(claimButton, async () => {
    const data = await api("/api/donations/tree/claim", {method:"POST"});
    renderTree(data.tree);
    say(`Special tag claimed: ${data.claimed_tag}. A new tree starts growing.`);
  }));
  function collections() {
    const box = root.querySelector("[data-collection]");
    if (!box) return;
    const collected = tree ? Number(tree.trees_collected) || 0 : 0;
    const caption = root.querySelector("[data-collections-caption]");
    if (caption) { caption.hidden = !collected; caption.textContent = collected
      ? `${collected} complete tree${collected === 1 ? "" : "s"} · ten confirmed donations grow one`
      : ""; }
    box.classList.toggle("is-empty", !collected);
    if (!collected) {
      const tag = el("figure", null, "giving-tag");
      const paper = el("img");
      paper.src = "/assets/images/paper_mail_bgremove_2.png";
      paper.alt = "";
      paper.setAttribute("aria-hidden", "true");
      tag.append(paper, el("figcaption", "No trees collected yet — your first is growing on the donation page."));
      box.replaceChildren(tag);
      return;
    }
    const cards = [];
    for (let index = 0; index < collected; index += 1) {
      const card = el("div", null, "giving-collected");
      const art = el("div", null, "giving-collected-tree");
      art.dataset.tree = "";
      const frame = el("img");
      frame.dataset.treeFrame = "";
      frame.alt = "";
      frame.hidden = true;
      frame.decoding = "async";
      art.append(frame);
      if (window.SignrestTree) window.SignrestTree.render(art, 10);
      else {
        frame.src = "/assets/images/tree/tree_stage_10.png";
        frame.hidden = false;
      }
      card.append(art, el("span", `tree ${index + 1}`));
      cards.push(card);
    }
    box.replaceChildren(...cards);
  }
  function showView(name) {
    if (!views.has(name)) return;
    views.forEach((view, key) => { view.hidden = key !== name; });
    if (name === "donations") donations();
    if (name === "certificates") certificates();
    if (name === "trees") collections();
  }
  root.querySelectorAll("[data-open-view]").forEach(trigger => {
    trigger.addEventListener("click", () => showView(trigger.dataset.openView));
  });
  if (qrForm) qrForm.onsubmit = event => {
    event.preventDefault();
    action(event.submitter, async () => {
      await api("/api/donations", {method:"POST", body:new FormData(qrForm)});
      qrForm.reset();
      fillQR();
      say("Donation submitted for admin review.");
      showView("donations");
      await load();
    });
  };
  const stripeForm = root.querySelector("[data-stripe-form]");
  if (stripeForm) stripeForm.onsubmit = event => {
    event.preventDefault();
    action(event.submitter, async () => {
      const usd = Number(stripeForm.elements.amount.value);
      if (!(usd >= 1)) throw Error("Enter at least 1 USD.");
      if (usd > 10000) throw Error("Enter at most 10,000 USD.");
      const data = await api("/api/donations/stripe/checkout", {
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({amount:usd.toFixed(2),note:stripeForm.elements.note.value})
      });
      location.assign(data.url);
    });
  };
  /* The snail crawls along the cabinet and thanks the donor every ten seconds. */
  const snail = root.querySelector("[data-snail]");
  if (snail) {
    const bubble = snail.querySelector("[data-snail-bubble]");
    const thanks = [() => `Thanks, ${(account.name || "").trim().split(/\s+/)[0] || "friend"}!`,
      () => "Thanks for caring.", () => "Thanks for the love."];
    let said = 0;
    setInterval(() => {
      bubble.textContent = thanks[said++ % thanks.length]();
      bubble.hidden = false;
      setTimeout(() => { bubble.hidden = true; }, 4500);
    }, 10000);
  }
  function evidenceForm(ident) {
    const form = el("form");
    form.innerHTML = `<h3>Add payment evidence</h3>
      <label>Explanation<textarea name="note" maxlength="4000" rows="3"></textarea></label>
      <label>Up to four JPG, PNG or PDF files (8 MB each)<input type="file" name="files" multiple accept="image/jpeg,image/png,application/pdf"></label>
      <small>You can send this form once. Include a note, files, or both.</small>
      <div><button class="giving-btn primary">Send evidence</button></div>`;
    form.onsubmit = e => {
      e.preventDefault();
      action(e.submitter, async () => {
        const files = form.elements.files.files;
        if (files.length > 4 || [...files].some(f=>f.size > 8*1024*1024)) throw Error("Choose up to four files of 8 MB each.");
        if (!files.length && !form.elements.note.value.trim()) throw Error("Add a note or file first.");
        await api(`/api/donations/${ident}/evidence`, {method:"POST",body:new FormData(form)});
        dialog.close();
        say("Evidence sent for final review.");
        await load();
      });
    };
    return form;
  }
  function reviewForm(row) {
    const form = el("form");
    const initial = row.status === "pending";
    form.innerHTML = `<label>Thank-you message (printed on the voucher and shown in the notification)<textarea rows="2" maxlength="255" name="message" placeholder="Thank you for supporting Signrest."></textarea></label>
      <label>Review reason (used when requesting evidence or rejecting)<textarea rows="2" maxlength="${initial ? 500 : 255}" name="reason"></textarea></label>
      <div class="giving-actions"><button value="confirm" class="giving-btn primary">Confirm donation</button>
      <button value="${initial?"request_evidence":"reject"}" class="giving-btn">${initial?"Request more evidence":"Reject donation"}</button></div>`;
    form.onsubmit = e => {
      e.preventDefault();
      const decision = e.submitter.value;
      const reason = form.elements.reason.value.trim();
      const message = form.elements.message.value.trim();
      action(e.submitter, async () => {
        if (decision !== "confirm" && !reason) throw Error("Add the reason the donor should receive.");
        const data = await api(`/api/admin/donations/${row.donation_id}/review`, {
          method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action:decision,reason,message})
        });
        dialog.close();
        feedback.textContent = data.email_sent ? "Review saved. The donor was notified by email and in Signrest." :
          "Review saved and in-app notification delivered. Email failed. Open the donation under All donations to retry.";
        await load();
      });
    };
    return form;
  }
  function donorReceipt(id, row) {
    const receipt = el("div", null, "checkout-receipt");
    const donorName = el("dl", null, "checkout-donor");
    donorName.append(el("dt", "Donor"), el("dd", row.username || account.name || row.email));
    receipt.append(
      el("strong", amount(row), "checkout-amount"),
      el("span", statusNames[row.status] || row.status, "giving-status"),
      donorName
    );
    if (row.receipt_image) {
      const proofUrl = `/api/donations/${id}/proof/0`;
      const figure = el("figure", null, "receipt-preview");
      const image = el("img");
      image.alt = "Payment screenshot";
      image.hidden = true;
      const state = el("p", "Loading screenshot…");
      image.addEventListener("load", () => {
        image.hidden = false;
        state.remove();
      }, {once:true});
      image.addEventListener("error", () => {
        image.remove();
        state.textContent = "Preview unavailable.";
      }, {once:true});
      image.src = proofUrl + "?preview=1";
      figure.append(el("figcaption", "Payment screenshot"), state, image,
                    link("Open payment screenshot", proofUrl, true));
      receipt.append(figure);
    }
    if (row.voucher_no && row.status === "confirmed") {
      const voucher = link("View voucher", `/api/donations/${id}/voucher`, true);
      voucher.className = "checkout-voucher";
      receipt.append(voucher);
    }
    dialogBody.replaceChildren(receipt);

    // Keep review reasons and the evidence form accessible from the donation inbox link.
    const notes = el("div", null, "giving-receipt-notes");
    if (row.evidence_request_reason) notes.append(el("h3", "Evidence requested"), el("p", row.evidence_request_reason));
    if (row.review_note) notes.append(el("h3", "Review decision"), el("p", row.review_note));
    if (row.evidence_note) notes.append(el("h3", "Your evidence note"), el("p", row.evidence_note));
    if (notes.childElementCount) dialogBody.append(notes);
    const attachments = el("div", null, "giving-actions");
    row.evidence_files.forEach((file, i) => attachments.append(link(file.name, `/api/donations/${id}/proof/${i+1}`, true)));
    if (attachments.childElementCount) dialogBody.append(attachments);
    if (row.status === "awaiting_evidence") dialogBody.append(evidenceForm(id));
  }

  async function detail(id, {checkout = false} = {}) {
    const version = open(checkout ? "Donation confirmation" : "Donation details");
    dialogBody.textContent = "Loading donation…";
    try {
      const row = await api(`/api/donations/${id}`);
      if (version !== dialogVersion || !dialog.open) return;
      if (!admin) {
        donorReceipt(id, row);
        return;
      }
      const info = el("dl");
      const fields = [["Donor",row.username || row.email],["Amount",amount(row)],["Status",statusNames[row.status]],["Payment app",row.mm_provider],["Transaction ID",row.transaction_ref],["Donor note",row.donor_note],["Evidence requested",row.evidence_request_reason],["Donor response",row.evidence_note],["Final reason",row.review_note],["Voucher",row.voucher_no]];
      for (const [key,value] of fields) {
        if (!value) continue;
        const field = el("div");
        field.append(el("dt", key), el("dd", value));
        info.append(field);
      }
      dialogBody.replaceChildren(info);
      const primaryActions = el("div", null, "donation-detail-actions");
      if (row.voucher_no) {
        const voucher = link("View voucher", `/api/donations/${id}/voucher`, true);
        voucher.className = "giving-btn primary";
        primaryActions.append(voucher);
      }
      if (["confirmed","rejected","awaiting_evidence"].includes(row.status)) {
        const resend=button("Resend review email",()=>action(resend,async()=>{
          const data=await api(`/api/admin/donations/${id}/email`,{method:"POST"});
          if(!data.email_sent) throw Error("Email delivery failed. Please check the mail service and try again.");
          resend.textContent="Email sent";
        }));
        primaryActions.append(resend);
      }
      if (row.receipt_image) {
        const receipt = link("Payment screenshot", `/api/donations/${id}/proof/0`, true);
        receipt.className = "giving-btn";
        primaryActions.append(receipt);
      }
      const attachments = el("div",null,"giving-actions");
      row.evidence_files.forEach((f,i)=>attachments.append(link(f.name,`/api/donations/${id}/proof/${i+1}`,true)));
      if (attachments.childElementCount) dialogBody.append(attachments);
      if (primaryActions.childElementCount) dialogBody.append(primaryActions);
      if (row.payment_method==="mm_qr" && ["pending","evidence_received"].includes(row.status)) dialogBody.append(reviewForm(row));
    } catch (err) { if (version === dialogVersion) dialogBody.replaceChildren(alertText(err.message)); }
  }
  const submittedAtFormat = new Intl.DateTimeFormat(undefined, {
    year:"numeric", month:"short", day:"numeric", hour:"numeric", minute:"2-digit", timeZoneName:"short"
  });
  function donorIdentity(row) {
    const name = row.username?.trim() || "Learner";
    const identity = el("div", null, "donation-identity");
    const initial = Array.from(name)[0].toLocaleUpperCase();
    const avatar = el("span", initial, "donation-avatar");
    avatar.setAttribute("aria-hidden", "true");
    if (row.profile_photo) {
      const photo = el("img");
      photo.alt = "";
      photo.width = photo.height = 42;
      const url = URL.parse(row.profile_photo, location.origin);
      if (url && (url.protocol === "https:" || url.origin === location.origin)) {
        photo.addEventListener("error", () => avatar.replaceChildren(initial), {once:true});
        photo.src = url.href;
        avatar.replaceChildren(photo);
      }
    }
    const text = el("div");
    text.append(el("strong", name));
    if (row.created_at) {
      // SQL timestamps without an offset are stored in UTC.
      const stamp = String(row.created_at).replace(/^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d(?:\.\d+)?)$/, "$1T$2Z");
      const submitted = new Date(stamp);
      if (Number.isFinite(submitted.getTime())) {
        const time = el("time", submittedAtFormat.format(submitted));
        time.dateTime = submitted.toISOString();
        text.append(time);
      }
    }
    identity.append(avatar, text);
    return identity;
  }
  function donations() {
    list.replaceChildren();
    for (const row of rows) {
      if (filter && filter.value !== "all" && !(filter.value === "review" ? ["pending","evidence_received"].includes(row.status) : row.status===filter.value)) continue;
      const line=el("article",null,"giving-row");
      if (admin) {
        line.append(donorIdentity(row), el("strong", amount(row), "donation-amount"));
        line.append(el("span",statusNames[row.status],"giving-status"),button("Details",()=>detail(row.donation_id)));
      } else {
        const main=el("div",null,"log-main");
        main.append(el("strong",amount(row)),el("small",`${dateOf(row.created_at)}`));
        const open=el("button","details","log-open");
        open.type="button";
        open.addEventListener("click",()=>detail(row.donation_id));
        line.append(main,el("span",statusNames[row.status],"giving-status"),open);
      }
      list.append(line);
    }
    if (!list.children.length) list.textContent=admin?"No donations in this view.":"Your first donation will appear here.";
  }
  function noticeDate(n) {
    const stamp = String(n.created_at || "").replace(/^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d(?:\.\d+)?)$/, "$1T$2Z");
    return new Date(stamp);
  }

  function matchingNotices() {
    if (!inboxTools?.date.value) return rows;
    const day = new Date(`${inboxTools.date.value}T00:00:00`).toDateString();
    return rows.filter(n => noticeDate(n).toDateString() === day);
  }

  function updateNoticeSelection(shown) {
    if (!inboxTools) return;
    const {date, clearDate, select, selectAll, remove} = inboxTools;
    const allSelected = shown.length > 0 && shown.every(n => selectedNotices.has(n.notification_id));
    date.disabled = clearDate.disabled = deletingNotices;
    clearDate.hidden = !date.value;
    select.textContent = selectingNotices ? "Done" : "Select";
    select.setAttribute("aria-pressed", String(selectingNotices));
    select.disabled = deletingNotices || (!shown.length && !selectingNotices);
    selectAll.hidden = remove.hidden = !selectingNotices;
    selectAll.disabled = deletingNotices || !shown.length;
    selectAll.textContent = allSelected ? "Deselect all" : "Select all";
    remove.disabled = deletingNotices || !selectedNotices.size;
    remove.textContent = selectedNotices.size ? `Delete selected (${selectedNotices.size})` : "Delete selected";
  }

  function setupInboxTools() {
    const controls = el("div", null, "notice-tools");
    const dateRow = el("div", null, "notice-date-filter");
    const label = el("label", "Date");
    const date = el("input");
    date.type = "date";
    date.setAttribute("aria-label", "Notification date");
    label.append(date);
    const clearDate = button("Clear date", () => {
      date.value = "";
      date.focus();
      date.dispatchEvent(new Event("change"));
    });
    clearDate.hidden = true;
    dateRow.append(label, clearDate);

    const actions = el("div", null, "notice-select-actions");
    const select = button("Select", () => {
      selectingNotices = !selectingNotices;
      selectedNotices.clear();
      status.textContent = "";
      notices();
    });
    const selectAll = button("Select all", () => {
      const shown = matchingNotices();
      if (shown.every(n => selectedNotices.has(n.notification_id))) selectedNotices.clear();
      else shown.forEach(n => selectedNotices.add(n.notification_id));
      notices();
    });
    const remove = button("Delete selected", deleteSelectedNotices);
    select.disabled = selectAll.hidden = remove.hidden = true;
    select.setAttribute("aria-pressed", "false");
    actions.append(select, selectAll, remove);
    const status = el("p", null, "notice-selection-status");
    status.setAttribute("role", "status");
    controls.append(dateRow, actions, status);
    list.before(controls);
    date.addEventListener("change", () => {
      selectedNotices.clear();
      noticePage = 0;
      list.scrollTop = 0;
      status.textContent = "";
      notices();
    });
    return {date, clearDate, select, selectAll, remove, status};
  }

  async function deleteSelectedNotices() {
    if (deletingNotices || !selectedNotices.size) return;
    const ids = new Set(selectedNotices);
    const {remove, select, status, date} = inboxTools;
    deletingNotices = true;
    status.textContent = "";
    remove.setAttribute("aria-busy", "true");
    notices();
    let deleted = false;
    try {
      await api("/api/notifications/delete", {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ids:[...ids]}),
      });
      ++inboxRequest;
      rows = rows.filter(n => !ids.has(n.notification_id));
      selectedNotices.clear();
      selectingNotices = false;
      deleted = true;
      status.textContent = ids.size === 1 ? "Notification deleted." : `Deleted ${ids.size} notifications.`;
      window.parent.dispatchEvent(new Event("signrest-inbox-updated"));
    } catch (error) {
      status.textContent = error.message;
    } finally {
      deletingNotices = false;
      remove.removeAttribute("aria-busy");
      notices();
      if (list.getClientRects().length) {
        (deleted ? (select.disabled ? date : select) : remove).focus();
      }
    }
    if (deleted) refreshInbox();
  }

  const inboxTools = adminInbox ? setupInboxTools() : null;

  function notices() {
    const shown = matchingNotices();
    const pages = Math.ceil(shown.length / noticesPerPage);
    noticePage = Math.max(0, Math.min(noticePage, pages - 1));
    let pager = root.querySelector(".notice-pagination");
    if (!pager) {
      pager = el("nav", null, "notice-pagination");
      pager.setAttribute("aria-label", "Notification pages");
      function turnPage(delta) {
        noticePage += delta;
        notices();
        list.scrollTop = 0;
      }
      pager.append(button("Previous", () => turnPage(-1)), el("span"), button("Next", () => turnPage(1)));
      list.after(pager);
    }
    pager.hidden = pages <= 1;
    pager.firstElementChild.disabled = deletingNotices || noticePage === 0;
    pager.lastElementChild.disabled = deletingNotices || noticePage >= pages - 1;
    pager.querySelector("span").textContent = `${noticePage + 1} / ${pages || 1}`;
    const count = root.querySelector(".noti-count");
    if (count) count.textContent = rows.length > 99 ? "99+" : rows.length || "";
    const previous = new Map();
    if (adminInbox) {
      for (const head of list.querySelectorAll(".giving-notice-head")) {
        previous.set(head.getAttribute("aria-controls"), head.getAttribute("aria-expanded") === "true");
      }
    }
    list.replaceChildren();
    const start = noticePage * noticesPerPage;
    for (const n of shown.slice(start, start + noticesPerPage)) {
      const line=el("article",null,n.is_read?"giving-notice":"giving-notice is-unread");
      const bodyId=`giving-notice-${n.notification_id}`;
      const wasOpen = previous.get(bodyId) === true;
      const head=el("button",null,"giving-notice-head");
      head.type="button";
      head.setAttribute("aria-expanded",String(wasOpen));
      head.setAttribute("aria-controls",bodyId);
      head.append(el("span",n.title,"giving-notice-title"),el("span",null,"giving-notice-chevron"),
        el("span",noticeDate(n).toLocaleDateString(undefined,{day:"numeric",month:"short",year:"numeric"}),"giving-notice-date"));
      const panel=el("div",null,"giving-notice-body");
      panel.id=bodyId;
      panel.hidden=!wasOpen;
      panel.append(el("p",n.message));
      function mark() {
        if (n.is_read) return;
        n.is_read=true;
        line.classList.remove("is-unread");
        const shell = mode === "admin-inbox" ? window.parent : window;
        api(`/api/notifications/${n.notification_id}/read`,{method:"POST",keepalive:true})
          .catch(()=>{})
          .finally(()=>shell.dispatchEvent(new Event("signrest-inbox-updated")));
      }
      if (n.reference_id && n.type.startsWith("donation_")) {
        const url=mode==="admin-inbox"?`/admin-dashboard/donations.html?donation=${n.reference_id}`:
          n.has_voucher?`/api/donations/${n.reference_id}/voucher`:`/home?page=donation&donation=${n.reference_id}`;
        const a=link(n.has_voucher?"View voucher":n.type==="donation_awaiting_evidence"?"Add evidence":"View donation",url,!!n.has_voucher);
        a.addEventListener("click",mark);
        const actions=el("div",null,"giving-actions");
        actions.append(a);
        panel.append(actions);
      }
      if (n.reference_id && n.type.startsWith("feedback_")) {
        const url = mode === "admin-inbox" ? `/admin-dashboard/feedback.html?feedback=${n.reference_id}` :
          "/home?page=feedback";
        const a = link(n.type === "feedback_reply" ? "Open your feedback" : "Read and reply", url);
        a.addEventListener("click", mark);
        const actions = el("div", null, "giving-actions");
        actions.append(a);
        panel.append(actions);
      }
      head.addEventListener("click",()=>{
        const expanded=head.getAttribute("aria-expanded")==="true";
        head.setAttribute("aria-expanded",String(!expanded));
        panel.hidden=expanded;
        if (!expanded) mark();
      });
      if (selectingNotices) {
        line.classList.add("is-selecting");
        const checkbox = el("input", null, "notice-checkbox");
        checkbox.type = "checkbox";
        checkbox.checked = selectedNotices.has(n.notification_id);
        checkbox.disabled = deletingNotices;
        checkbox.setAttribute("aria-label", `Select notification: ${n.title}`);
        checkbox.addEventListener("change", () => {
          if (checkbox.checked) selectedNotices.add(n.notification_id);
          else selectedNotices.delete(n.notification_id);
          updateNoticeSelection(shown);
        });
        line.append(checkbox);
      }
      line.append(head,panel);list.append(line);
    }
    if (!shown.length) list.textContent = inboxTools?.date.value ? "No notifications on this date." : "You’re all caught up.";
    updateNoticeSelection(shown);
  }
  async function load() {
    if (inbox) {
      const version = ++inboxRequest;
      const data = await api("/api/notifications");
      if (version !== inboxRequest || !root.isConnected) return;
      rows = data.notifications;
      if (selectingNotices) {
        const available = new Set(rows.map(n => n.notification_id));
        for (const id of selectedNotices) {
          if (!available.has(id)) selectedNotices.delete(id);
        }
      }
      clearTimeout(expiryTimer);
      if (data.refresh_after_ms != null) {
        expiryTimer = setTimeout(refreshInbox, data.refresh_after_ms);
      }
      notices();
    } else {
      account=await api(admin?"/api/admin/donations":"/api/donations");
      rows=account.donations;
      if (!admin) renderTree(account.tree);
      donations();
    }
  }
  if (filter) filter.onchange=donations;
  // account_realtime.js announces a submitted or reviewed donation; reload the list
  // (never under an open dialog, which may hold a form the reader is filling in).
  function refreshDonations() {
    if (inbox || busy || !root.isConnected || dialog?.open) return;
    load().catch(()=>{});
  }
  window.addEventListener("signrest-donations-changed", refreshDonations);
  function refreshInbox() {
    if (!inbox || !root.isConnected || dialog?.open || document.hidden || (root.hasAttribute("popover") && !root.matches(":popover-open"))) return;
    load().catch(()=>{});
  }
  window.addEventListener("signrest-notification", refreshInbox);
  document.addEventListener("visibilitychange", refreshInbox);
  window.addEventListener("message", event => {
    if (event.origin !== location.origin || event.source !== window.parent) return;
    if (event.data && event.data.type === "signrest-admin-notification") refreshInbox();
    if (event.data && event.data.type === "signrest-admin-donation") refreshDonations();
  });
  async function init() {
    if (donor) { showView("cabinet"); showPayPanel("mmqr"); }
    try {
      await load();
      if (!root.isConnected) return;
      const url = new URL(location.href);
      const outcome = url.searchParams.get("stripe");
      const id = url.searchParams.get("donation");
      if (donor && outcome) {
        url.searchParams.delete("stripe");
        url.searchParams.delete("donation");
        history.replaceState(history.state, "", url);
        if (outcome === "success" && id && /^\d+$/.test(id)) {
          await detail(id, {checkout:true});
        } else if (outcome === "success") {
          say("Payment received. You can find your voucher in Certificates.");
        } else if (outcome === "cancelled") {
          say("Stripe checkout was cancelled. Nothing was charged.");
        } else if (outcome === "error") {
          say("The Stripe payment could not be confirmed yet. Check your donations log in a moment.");
        }
      } else if (!inbox && id && /^\d+$/.test(id)) {
        await detail(id);
      }
    } catch(err) {
      root.querySelector(".giving-tree")?.setAttribute("aria-busy","false");
      const target = donor ? feedback : list;
      target.replaceChildren(alertText(err.message),button("Retry",init));
    }
  }
  if (root.hasAttribute("popover")) {
    root.addEventListener("toggle", event => {
      if (event.newState === "open") {
        noticePage = 0;
        list.textContent = "Loading notifications…";
        init();
      }
    });
  } else {
    init();
  }
})();
