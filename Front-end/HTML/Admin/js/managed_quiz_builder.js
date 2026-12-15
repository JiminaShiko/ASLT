/* Draft-only builder for the shared quiz tables. */
(() => {
  const byId = (id) => document.getElementById(id);
  const dialog = byId("managedQuizDialog");
  if (!dialog) return;
  const list = byId("managedQuizList");
  const loading = byId("quizLoading");
  const skeletonRow = loading.querySelector(".quiz-skeleton-row");
  skeletonRow.after(skeletonRow.cloneNode(true), skeletonRow.cloneNode(true));
  const count = byId("quizCount");
  const rowTemplate = byId("quizRow");
  const editor = byId("managedQuizEditor");
  const questionsEl = byId("managedQuizQuestions");
  const save = byId("managedQuizSave");
  const publish = byId("managedQuizPublish");
  const message = byId("managedQuizMessage");
  const pager = byId("quizPager");
  const pagerInfo = byId("quizPageInfo");
  const pagerPrev = byId("quizPrev");
  const pagerNext = byId("quizNext");
  const draftDialog = byId("moveToDraftDialog");
  const draftName = byId("moveToDraftName");
  const draftCancel = byId("moveToDraftCancel");
  const draftConfirm = byId("moveToDraftConfirm");
  const PAGE_SIZE = 8;
  let quizzes = [];
  let page = 1;
  let quiz = null;
  let pendingDraft = null;

  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  const imageValues = (value) => Array.isArray(value) ? value : String(value || "").split(/\r?\n/).map((url) => url.trim()).filter(Boolean);
  const choice = () => ({kind: "multiple_choice", text: "", media_type: "text", media_url: "", options: Array.from({length: 4}, () => ({type: "text", value: ""})), correct: 0});
  const camera = () => ({kind: "camera", text: "", media_type: "text", media_url: "", target_category: "asl", target_item_key: ""});
  const types = (selected) => ["text", "image", "video"].map((type) => `<option value="${type}" ${type === selected ? "selected" : ""}>${type}</option>`).join("");
  const uploadControl = (target, type) => `<span><button type="button" class="q-btn ghost" data-upload="${target}">Upload ${type === "image" ? "images" : type}</button><input type="file" hidden data-upload-file="${target}" ${type === "image" ? "multiple" : ""} accept="${type === "image" ? "image/png,image/jpeg,image/webp,image/gif" : "video/mp4,video/webm"}"></span>`;
  const mediaField = (target, type, value, label) => {
    const field = target === "prompt" ? "media_url" : target;
    return type === "image"
      ? `<label>${label} image URLs in display order (one per line)<textarea data-field="${field}" maxlength="5000">${esc(imageValues(value).join("\n"))}</textarea>${uploadControl(target, type)}</label>`
      : `<label>${label} URL<input data-field="${field}" value="${esc(value)}" maxlength="500" placeholder="https://…">${uploadControl(target, type)}</label>`;
  };

  async function request(path, method = "GET", body) {
    const response = await fetch(`/api/admin/quiz/managed-quizzes${path}`, {
      method, credentials: "same-origin", headers: {"Accept":"application/json", "X-Signrest-Request":"admin", ...(body ? {"Content-Type":"application/json"} : {})},
      body: body ? JSON.stringify(body) : undefined
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.detail || data.error || `Request failed (${response.status}).`);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function renderQuestions() {
    questionsEl.innerHTML = quiz.questions.map((q, index) => `
      <article class="builder-question" data-question="${index}">
        <div class="q-actions"><h3>${index + 1}. ${q.kind === "camera" ? "Live camera" : "Multiple choice"}</h3><button type="button" class="q-btn ghost" data-remove="${index}">Remove</button></div>
        <label>Question text<input data-field="text" value="${esc(q.text)}" maxlength="4000"></label>
        <label>Question media type<select data-field="media_type">${types(q.media_type)}</select></label>
        ${q.media_type !== "text" ? mediaField("prompt", q.media_type, q.media_url, "Question") : ""}
        ${q.kind === "camera" ? `
          <label>Model category<select data-field="target_category"><option value="asl" ${q.target_category === "asl" ? "selected" : ""}>Alphabet</option><option value="wlasl" ${q.target_category === "wlasl" ? "selected" : ""}>Word</option></select></label>
          <label>Target letter or supported word<input data-field="target_item_key" value="${esc(q.target_item_key)}" maxlength="100"></label>` : `
          <div>Four answer options — select the correct one</div>
          ${q.options.map((option, n) => `<div class="builder-option"><select data-option-type="${n}" aria-label="Option ${n + 1} type">${types(option.type)}</select><div>${option.type === "image" ? `<textarea data-option-value="${n}" maxlength="5000" placeholder="Images in display order, one per line" aria-label="Option ${n + 1} images">${esc(imageValues(option.value).join("\n"))}</textarea>${uploadControl(String(n), option.type)}` : `<input data-option-value="${n}" value="${esc(option.value)}" maxlength="500" placeholder="Text or media URL" aria-label="Option ${n + 1}">${option.type !== "text" ? uploadControl(String(n), option.type) : ""}`}</div><label><input type="radio" name="correct-${index}" data-correct="${n}" ${q.correct === n ? "checked" : ""}> Correct</label></div>`).join("")}`}
      </article>`).join("");
  }

  function showListMessage(text) {
    const note = document.createElement("p");
    note.className = "library-message";
    note.textContent = text;
    list.replaceChildren(note);
    count.textContent = "";
    pager.hidden = true;
  }

  function renderPager(pages, total) {
    pager.hidden = total <= PAGE_SIZE;
    if (pager.hidden) { pagerInfo.textContent = ""; return; }
    pagerInfo.textContent = `Page ${page} of ${pages}`;
    pagerPrev.disabled = page <= 1;
    pagerNext.disabled = page >= pages;
    pagerPrev.onclick = () => { page -= 1; renderList(); };
    pagerNext.onclick = () => { page += 1; renderList(); };
  }

  function quizRow(item) {
    const row = rowTemplate.content.firstElementChild.cloneNode(true);
    row.dataset.title = item.title.toLowerCase();
    row.querySelector("h3").textContent = item.title;
    row.querySelector(".quiz-length").textContent = `${item.question_count} ${item.question_count === 1 ? "question" : "questions"}`;
    const badge = row.querySelector(".quiz-status");
    badge.textContent = item.status === "active" ? "Published" : item.status;
    badge.classList.toggle("published", item.status === "active");
    const editButton = row.querySelector("[data-edit-quiz]");
    editButton.setAttribute("aria-label", `Edit quiz, ${item.title}`);
    editButton.addEventListener("click", async () => {
      editButton.disabled = true; editButton.setAttribute("aria-busy", "true"); editButton.innerHTML = '<span class="builder-spinner" aria-hidden="true"></span>Loading';
      try { const data = await request(`/${item.quiz_id}`); openEditor(data.item); dialog.showModal(); }
      catch (error) { showListMessage(error.message); }
      finally { editButton.disabled = false; editButton.removeAttribute("aria-busy"); editButton.textContent = "Edit quiz"; }
    });
    if (item.status === "active" || item.has_activity) {
      const statusButton = row.querySelector("[data-change-status]");
      statusButton.hidden = false;
      if (item.status === "active") {
        statusButton.textContent = "Move to draft";
        statusButton.setAttribute("aria-label", `Move ${item.title} to draft`);
        statusButton.addEventListener("click", () => confirmMoveToDraft(item, statusButton));
      } else {
        statusButton.textContent = "Publish quiz";
        statusButton.setAttribute("aria-label", `Publish ${item.title}`);
        statusButton.addEventListener("click", () => publishQuiz(item, statusButton));
      }
    }
    return row;
  }

  function renderList() {
    const query = byId("search").value.trim().toLowerCase();
    const visible = quizzes.filter((item) => item.title.toLowerCase().includes(query));
    const pages = Math.max(1, Math.ceil(visible.length / PAGE_SIZE));
    page = Math.min(Math.max(1, page), pages);
    count.textContent = query ? `${visible.length} of ${quizzes.length}` : `${quizzes.length} ${quizzes.length === 1 ? "quiz" : "quizzes"}`;
    if (!visible.length) {
      showListMessage(quizzes.length ? "No quizzes match your search." : "No quizzes yet. Create a quiz to get started.");
    } else {
      const start = (page - 1) * PAGE_SIZE;
      list.replaceChildren(...visible.slice(start, start + PAGE_SIZE).map(quizRow));
    }
    renderPager(pages, visible.length);
  }

  function filterList() {
    page = 1;
    renderList();
  }

  async function loadList() {
    count.textContent = "";
    pager.hidden = true;
    list.replaceChildren(loading);
    try {
      const data = await request("");
      quizzes = data.items;
      renderList();
    } catch (error) { showListMessage(error.message); }
  }

  let toastTimer;
  function showToast(text) {
    const toast = byId("toast");
    toast.textContent = text;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 2200);
  }

  function confirmMoveToDraft(item, button) {
    pendingDraft = { item, button };
    draftName.textContent = item.title;
    draftDialog.showModal();
  }

  async function publishQuiz(item, button) {
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.textContent = "Publishing...";
    try {
      await request(`/${item.quiz_id}/status`, "PATCH", { status: "active" });
      showToast("Quiz published.");
      await loadList();
    } catch (error) {
      showToast(error.message);
    } finally {
      button.disabled = false;
      button.removeAttribute("aria-busy");
      button.textContent = "Publish quiz";
    }
  }

  async function moveToDraft() {
    if (!pendingDraft) return;
    const { item, button } = pendingDraft;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    draftCancel.disabled = true;
    draftConfirm.disabled = true;
    draftConfirm.textContent = "Moving...";
    try {
      await request(`/${item.quiz_id}/status`, "PATCH", { status: "draft" });
      pendingDraft = null;
      draftDialog.close();
      showToast("Quiz moved to draft.");
      await loadList();
    } catch (error) {
      pendingDraft = null;
      draftDialog.close();
      showToast(error.message);
    } finally {
      button.disabled = false;
      button.removeAttribute("aria-busy");
      draftCancel.disabled = false;
      draftConfirm.disabled = false;
      draftConfirm.textContent = "Move to draft";
    }
  }

  draftCancel.addEventListener("click", () => {
    pendingDraft = null;
    draftDialog.close();
  });
  draftConfirm.addEventListener("click", moveToDraft);
  draftDialog.addEventListener("cancel", (event) => {
    if (draftConfirm.disabled) event.preventDefault();
    else pendingDraft = null;
  });
  draftDialog.addEventListener("click", (event) => {
    if (event.target === draftDialog && !draftConfirm.disabled) {
      pendingDraft = null;
      draftDialog.close();
    }
  });

  function syncEditorLock() {
    const locked = Boolean(quiz.edit_error);
    editor.disabled = save.disabled = publish.disabled = locked;
    publish.hidden = locked;
    dialog.querySelector(".builder-hint").hidden = locked;
  }

  function openEditor(item) {
    quiz = item;
    byId("managedQuizName").value = item.title || "";
    byId("managedQuizDescription").value = item.description || "";
    message.textContent = quiz.edit_error || "";
    editor.hidden = false; save.hidden = false; publish.hidden = false;
    renderQuestions();
    syncEditorLock();
  }

  byId("managedBuilderOpen").addEventListener("click", () => { openEditor({title:"", description:"", status:"draft", questions:[]}); dialog.showModal(); });
  byId("search").addEventListener("input", filterList);
  byId("managedQuizClose").addEventListener("click", () => dialog.close());
  byId("managedQuizCancel").addEventListener("click", () => dialog.close());
  byId("managedQuizNew").addEventListener("click", () => openEditor({title:"", description:"", status:"draft", questions:[]}));
  byId("managedAddChoice").addEventListener("click", () => { quiz.questions.push(choice()); renderQuestions(); });
  byId("managedAddCamera").addEventListener("click", () => { quiz.questions.push(camera()); renderQuestions(); });
  questionsEl.addEventListener("input", (event) => {
    const card = event.target.closest("[data-question]");
    if (!card || !quiz) return;
    const q = quiz.questions[Number(card.dataset.question)];
    const field = event.target.dataset.field;
    if (field === "media_type") {
      if (q.media_type === "image" && event.target.value !== "image" && Array.isArray(q.media_url)) q.media_url = q.media_url[0] || "";
      q.media_type = event.target.value;
    } else if (field) q[field] = field === "media_url" && q.media_type === "image" ? imageValues(event.target.value) : event.target.value;
    if (event.target.dataset.optionValue !== undefined) {
      const option = q.options[Number(event.target.dataset.optionValue)];
      option.value = option.type === "image" ? imageValues(event.target.value) : event.target.value;
    }
    if (event.target.dataset.optionType !== undefined) {
      const option = q.options[Number(event.target.dataset.optionType)];
      if (option.type === "image" && event.target.value !== "image" && Array.isArray(option.value)) option.value = option.value[0] || "";
      option.type = event.target.value;
    }
    if (event.target.dataset.correct !== undefined) q.correct = Number(event.target.dataset.correct);
    if (field === "media_type" || event.target.dataset.optionType !== undefined) renderQuestions();
  });
  questionsEl.addEventListener("click", (event) => {
    const upload = event.target.closest("[data-upload]");
    if (upload) { upload.parentElement.querySelector("[data-upload-file]").click(); return; }
    const button = event.target.closest("[data-remove]");
    if (button && quiz) { quiz.questions.splice(Number(button.dataset.remove), 1); renderQuestions(); }
  });
  questionsEl.addEventListener("change", async (event) => {
    const input = event.target.closest("[data-upload-file]");
    if (!input || !input.files.length || !quiz) return;
    const card = input.closest("[data-question]");
    const question = quiz.questions[Number(card.dataset.question)];
    const target = input.dataset.uploadFile;
    const button = input.parentElement.querySelector("[data-upload]");
    const previous = button.textContent;
    const files = Array.from(input.files);
    save.disabled = true; publish.disabled = true; button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.innerHTML = '<span class="builder-spinner" aria-hidden="true"></span>Uploading';
    message.textContent = "";
    let uploaded = false;
    try {
      for (const file of files) {
        const form = new FormData();
        form.append("file", file);
        const response = await fetch("/api/admin/quiz/media", { method:"POST", credentials:"same-origin", headers:{"X-Signrest-Request":"admin"}, body:form });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || "Upload failed.");
        if (!quiz.questions.includes(question)) return;
        if (target === "prompt") {
          if (question.media_type !== data.type) throw new Error("The uploaded file does not match the selected media type.");
          question.media_url = data.type === "image" ? [...imageValues(question.media_url), data.url] : data.url;
        } else {
          const option = question.options[Number(target)];
          if (!option || option.type !== data.type) throw new Error("The uploaded file does not match the selected media type.");
          option.value = data.type === "image" ? [...imageValues(option.value), data.url] : data.url;
        }
        uploaded = true;
      }
    } catch (error) { message.textContent = error.message; }
    finally {
      if (uploaded) renderQuestions();
      syncEditorLock();
      button.disabled = false; button.removeAttribute("aria-busy"); button.textContent = previous;
    }
  });
  async function saveQuiz(status, button) {
    if (!quiz || button.disabled) return;
    quiz.title = byId("managedQuizName").value;
    quiz.description = byId("managedQuizDescription").value;
    quiz.status = status;
    save.disabled = true; publish.disabled = true; button.setAttribute("aria-busy", "true");
    button.innerHTML = '<span class="builder-spinner" aria-hidden="true"></span>Saving';
    message.textContent = "";
    try {
      const result = await request(quiz.quiz_id ? `/${quiz.quiz_id}` : "", quiz.quiz_id ? "PUT" : "POST", quiz);
      quiz.quiz_id = result.quiz_id;
      message.textContent = status === "active" ? "Quiz published." : "Draft saved.";
      await loadList();
      if (status === "active") dialog.close();
    } catch (error) {
      if (error.status === 409) quiz.edit_error = error.message;
      message.textContent = error.message;
      message.scrollIntoView({block: "nearest"});
    } finally {
      syncEditorLock();
      button.removeAttribute("aria-busy");
      save.textContent = "Save draft";
      publish.textContent = "Publish quiz";
    }
  }
  dialog.addEventListener("mousedown", (event) => {
    if (event.target === dialog && (!save.disabled || quiz?.edit_error)) dialog.close();
  });
  save.addEventListener("click", () => saveQuiz("draft", save));
  publish.addEventListener("click", () => saveQuiz("active", publish));
  // Another administrator published, edited or removed a quiz: reload the library here
  // too, but never wipe an editor that is open on this screen.
  function reloadFromServer() {
    if (!dialog.open) loadList();
  }
  window.addEventListener("signrest-quizzes-changed", reloadFromServer);
  window.addEventListener("message", (event) => {
    if (event.origin !== window.location.origin) return;
    if (event.data && event.data.type === "signrest-admin-quiz") reloadFromServer();
  });

  window.adminPageReady = loadList();
})();
