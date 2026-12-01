const state = {
  chats: loadChats(),
  activeId: localStorage.getItem("rag-active") || null,
  streaming: false,
  controller: null,
  status: null,
  documentTask: "",
  documentError: "",
  theme: localStorage.getItem("rag-theme") || "light",
  documentsOnly: localStorage.getItem("rag-mode") === "documents",
};

const els = {
  list: document.getElementById("chat-list"),
  thread: document.getElementById("thread"),
  empty: document.getElementById("empty"),
  input: document.getElementById("input"),
  composer: document.getElementById("composer"),
  send: document.getElementById("send"),
  stop: document.getElementById("stop"),
  docs: document.getElementById("doc-list"),
  kb: document.getElementById("kb-status"),
  model: document.getElementById("model-label"),
  sidebar: document.getElementById("sidebar"),
  scrim: document.getElementById("scrim"),
  openSidebar: document.getElementById("open-sidebar"),
  closeSidebar: document.getElementById("close-sidebar"),
  activeTitle: document.getElementById("active-title"),
  theme: document.getElementById("theme"),
  fileInput: document.getElementById("file-input"),
  dropZone: document.getElementById("drop-zone"),
  rebuild: document.getElementById("rebuild"),
};

function loadChats() {
  try {
    const saved = JSON.parse(localStorage.getItem("rag-chats") || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function saveChats() {
  localStorage.setItem("rag-chats", JSON.stringify(state.chats));
  if (state.activeId) localStorage.setItem("rag-active", state.activeId);
  else localStorage.removeItem("rag-active");
}

function activeChat() {
  return state.chats.find((chat) => chat.id === state.activeId) || null;
}

function ensureChat() {
  let chat = activeChat();
  if (chat) return chat;
  chat = { id: crypto.randomUUID(), title: "New chat", messages: [] };
  state.chats.unshift(chat);
  state.activeId = chat.id;
  saveChats();
  return chat;
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdown(value) {
  const escaped = escapeHtml(value || "");
  const withCode = escaped.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
  return withCode
    .split(/\n{2,}/)
    .map((block) => {
      if (block.startsWith("<pre>")) return block;
      const lines = block.split("\n").map((line) => {
        if (line.startsWith("- ") || line.startsWith("* ")) {
          return `<li>${inline(line.slice(2))}</li>`;
        }
        return inline(line);
      });
      if (lines.every((line) => line.startsWith("<li>"))) return `<ul>${lines.join("")}</ul>`;
      return `<p>${lines.join("<br>")}</p>`;
    })
    .join("");
}

function inline(text) {
  return text
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function renderChats() {
  els.list.innerHTML = "";
  els.activeTitle.textContent = activeChat()?.title || "New chat";
  if (!state.chats.length) {
    const empty = document.createElement("p");
    empty.className = "history-empty";
    empty.textContent = "No conversations yet.";
    els.list.append(empty);
  }
  for (const chat of state.chats) {
    const row = document.createElement("div");
    row.className = `chat-item${chat.id === state.activeId ? " active" : ""}`;
    const title = document.createElement("button");
    title.type = "button";
    title.className = "chat-title";
    title.setAttribute("aria-current", chat.id === state.activeId ? "true" : "false");
    title.textContent = chat.title || "New chat";
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Delete chat");
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      state.chats = state.chats.filter((item) => item.id !== chat.id);
      if (state.activeId === chat.id) state.activeId = state.chats[0]?.id || null;
      saveChats();
      render();
    });
    row.append(title, remove);
    title.addEventListener("click", () => {
      state.activeId = chat.id;
      saveChats();
      closeSidebar();
      render();
    });
    els.list.append(row);
  }
}

function renderThread() {
  const chat = activeChat();
  const messages = chat?.messages || [];
  els.empty.hidden = messages.length > 0;
  els.thread.querySelectorAll(".message-wrap").forEach((node) => node.remove());
  for (const message of messages) {
    const wrap = document.createElement("article");
    wrap.className = `message-wrap ${message.role}`;
    if (message.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = message.content;
      wrap.append(bubble);
    } else {
      const body = document.createElement("div");
      body.className = `assistant-body${message.error ? " error-text" : ""}`;
      body.innerHTML = message.error ? escapeHtml(message.content) : renderMarkdown(message.content);
      wrap.append(body);
      if (message.sources?.length) {
        const sources = document.createElement("div");
        sources.className = "sources";
        for (const source of message.sources) {
          const pill = document.createElement("span");
          pill.textContent = source;
          sources.append(pill);
        }
        wrap.append(sources);
      }
    }
    els.thread.append(wrap);
  }
  if (messages.length) els.thread.scrollTop = els.thread.scrollHeight;
}

function renderDocs() {
  const status = state.status;
  els.docs.innerHTML = "";
  els.rebuild.disabled = Boolean(state.documentTask);
  els.fileInput.disabled = Boolean(state.documentTask);
  const activity = state.documentTask || state.documentError;
  if (!status) {
    els.kb.textContent = activity || "Checking the knowledge base…";
    return;
  }
  if (activity) els.kb.textContent = activity;
  else if (status.indexing) els.kb.textContent = "Indexing documents…";
  else if (status.error) els.kb.textContent = status.error;
  else if (!status.documents.length) els.kb.textContent = "No documents yet.";
  else els.kb.textContent = `${status.documents.length} file(s) · ${status.chunk_count ?? 0} chunks`;
  els.model.textContent = status.model || "";
  els.model.hidden = !status.model;

  for (const doc of status.documents) {
    const item = document.createElement("li");
    item.className = "doc-row";
    const main = document.createElement("button");
    main.className = "doc-main";
    main.type = "button";
    main.disabled = Boolean(state.documentTask);
    main.innerHTML = `<strong></strong><span class="doc-meta">Summarize</span>`;
    main.querySelector("strong").textContent = doc.name;
    main.addEventListener("click", () => summarize(doc.name));
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.type = "button";
    remove.disabled = Boolean(state.documentTask);
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${doc.name}`);
    remove.addEventListener("click", () => removeDocument(doc.name));
    item.append(main, remove);
    els.docs.append(item);
  }
}

function renderMode() {
  const flexible = !state.documentsOnly;
  document.getElementById("mode-flexible").classList.toggle("active", flexible);
  document.getElementById("mode-docs").classList.toggle("active", !flexible);
  document.getElementById("mode-flexible").setAttribute("aria-pressed", String(flexible));
  document.getElementById("mode-docs").setAttribute("aria-pressed", String(!flexible));
  document.getElementById("empty-copy").textContent = flexible
    ? "Chat normally, or ask about the files in your knowledge base."
    : "Answers come only from the files in your knowledge base.";
  document.getElementById("footnote").textContent = flexible
    ? "Flexible mode can chat freely and uses your files when they help."
    : "Documents only asks Gemini to answer from retrieved passages.";
  els.input.placeholder = flexible ? "Message RAG Chat" : "Ask about your documents";
}

function setMode(documentsOnly) {
  state.documentsOnly = documentsOnly;
  localStorage.setItem("rag-mode", documentsOnly ? "documents" : "flexible");
  renderMode();
}

function render() {
  renderChats();
  renderThread();
  renderDocs();
  renderMode();
  els.send.disabled = state.streaming || !els.input.value.trim();
  els.stop.hidden = !state.streaming;
  els.send.hidden = state.streaming;
}

async function refreshStatus() {
  if (state.documentTask) return;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("Could not load status.");
    const status = await response.json();
    if (!state.documentTask) state.status = status;
  } catch {
    state.status = { ready: false, indexing: false, error: "Cannot reach the server.", documents: [], model: "" };
  }
  renderDocs();
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message || state.streaming) return;
  const chat = ensureChat();
  if (chat.title === "New chat") chat.title = message.slice(0, 42);
  const history = chat.messages
    .filter((item) => !item.error)
    .slice(-8)
    .map((item) => ({ role: item.role, content: item.content }));
  const assistant = { role: "assistant", content: "", sources: [] };
  chat.messages.push({ role: "user", content: message }, assistant);
  els.input.value = "";
  resizeInput();
  state.streaming = true;
  state.controller = new AbortController();
  saveChats();
  render();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history,
        documents_only: state.documentsOnly,
      }),
      signal: state.controller.signal,
    });
    if (!response.ok || !response.body) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "The request failed.");
    }
    await readStream(response, assistant);
  } catch (error) {
    if (error.name !== "AbortError") {
      assistant.error = true;
      assistant.content = assistant.content || error.message || "Answer generation failed.";
    } else if (!assistant.content) {
      assistant.content = "Stopped.";
    }
  } finally {
    state.streaming = false;
    state.controller = null;
    saveChats();
    render();
  }
}

async function readStream(response, assistant) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const line = part.split("\n").find((item) => item.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.type === "sources") assistant.sources = event.sources || [];
      if (event.type === "token") assistant.content += event.text;
      if (event.type === "error") {
        assistant.error = true;
        assistant.content = event.message;
      }
      saveChats();
      renderThread();
    }
  }
}

async function summarize(name) {
  const chat = ensureChat();
  chat.messages.push({ role: "user", content: `Summarize ${name}` });
  const assistant = { role: "assistant", content: "Summarizing…" };
  chat.messages.push(assistant);
  if (chat.title === "New chat") chat.title = `Summary: ${name}`.slice(0, 42);
  saveChats();
  render();
  try {
    const response = await fetch(`/api/documents/${encodeURIComponent(name)}/summarize`, { method: "POST" });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || "Summary failed.");
    assistant.content = body.summary;
  } catch (error) {
    assistant.error = true;
    assistant.content = error.message;
  }
  saveChats();
  render();
}

async function removeDocument(name) {
  if (!confirm(`Remove ${name} from the knowledge base?`)) return;
  await updateDocuments("Removing document…", `/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
}

async function uploadFiles(fileList) {
  const data = new FormData();
  for (const file of fileList) data.append("files", file);
  await updateDocuments("Uploading and indexing…", "/api/documents", { method: "POST", body: data });
}

async function updateDocuments(label, url, options) {
  if (state.documentTask) return;
  state.documentTask = label;
  state.documentError = "";
  renderDocs();
  try {
    const response = await fetch(url, options);
    const body = await response.json();
    if (!response.ok) {
      throw new Error(typeof body.detail === "string" ? body.detail : "Document request failed.");
    }
    state.status = body.status || body;
  } catch (error) {
    state.documentError = error.message || "Document request failed.";
  } finally {
    state.documentTask = "";
    renderDocs();
  }
}

function resizeInput() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 180)}px`;
}

function closeSidebar() {
  const wasOpen = els.sidebar.classList.contains("open");
  els.sidebar.classList.remove("open");
  els.openSidebar.setAttribute("aria-expanded", "false");
  if (wasOpen && els.openSidebar.offsetWidth) els.openSidebar.focus();
}

function renderTheme() {
  const dark = state.theme === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  els.theme.textContent = dark ? "☀" : "☾";
  els.theme.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
}

document.getElementById("new-chat").addEventListener("click", () => {
  const chat = { id: crypto.randomUUID(), title: "New chat", messages: [] };
  state.chats.unshift(chat);
  state.activeId = chat.id;
  saveChats();
  closeSidebar();
  render();
  els.input.focus();
});

els.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(els.input.value);
});

els.input.addEventListener("input", () => {
  resizeInput();
  els.send.disabled = state.streaming || !els.input.value.trim();
});

els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage(els.input.value);
  }
});

els.stop.addEventListener("click", () => state.controller?.abort());

els.fileInput.addEventListener("change", (event) => {
  if (event.target.files?.length) uploadFiles(event.target.files);
  event.target.value = "";
});

els.rebuild.addEventListener("click", () => {
  updateDocuments("Rebuilding the index…", "/api/index/rebuild", { method: "POST" });
});

els.dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!state.documentTask) els.dropZone.classList.add("dragging");
});
els.dropZone.addEventListener("dragleave", (event) => {
  if (!els.dropZone.contains(event.relatedTarget)) els.dropZone.classList.remove("dragging");
});
els.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  els.dropZone.classList.remove("dragging");
  if (event.dataTransfer.files.length) uploadFiles(event.dataTransfer.files);
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

document.getElementById("mode-flexible").addEventListener("click", () => setMode(false));
document.getElementById("mode-docs").addEventListener("click", () => setMode(true));

els.openSidebar.addEventListener("click", () => {
  els.sidebar.classList.add("open");
  els.openSidebar.setAttribute("aria-expanded", "true");
  els.closeSidebar.focus();
});
els.closeSidebar.addEventListener("click", closeSidebar);
els.scrim.addEventListener("click", closeSidebar);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeSidebar();
});
els.theme.addEventListener("click", () => {
  state.theme = state.theme === "dark" ? "light" : "dark";
  localStorage.setItem("rag-theme", state.theme);
  renderTheme();
});

renderTheme();
render();
refreshStatus();
setInterval(refreshStatus, 4000);
