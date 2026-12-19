// DocuMind frontend: plain JavaScript, talks to the FastAPI backend on the same origin.

const API = ""; // same origin; set to "http://localhost:8000" if you serve this folder elsewhere
const $ = (sel) => document.querySelector(sel);
const thread = $("#thread");
const icon = (name) => `<svg class="i"><use href="#i-${name}"/></svg>`;

// crypto.randomUUID() only exists in secure contexts (https or localhost): when the
// page is opened by IP (http://192.168.x.x:8000) it is undefined, so build a v4 UUID.
function newId() {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  const bytes = new Uint8Array(16);
  if (c && typeof c.getRandomValues === "function") c.getRandomValues(bytes);
  else for (let i = 0; i < 16; i++) bytes[i] = Math.floor(Math.random() * 256);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

const DOCS_HINT = `<li class="hint">Drop PDF, DOCX, TXT or Markdown files anywhere</li>`;

// Conversations are listed in this browser only: [{ id, title }]
let chats = JSON.parse(localStorage.getItem("documind-chats") || "[]");
let sessionId = localStorage.getItem("documind-session") || newId();

const escape = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

async function api(path, options = {}) {
  const res = await fetch(API + path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `The server answered ${res.status}`);
  return data;
}

// Small Markdown renderer for answers: paragraphs, bullet/numbered lists, headings, bold.
function markdown(text) {
  const inline = (s) => escape(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  let out = "", list = null;
  const closeList = () => { if (list) { out += `</${list}>`; list = null; } };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*•]\s+(.*)/), numbered = line.match(/^\s*\d+[.)]\s+(.*)/), head = line.match(/^#{1,4}\s+(.*)/);
    const item = bullet || numbered;
    if (item) {
      const type = bullet ? "ul" : "ol";
      if (list !== type) { closeList(); out += `<${type}>`; list = type; }
      out += `<li>${inline(item[1])}</li>`;
    } else {
      closeList();
      if (head) out += `<p><strong>${inline(head[1])}</strong></p>`;
      else if (line.trim()) out += `<p>${inline(line)}</p>`;
    }
  }
  closeList();
  return out;
}

// ---------- conversations list ----------

function saveChats() {
  localStorage.setItem("documind-chats", JSON.stringify(chats));
  localStorage.setItem("documind-session", sessionId);
  renderChats();
}

function renderChats() {
  $("#chats").innerHTML = chats.length
    ? chats.map((c) => `<li data-id="${c.id}" class="${c.id === sessionId ? "current" : ""}">${icon("chat")}<span dir="auto">${escape(c.title)}</span></li>`).join("")
    : `<li class="hint">Your questions will appear here</li>`;
}

function startChat(id = newId()) {
  sessionId = id;
  thread.innerHTML = "";
  $("#welcome").hidden = false;
  saveChats();
}

async function openChat(id) {
  startChat(id);
  $("#app").classList.remove("open");
  try {
    const messages = await api(`/chat/history/${id}`);
    let question = "";
    for (const m of messages) {
      if (m.role === "user") question = m.content;
      else fillAnswer(addTurn(question), m, question);
    }
  } catch { /* nothing stored yet */ }
}

// ---------- conversation ----------

function addTurn(question) {
  $("#welcome").hidden = true;
  const li = document.createElement("li");
  li.className = "turn";
  li.innerHTML = `<div class="q"><span class="avatar">${icon("user")}</span><p dir="auto">${escape(question)}</p></div>
    <div class="a"><div class="who">${icon("check")}DocuMind</div><div class="answer"><div class="writing"></div></div></div>`;
  thread.append(li);
  return li;
}

function fillAnswer(li, msg, question) {
  const sources = msg.sources || [];
  li.querySelector(".answer").innerHTML = `<div class="body" dir="auto">${markdown(msg.content)}</div>
    <div class="tools">
      <button class="tool" data-value="helpful" aria-pressed="false" title="Helpful">${icon("up")}</button>
      <button class="tool" data-value="not_helpful" aria-pressed="false" title="Not helpful">${icon("down")}</button>
      <button class="tool copy" title="Copy answer">${icon("copy")}</button>
      ${sources.length ? `<button class="tool sources" aria-expanded="false">${icon("book")}${sources.length === 1 ? "1 source" : `${sources.length} sources`}</button>` : ""}
    </div>`;

  const rate = [...li.querySelectorAll("[data-value]")];
  rate.forEach((btn) => btn.addEventListener("click", async () => {
    try {
      await api("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: msg.id, question, answer: msg.content, feedback: btn.dataset.value }),
      });
      rate.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    } catch (err) {
      alert(`Feedback was not saved: ${err.message}`);
    }
  }));

  const copy = li.querySelector(".copy");
  copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(msg.content);
    copy.innerHTML = icon("check");
    setTimeout(() => { copy.innerHTML = icon("copy"); }, 1200);
  });

  const toggle = li.querySelector(".sources");
  toggle?.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") === "true";
    toggle.setAttribute("aria-expanded", String(!open));
    li.querySelector(".sources-list")?.remove();
    if (open) return;
    const items = sources.map((s) => {
      const page = s.page_number ? `, page ${escape(s.page_number)}` : "";
      return `<div class="src"><div class="src-where">${icon("file")}${escape(s.document_name)}${page}</div><mark dir="auto">${escape(s.text_snippet)}</mark></div>`;
    });
    li.querySelector(".a").insertAdjacentHTML("beforeend", `<div class="sources-list">${items.join("")}</div>`);
  });
}

async function ask(question) {
  if (!chats.some((c) => c.id === sessionId)) {
    chats.unshift({ id: sessionId, title: question.slice(0, 60) });
    saveChats();
  }
  const li = addTurn(question);
  const scroll = $("#scroll");
  scroll.scrollTo({ top: scroll.scrollHeight, behavior: "smooth" });
  try {
    const data = await api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: sessionId }),
    });
    fillAnswer(li, { id: data.message_id, content: data.answer, sources: data.sources }, question);
  } catch (err) {
    li.querySelector(".answer").innerHTML = `<p class="error">No answer: ${escape(err.message)}. Check that the backend and Ollama are running.</p>`;
  }
}

// ---------- documents and status ----------

async function loadDocuments() {
  try {
    const docs = await api("/upload");
    if (!docs.length) {
      // e.g. the only upload failed: replace its "reading" entry with the hint
      $("#docs").innerHTML = DOCS_HINT;
      return;
    }
    const states = { indexed: "ok", failed: "off" };
    $("#docs").innerHTML = docs.map((d) =>
      `<li class="dot ${states[d.status] || "busy"}" title="${d.num_chunks} passages, ${d.status}"><span>${escape(d.filename)}</span><small>${d.num_chunks}</small></li>`
    ).join("");
  } catch { /* backend offline: shown by the status line */ }
}

async function upload(files) {
  for (const file of files) {
    $("#docs .hint")?.remove();
    $("#docs").insertAdjacentHTML("afterbegin", `<li class="dot busy"><span>${escape(file.name)}</span><small>reading</small></li>`);
    const form = new FormData();
    form.append("file", file);
    try {
      await api("/upload", { method: "POST", body: form });
    } catch (err) {
      alert(`${file.name} was not added. ${err.message}`);
    }
  }
  loadDocuments();
  loadStatus();
}

async function loadStatus() {
  try {
    const h = await api("/health");
    $("#model").className = `dot ${h.ollama_reachable ? "ok" : "off"}`;
    $("#model").textContent = `Language model ${h.ollama_reachable ? "online" : "offline"}`;
    $("#passages").textContent = `${h.vector_count} passages indexed`;
  } catch {
    $("#model").className = "dot off";
    $("#model").textContent = "Backend not running";
  }
}

// ---------- events ----------

const box = $("#question");
$("#ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = box.value.trim();
  if (!q) return;
  box.value = "";
  box.style.height = "";
  ask(q);
});
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask").requestSubmit(); }
});
box.addEventListener("input", () => { box.style.height = ""; box.style.height = `${box.scrollHeight}px`; });

document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => ask(b.textContent.trim())));
$("#new-chat").addEventListener("click", () => { startChat(); $("#app").classList.remove("open"); box.focus(); });
$("#chats").addEventListener("click", (e) => { const li = e.target.closest("li[data-id]"); if (li) openChat(li.dataset.id); });
$("#clear").addEventListener("click", () => { chats = []; startChat(); });
$("#menu").addEventListener("click", () => $("#app").classList.toggle("open"));
$(".main").addEventListener("click", (e) => { if (!e.target.closest("#menu")) $("#app").classList.remove("open"); });
$("#file").addEventListener("change", (e) => { upload([...e.target.files]); e.target.value = ""; });

// drag files anywhere on the page
let dragDepth = 0;
document.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); });
document.addEventListener("dragleave", () => { if (--dragDepth === 0) document.body.classList.remove("dragging"); });
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  document.body.classList.remove("dragging");
  if (e.dataTransfer.files.length) upload([...e.dataTransfer.files]);
});

openChat(sessionId);
loadDocuments();
loadStatus();
