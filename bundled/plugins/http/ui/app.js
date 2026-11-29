// Second Brain's web page: plain JavaScript over the http plugin's /api (see its plugin.py docstring).
// A conversation's nodes come from GET /api/conversations/<id>, then live from its event stream;
// questions (approvals, a plugin's dialog.ask) come on GET /api/events and are answered here.
"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  conversations: [],
  current: null,          // the conversation shown
  nodes: [],              // its nodes, in order
  seen: new Set(),        // their ids, for the replays a reconnect sends
  live: null,             // what the model is saying now: {text, reasoning, calls: []}
  notes: [],              // what /commands answered, shown at the end until the next message
  stream: null,           // the conversation's EventSource
  dialogs: new Map(),     // open questions by id, oldest first
  showing: null,          // the id of the question in the dialog box
  commands: null,         // kinds.list("command"), once asked
  files: [],              // files.list for the conversation shown: what its turns changed
};

// --- talking to the http plugin --------------------------------------------------------------

async function api(method, path, body) {
  const reply = await fetch(path, {
    method,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) {
    const error = new Error(data.error || `${reply.status} ${reply.statusText}`);
    error.code = data.code;
    throw error;
  }
  return data;
}
const call = (capability, method, args = {}) => api("POST", `/api/${capability}/${method}`, args).then((d) => d.value);

function toast(text, kind = "bad") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = text;
  $("toasts").append(el);
  setTimeout(() => el.remove(), kind === "bad" ? 9000 : 4000);
}
const report = (error) => toast(error.message || String(error));

// --- conversations -----------------------------------------------------------------------------

async function loadConversations() {
  state.conversations = await api("GET", "/api/conversations");
  drawConversations();
}

function drawConversations() {
  const nav = $("conversations");
  nav.replaceChildren();
  const byParent = new Map();
  for (const c of state.conversations) {
    const key = c.parent || "";
    if (!byParent.has(key)) byParent.set(key, []);
    byParent.get(key).push(c);
  }
  const known = new Set(state.conversations.map((c) => c.id));
  const add = (c, depth) => {
    const row = document.createElement("button");
    row.className = "row" + (c.id === state.current ? " current" : "") + (depth ? " child" : "");
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = c.title || "New conversation";
    row.append(name);
    if (c.running) {
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.title = "a turn is running";
      row.append(dot);
    }
    row.onclick = () => open(c.id);
    nav.append(row);
    for (const child of byParent.get(c.id) || []) add(child, depth + 1);
  };
  const roots = state.conversations.filter((c) => !c.parent || !known.has(c.parent));
  for (const c of roots.slice().reverse()) add(c, 0);      // newest first; subagents under their parent
}

async function open(id) {
  if (state.stream) state.stream.close();
  state.current = id;
  state.nodes = [];
  state.seen = new Set();
  state.live = null;
  state.notes = [];
  state.files = [];
  drawFiles();
  if (location.hash !== `#${id}`) history.replaceState(null, "", `#${id}`);
  drawConversations();
  let data;
  try {
    data = await api("GET", `/api/conversations/${encodeURIComponent(id)}`);
  } catch (error) {
    report(error);
    state.current = null;
    draw();
    return;
  }
  if (state.current !== id) return;
  for (const node of data.nodes) addNode(node);
  draw(true);
  follow(id);
  loadFiles();
}

function follow(id) {
  const last = state.nodes.length ? state.nodes[state.nodes.length - 1].id : "";
  const url = `/api/conversations/${encodeURIComponent(id)}/events` + (last ? `?after=${encodeURIComponent(last)}` : "");
  const stream = new EventSource(url);
  state.stream = stream;
  stream.onmessage = (e) => {
    if (state.stream !== stream) return;
    try {
      onEvent(JSON.parse(e.data));
    } catch (error) {
      console.error(error);
    }
  };
}

function addNode(node) {
  if (state.seen.has(node.id)) return false;
  state.seen.add(node.id);
  state.nodes.push(node);
  return true;
}

function running() {
  for (let i = state.nodes.length - 1; i >= 0; i--) {
    const kind = state.nodes[i].kind;
    if (kind === "TurnEnded") return false;
    if (kind === "TurnBegan") return true;
  }
  return false;
}

function onEvent(event) {
  switch (event.type) {
    case "node": {
      if (!addNode(event.node)) return;
      const kind = event.node.kind;
      if (kind === "ModelSaid") state.live = null;
      if (kind === "UserSaid" && !event.node.body.hook) state.notes = [];
      if (kind === "TurnBegan" || kind === "TurnEnded") refreshRow();
      draw();
      if (kind === "ToolAnswered") loadFiles();
      return;
    }
    case "text":
    case "reasoning": {
      state.live = state.live || { text: "", reasoning: "", calls: [] };
      state.live[event.type === "text" ? "text" : "reasoning"] += event.delta || "";
      drawLive();
      return;
    }
    case "tool_call": {
      state.live = state.live || { text: "", reasoning: "", calls: [] };
      state.live.calls.push(event);
      drawLive();
      return;
    }
    case "done":
      state.live = null;
      if (event.reason === "error" && !state.nodes.some((n) => n.kind === "TurnEnded" && n.body.detail === event.detail)) {
        state.notes.push({ text: `The turn could not run: ${event.detail}`, bad: true });
      }
      draw();
      refreshRow();
      loadFiles();
      return;
    case "dialog":
      addDialog(event.dialog);
      return;
    case "dialog_closed":
      closeDialog(event.id);
      return;
    case "undo":
    case "redo":
      if (state.current) open(state.current);         // the path changed under us: read it again
      return;
  }
}

async function refreshRow() {
  try {
    await loadConversations();
  } catch (error) {
    /* the list catches up at the next event */
  }
}

// --- the files a conversation changed (the files plugin's list, when it is loaded) -----------------

let filesAsked = 0;
async function loadFiles() {
  const id = state.current;
  const asked = ++filesAsked;                             // only the newest answer is drawn
  let files;
  try {
    files = id ? await call("files", "list", { conversation: id }) : [];
  } catch (error) {
    files = error.code === "unavailable" ? [] : state.files;  // no files plugin: no panel; a hiccup: keep the list
  }
  if (asked !== filesAsked || state.current !== id || JSON.stringify(files) === JSON.stringify(state.files)) return;
  state.files = files;
  drawFiles();
  draw();                                                 // the counts on the tool calls
}

function drawFiles() {
  const list = $("files-list");
  list.replaceChildren();
  $("files").hidden = !state.files.length;
  $("files-count").textContent = state.files.length || "";
  for (const f of state.files) {
    const parts = f.path.split(/[\\/]/);
    const row = el("button", "file sb-ghost" + (f.change === "deleted" ? " gone" : ""));
    row.type = "button";
    const what = f.change === "shown" ? "shown to you" : f.change + (f.via === "command" ? " (by a command)" : "");
    row.title = `${f.path}\n${what}`;
    row.append(el("span", "file-name", parts.pop()), el("span", "file-dir sb-muted", parts.slice(-2).join("/")));
    row.onclick = () => jumpTo(f.calls);
    const item = el("li");
    item.append(row);
    list.append(item);
  }
}

function jumpTo(calls) {                                  // to the tool calls that changed a file, ringed
  const folds = [...document.querySelectorAll("details[data-call]")].filter((d) => calls.includes(d.dataset.call));
  if (!folds.length) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  folds[folds.length - 1].scrollIntoView({ block: "center", behavior: reduced ? "auto" : "smooth" });
  for (const d of folds) {
    d.classList.add("flash");
    setTimeout(() => d.classList.remove("flash"), 1600);
  }
}

// --- drawing the transcript ------------------------------------------------------------------------

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

function fold(label, brief, inside, cls = "") {
  const d = el("details", `fold ${cls}`);
  const s = el("summary");
  s.append(el("span", "label", label));
  if (brief) s.append(el("span", "brief", brief));
  d.append(s);
  const body = el("div", "inside");
  if (inside instanceof Node) body.append(inside);
  else body.append(pre(inside));
  d.append(body);
  return d;
}

function pre(text) {
  const p = el("pre");
  p.textContent = text;
  return p;
}

function show(value) {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

function shorten(text, n = 90) {
  const one = String(text).replace(/\s+/g, " ").trim();
  return one.length > n ? one.slice(0, n - 3) + "..." : one;
}

function draw(toBottom = false) {
  const box = $("transcript");
  const near = toBottom || box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  box.replaceChildren();
  const current = state.conversations.find((c) => c.id === state.current);
  $("title").textContent = current ? current.title || "New conversation" : "New conversation";
  document.title = current && current.title ? `${current.title} - Second Brain` : "Second Brain";

  const answers = new Map();
  for (const n of state.nodes) if (n.kind === "ToolAnswered") answers.set(n.body.call_id, n.body);
  const context = $("context").checked;
  let shown = 0;
  for (const n of state.nodes) {
    const part = drawNode(n, answers, context);
    if (part) {
      box.append(part);
      shown++;
    }
  }
  for (const note of state.notes) {
    const div = el("div", "note" + (note.bad ? " bad" : ""));
    div.append(note.pre ? pre(note.text) : document.createTextNode(note.text));
    box.append(div);
    shown++;
  }
  const live = el("div", "msg model");
  live.id = "live";
  box.append(live);
  if (!shown && !state.live) box.prepend(el("div", "empty sb-muted", "Say something to start. /help lists the commands."));
  drawLive();
  const busy = running();
  $("status").hidden = !busy;
  $("stop").hidden = !busy;
  if (near) box.scrollTop = box.scrollHeight;
}

function drawNode(n, answers, context) {
  const b = n.body || {};
  switch (n.kind) {
    case "UserSaid": {
      if (b.hook) return el("div", "note", `(sent back by a hook) ${b.text}`);
      const m = el("div", "msg user");
      m.append(el("div", "bubble", b.text));
      return m;
    }
    case "ModelSaid": {
      const m = el("div", "msg model");
      if (b.reasoning) m.append(fold("thinking", shorten(b.reasoning), b.reasoning, "reasoning"));
      if (b.text) {
        const t = el("div", "text");
        t.innerHTML = markdown(b.text);
        m.append(t);
      }
      const bits = [];
      if (b.interrupted) bits.push("interrupted");
      if (b.model) bits.push(b.model);
      if (b.usage && (b.usage.input_tokens || b.usage.output_tokens)) {
        bits.push(`${b.usage.input_tokens || 0} in, ${b.usage.output_tokens || 0} out`);
      }
      if (bits.length && (b.text || b.interrupted)) m.append(el("div", "meta", bits.join(" - ")));
      return b.text || b.reasoning || b.interrupted ? m : null;
    }
    case "ToolCalled": {
      const a = answers.get(b.call_id);
      const inside = el("div");
      inside.append(el("div", "sb-muted", "arguments"), pre(show(b.args)));
      let status = "running...";
      if (a) {
        status = a.error ? "failed" : "done";
        inside.append(el("div", "sb-muted", a.error ? "error" : "result"), pre(show(a.error || a.result)));
      }
      const touched = state.files.filter((f) => f.calls.includes(n.id)).length;
      if (touched) status += `  - ${touched} file${touched === 1 ? "" : "s"}`;
      const d = fold(b.tool, `${shorten(show(b.args), 70)}  ${status}`, inside, a && a.error ? "failed" : "");
      d.dataset.call = n.id;
      return d;
    }
    case "ToolAnswered":
      return null;                                        // shown with its call
    case "TurnEnded":
      if (b.reason === "completed") return null;
      return el("div", "note" + (b.reason === "error" ? " bad" : ""), `turn ended: ${b.reason}${b.detail ? " - " + b.detail : ""}`);
    case "Compacted":
      return fold("earlier messages summarized", shorten(b.summary), b.summary);
    case "ContextNoted":
      return context ? fold("context note", shorten(b.text), b.text) : null;
    case "CommandRun":
      return fold(`/${b.command}${typeof b.args === "string" && b.args ? " " + b.args : ""}`, "", show(b.output || "(no output)"));
    case "SubagentSpawned":
      return fold("subagent started", shorten(b.prompt), b.prompt);
    case "SubagentReturned":
      return fold("subagent reported", shorten(b.report), b.report);
    case "ApprovalAsked":
      return el("div", "note", `asked: ${shorten(show(b.question), 140)}`);
    case "ApprovalAnswered":
      return el("div", "note", `answered: ${show(b.answer)}`);
    default:
      return null;                                        // TurnBegan, Forked, FormStep: nothing to read
  }
}

let liveFrame = 0;
function drawLive() {
  if (liveFrame) return;
  liveFrame = requestAnimationFrame(() => {
    liveFrame = 0;
    const box = $("live");
    if (!box) return;
    const scroller = $("transcript");
    const near = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
    box.replaceChildren();
    const live = state.live;
    if (live) {
      if (live.reasoning) {
        const r = fold("thinking", shorten(live.reasoning.slice(-200)), live.reasoning, "reasoning");
        box.append(r);
      }
      if (live.text) {
        const t = el("div", "text cursor");
        t.innerHTML = markdown(live.text);
        box.append(t);
      }
      for (const c of live.calls) box.append(fold(c.name, shorten(show(c.args), 70) + "  called", show(c.args)));
    } else if (running()) {
      box.append(el("div", "note cursor", "working"));
    }
    if (near) scroller.scrollTop = scroller.scrollHeight;
  });
}

// --- a small, safe markdown: everything is escaped first ----------------------------------------------

function escape(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function inline(text) {
  return escape(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

function markdown(text) {
  const out = [];
  const lines = text.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^```/.test(line)) {
      const code = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) code.push(lines[i++]);
      i++;
      out.push(`<pre><code>${escape(code.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      const level = Math.min(heading[1].length + 1, 4);
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      i++;
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      const items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""))}</li>`);
        i++;
      }
      out.push(ordered ? `<ol>${items.join("")}</ol>` : `<ul>${items.join("")}</ul>`);
      continue;
    }
    if (!line.trim()) {
      i++;
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(```|#{1,6}\s|\s*([-*]|\d+\.)\s+)/.test(lines[i])) para.push(lines[i++]);
    out.push(`<p>${para.map(inline).join("<br>")}</p>`);
  }
  return out.join("");
}

// --- sending -----------------------------------------------------------------------------------------

async function ensureConversation() {
  if (state.current) return state.current;
  const made = await api("POST", "/api/conversations", {});
  await loadConversations();
  await open(made.id);
  return made.id;
}

async function send(text) {
  if (text.startsWith("/")) return command(text);
  const c = await ensureConversation();
  state.notes = [];
  await api("POST", `/api/conversations/${encodeURIComponent(c)}/messages`, { text });
  refreshRow();
}

async function command(line) {
  const [name, ...rest] = line.slice(1).split(" ");
  const args = rest.join(" ");
  if (!state.commands) state.commands = await call("kinds", "list", { kind: "command" });
  if (name === "help" || !name) {
    const rows = state.commands.map((m) => {
      const short = m.name.split(".").pop();
      const usage = (m.meta && m.meta.usage) || "";
      return `/${short}${usage ? " " + usage : ""}  ${shorten(m.label || (m.doc || "").split("\n")[0], 70)}`;
    });
    state.notes.push({ text: ["Commands (some are the terminal's own, and do little here):", ...rows].join("\n"), pre: true });
    draw(true);
    return;
  }
  const named = state.commands.filter((m) => m.name.split(".").pop() === name);
  const member = named.find((m) => m.tree === "bundled") || named[0];   // a workspace command never replaces a shipped one
  if (!member) throw new Error(`there is no command /${name}; /help lists them`);
  const c = await ensureConversation();
  const answer = await call("kinds", "call", { kind: "command", name: member.name, args: { conversation: c, args } });
  state.notes.push({ text: `/${name}${args ? " " + args : ""}\n${show(answer ?? "(done)")}`, pre: true });
  draw(true);
  refreshRow();
}

// --- the header: model, approval mode, title --------------------------------------------------------

async function loadPickers() {
  try {
    const [profiles, chosen] = await Promise.all([
      call("config", "read", { key: "llm.profiles" }),
      call("config", "read", { key: "llm.default_profile" }),
    ]);
    const model = $("model");
    model.replaceChildren();
    for (const [name, p] of Object.entries(profiles || {})) {
      const o = el("option", "", `${name} (${p.backend}${p.model ? ": " + p.model : ""})`);
      o.value = name;
      o.selected = name === chosen;
      model.append(o);
    }
  } catch (error) {
    report(error);
  }
  try {
    const modes = await call("approvals", "modes");
    const mode = $("mode");
    mode.replaceChildren();
    for (const m of modes) {
      const o = el("option", "", m.name);
      o.value = m.name;
      o.title = m.description || "";
      o.selected = m.current;
      mode.append(o);
    }
  } catch (error) {
    report(error);
  }
}

// --- questions from the kernel --------------------------------------------------------------------------

function addDialog(dialog) {
  if (!dialog || state.dialogs.has(dialog.id)) return;
  state.dialogs.set(dialog.id, dialog);
  nextDialog();
}

function closeDialog(id) {
  state.dialogs.delete(id);
  if (state.showing === id) {
    state.showing = null;
    $("dialog").close();
  }
  nextDialog();
}

function nextDialog() {
  if (state.showing || !state.dialogs.size) return;
  const dialog = state.dialogs.values().next().value;
  state.showing = dialog.id;
  $("dialog-title").textContent = dialog.title;
  $("dialog-body").textContent = dialog.body || "";        // the kernel's text already says who started it
  const input = $("dialog-input");
  const actions = $("dialog-actions");
  input.replaceChildren();
  actions.replaceChildren();
  const answer = (value) => {
    state.showing = null;
    $("dialog").close();
    state.dialogs.delete(dialog.id);
    api("POST", `/api/dialogs/${encodeURIComponent(dialog.id)}`, { answer: value }).catch(report).finally(nextDialog);
  };
  if (dialog.type === "choice") {
    for (const option of dialog.options || []) {
      const b = el("button", /never|no\b|deny/i.test(option.answer) ? "sb-secondary" : "", option.label);
      b.type = "button";
      b.onclick = () => answer(option.answer);
      actions.append(b);
    }
  } else if (dialog.type === "boolean") {
    for (const [label, value] of [["No", false], ["Yes", true]]) {
      const b = el("button", value ? "" : "sb-secondary", label);
      b.type = "button";
      b.onclick = () => answer(value);
      actions.append(b);
    }
  } else {
    const field = el("input");
    field.type = dialog.type === "text" ? "text" : dialog.type === "secret" ? "password" : "number";
    if (dialog.type === "integer") field.step = "1";
    if (dialog.default !== null && dialog.default !== undefined) field.value = dialog.default;
    input.append(field);
    const ok = el("button", "", "Answer");
    ok.type = "submit";
    $("dialog-form").onsubmit = (e) => {
      e.preventDefault();
      const raw = field.value;
      answer(dialog.type === "text" || dialog.type === "secret" ? raw : dialog.type === "integer" ? parseInt(raw, 10) : Number(raw));
    };
    actions.append(ok);
    setTimeout(() => field.focus(), 0);
  }
  $("dialog").showModal();
}

// --- wiring -------------------------------------------------------------------------------------------------

function everything() {
  const stream = new EventSource("/api/events");
  stream.onopen = () => { $("link").textContent = "connected"; };
  stream.onerror = () => { $("link").textContent = "reconnecting..."; };
  stream.onmessage = (e) => {
    const event = JSON.parse(e.data);
    if (event.type === "dialog") addDialog(event.dialog);
    else if (event.type === "dialog_closed") closeDialog(event.id);
    else if (event.type === "notice") {
      refreshRow();
      const row = state.conversations.find((c) => c.id === event.conversation);
      toast(`A turn ended in "${(row && row.title) || "another conversation"}"`, "info");
    }
  };
}

function wire() {
  const input = $("input");
  const grow = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  };
  input.addEventListener("input", grow);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("composer").requestSubmit();
    }
  });
  $("composer").onsubmit = async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    grow();
    try {
      await send(text);
    } catch (error) {
      input.value = input.value || text;
      grow();
      report(error);
    }
  };
  $("stop").onclick = () => {
    if (state.current) api("POST", `/api/conversations/${encodeURIComponent(state.current)}/stop`).catch(report);
  };
  $("new").onclick = async () => {
    try {
      const made = await api("POST", "/api/conversations", {});
      await loadConversations();
      await open(made.id);
      input.focus();
    } catch (error) {
      report(error);
    }
  };
  $("title").onclick = async () => {
    if (!state.current) return;
    const row = state.conversations.find((c) => c.id === state.current);
    const title = prompt("Call this conversation:", (row && row.title) || "");
    if (!title || !title.trim()) return;
    try {
      await call("conversations", "title", { conversation: state.current, text: title.trim() });
      await loadConversations();
      draw();
    } catch (error) {
      report(error);
    }
  };
  $("model").onchange = (e) =>
    call("config", "write", { key: "llm.default_profile", value: e.target.value })
      .then(() => toast(`Model profile: ${e.target.value}`, "info"))
      .catch((error) => { report(error); loadPickers(); });
  $("mode").onchange = (e) =>
    call("approvals", "set_mode", { name: e.target.value })
      .then(() => toast(`Approval mode: ${e.target.value}`, "info"))
      .catch((error) => { report(error); loadPickers(); });
  $("context").onchange = () => draw();
  $("scheme").onclick = () => {
    const next = document.documentElement.dataset.scheme === "dark" ? "light" : "dark";
    document.documentElement.dataset.scheme = next;
    localStorage.setItem("sb-scheme", next);
  };
  $("dialog").addEventListener("cancel", (e) => e.preventDefault());   // Escape is not an answer
  window.addEventListener("hashchange", () => {
    const id = location.hash.slice(1);
    if (id && id !== state.current) open(id);
  });
}

async function start() {
  wire();
  everything();
  try {
    await loadConversations();
  } catch (error) {
    report(error);
  }
  loadPickers();
  const wanted = location.hash.slice(1);
  if (wanted && state.conversations.some((c) => c.id === wanted)) await open(wanted);
  else if (state.conversations.length) await open(state.conversations[state.conversations.length - 1].id);
  else draw();
  try {
    for (const d of await api("GET", "/api/dialogs")) addDialog(d);
  } catch (error) {
    /* none, or not yet */
  }
  $("input").focus();
}

start();
