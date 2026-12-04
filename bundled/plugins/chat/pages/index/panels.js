// The side panels, in the kit's Blocky look. The left one lists the chats: the main chat, then the side chats.
// The right one shows what grew out of the open chat, in three tabs: its tasks (one opens in the panel, with its
// own transcript and a box to message it), the scheduled jobs (whose runs open the same way) and its files.

import { html, useState, useEffect, useRef, Icon } from "/kit/v1/ui.js";
import { useConversation, Messages, Composer, Latest, Popover, useEnd, stateWord, plain, clock, ago, viewFile, openFolder } from "./chat.js";

// --- the left panel: chats ---------------------------------------------------------------------------------

export function LeftPanel({ chats, current, go, shut }) {
  const [editing, setEditing] = useState("");                  // the chat being renamed
  const [deleting, setDeleting] = useState("");                // the chat asked about
  const [problem, setProblem] = useState("");
  const fresh = async () => {
    try { go(await sb.call("new_chat")); } catch (e) { setProblem(e.message); }
  };
  const rename = async (c, title) => {
    setEditing("");
    if (title.trim() && title.trim() !== c.title) {
      try { await sb.call("rename", { conversation: c.conversation, title }); } catch (e) { setProblem(e.message); }
    }
  };
  const remove = async (c) => {
    setDeleting("");
    try {
      await sb.call("delete", { conversation: c.conversation });
      if (current === c.conversation) go("");
    } catch (e) { setProblem(e.message); }
  };
  const main = chats && chats.main;
  return html`<div class="panel-body">
    <header class="panel-head">
      <h2>Chats</h2>
      <span class="gap"></span>
      <button type="button" class="text-btn" onClick=${fresh} title="Start a side chat">+ new</button>
      ${shut}
    </header>
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    ${main ? html`<button type="button" class=${`chat-row main${!current || current === main.conversation ? " on" : ""}`}
        aria-current=${!current || current === main.conversation ? "page" : null} onClick=${() => go("")}>
      <span class="chat-title">Main chat</span>
      ${main.running ? html`<span class="sb-spinner" aria-label="working"></span>` : html`<span class="meta">${ago(main.updated)}</span>`}
    </button>` : null}
    <h3 class="eyebrow">Side chats</h3>
    ${chats && !chats.chats.length ? html`<p class="quiet">None yet. A side chat is for something apart from the main thread.</p>` : null}
    ${(chats ? chats.chats : []).map((c) => {
      const on = current === c.conversation;
      if (editing === c.conversation) {
        return html`<form key=${c.conversation} class="chat-row editing" onSubmit=${(e) => { e.preventDefault(); rename(c, e.currentTarget.title.value); }}>
          <input name="title" defaultValue=${c.title} aria-label="Name" ref=${(el) => el && !el.dataset.done && (el.dataset.done = "1", el.select())}
            onKeyDown=${(e) => { if (e.key === "Escape") { e.preventDefault(); setEditing(""); } }} onBlur=${(e) => rename(c, e.currentTarget.value)} />
        </form>`;
      }
      if (deleting === c.conversation) {
        return html`<div key=${c.conversation} class="chat-row asking">
          <span class="chat-title">Delete "${c.title}"?</span>
          <button type="button" class="text-btn bad" onClick=${() => remove(c)}>delete</button>
          <button type="button" class="text-btn" onClick=${() => setDeleting("")}>keep</button>
        </div>`;
      }
      return html`<div key=${c.conversation} class=${`chat-row${on ? " on" : ""}`}>
        <button type="button" class="chat-open" aria-current=${on ? "page" : null} onClick=${() => go(c.conversation)}>
          <span class="chat-title">${c.title}</span>
          ${c.running ? html`<span class="sb-spinner" aria-label="working"></span>` : html`<span class="meta">${ago(c.updated)}</span>`}
        </button>
        <span class="row-acts">
          <button type="button" class="text-btn" title="Rename" onClick=${() => setEditing(c.conversation)}>rename</button>
          <button type="button" class="text-btn" title="Delete" onClick=${() => setDeleting(c.conversation)}>del</button>
        </span>
      </div>`;
    })}
  </div>`;
}

// --- the right panel: tasks, scheduled jobs, files -----------------------------------------------------------

export function RightPanel({ tab, setTab, task, openTask, closeTask, tasks, files, peek, pinned, unpin, shut, tick, isMain }) {
  if (task) return html`<div class="panel-body"><${TaskView} id=${task} back=${closeTask} tick=${tick} shut=${shut} /></div>`;
  const working = tasks.filter((t) => t.state === "running").length;
  const shown = peek ? "files" : tab;
  const tabs = [
    { id: "tasks", label: `Tasks${tasks.length ? ` ${working ? working + "/" : ""}${tasks.length}` : ""}` },
    { id: "scheduled", label: "Scheduled" },
    { id: "files", label: `Files${files.length ? ` ${files.length}` : ""}` },
  ];
  return html`<div class="panel-body">
    <header class="panel-head tabs-head">
      <div class="tabs" role="tablist">
        ${tabs.map((t) => html`<button type="button" role="tab" aria-selected=${shown === t.id} onClick=${() => setTab(t.id)}>${t.label}</button>`)}
      </div>
      <span class="gap"></span>
      ${shut}
    </header>
    ${shown === "tasks" ? html`<${Tasks} tasks=${tasks} open=${openTask} />` : null}
    ${shown === "scheduled" ? html`<${Scheduled} open=${openTask} tick=${tick} isMain=${isMain} />` : null}
    ${shown === "files" ? html`<${Files} files=${files} turn=${peek || pinned} unpin=${pinned && !peek ? unpin : null} />` : null}
  </div>`;
}

function Tasks({ tasks, open }) {
  if (!tasks.length) return html`<p class="quiet pad">No tasks in this chat. The agent starts one when a piece of the work can go on by itself; it works in the background and reports back here.</p>`;
  return html`<ul class="rows">${[...tasks].reverse().map((t) => html`<li key=${t.task}>
    <button type="button" class="row" onClick=${() => open(t.task)}>
      <span class="row-top"><span class="num">#${t.number}</span><span class="row-title">${t.title}</span>
        ${t.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
        <span class=${`state ${t.state}`}>${stateWord(t)}</span></span>
      ${t.doing ? html`<span class="row-detail">${plain(t.doing)}</span>` : null}
    </button>
  </li>`)}</ul>`;
}

const CHANGES = { changed: "edited", deleted: "deleted", shown: "opened", mentioned: "named" };

function Files({ files, turn, unpin }) {
  const mine = turn ? files.filter((f) => turn.files.includes(f.path)) : [];
  const row = (f) => html`<li key=${f.path}>
    <div class="row file-row">
      <button type="button" class="file-name" disabled=${f.change === "deleted"} onClick=${() => viewFile(f.path)} title=${f.path}>${f.name}</button>
      <button type="button" class="file-folder" onClick=${() => openFolder(f.folder)} title=${`Open ${f.folder}`}>${f.where || "workspace"}</button>
      <span class=${`state ${f.change}`}>${CHANGES[f.change] || f.change}</span>
    </div>
  </li>`;
  return html`<div>
    ${turn ? html`<section class="files-turn">
      <h3 class="eyebrow">This answer, ${clock(turn.at)}${unpin ? html` <button type="button" class="text-btn" onClick=${unpin}>x</button>` : null}</h3>
      <ul class="rows">${mine.map(row)}</ul>
    </section>` : null}
    ${files.length ? html`<h3 class="eyebrow">All files in this chat</h3><ul class="rows">${[...files].reverse().map(row)}</ul>`
      : html`<p class="quiet pad">No files yet. Files the agent or its tasks change, open or name show here.</p>`}
  </div>`;
}

// --- a task, opened in the panel ------------------------------------------------------------------------------

// Pause, play and stop, drawn in pixels as on a tape deck: the button of the state the task is in stays down.
const GLYPHS = {                                               // on a grid of 9, each square 2 pixels
  pause: "M2 1h2v7H2zM5 1h2v7H5z",
  play: [1, 2, 3, 4, 3, 2, 1].map((w, y) => `M3 ${y + 1}h${w}v1h-${w}z`).join(""),
  stop: "M2 2h5v5H2z",
};
const glyph = (name) => html`<svg class="glyph-px" viewBox="0 0 9 9" aria-hidden="true" shape-rendering="crispEdges"><path d=${GLYPHS[name]} /></svg>`;

function Deck({ t, act }) {
  const ready = t.state === "paused" && t.why === "ready";
  const keys = [
    { name: "pause", down: t.state === "paused" && !ready, can: t.state === "running", does: () => act("halt"),
      title: "Pause: it stops where it is, and sends nothing back" },
    { name: "play", down: t.state === "running", can: t.state === "paused" && !ready, does: () => act("resume_task"),
      title: ready ? "It finished its turn: message it to give it more" : "Play: it goes on where it left off" },
    { name: "stop", down: t.state === "stopped", can: t.state !== "stopped", does: () => act("end_task"),
      title: "Stop it for good (a message opens it again)" },
  ];
  return html`<span class="deck" role="group" aria-label="Pause, play or stop the task">${keys.map((k) => html`
    <button type="button" key=${k.name} class=${`deck-key${k.down ? " down" : ""}`} aria-label=${k.name} title=${k.title}
      aria-pressed=${k.down} disabled=${!k.can} onClick=${k.does}>${glyph(k.name)}</button>`)}</span>`;
}

// A task in the panel: its name (back to the list) in the panel's head; one bar with pause, play and stop, its state
// and a menu of what is rarely wanted; its plan in one line, opened on a click; then its transcript and a box to
// message it.
function TaskView({ id, back, tick, shut }) {
  const conv = useConversation(id, { onGone: back });
  const scroller = useRef(null);
  const [problem, setProblem] = useState("");
  const [planOpen, setPlanOpen] = useState(false);
  const { data } = conv;
  useEffect(() => { if (tick) conv.reload(); }, [tick]);
  const lastItem = conv.items.length ? conv.items[conv.items.length - 1].id : "";
  const end = useEnd(scroller, id, [lastItem, conv.live, Boolean(data)]);
  const act = (name) => sb.call(name, name === "halt" ? { conversation: id } : { task: id }).then(conv.reload, (e) => setProblem(e.message));
  const t = data && data.task;
  const state = t && t.state ? stateWord(t) : "";
  const more = t ? [
    t.state === "paused" && { name: "report_back", label: "Send back", detail: "Its last answer goes to the chat that started it." },
    t.state === "stopped" && { name: "reopen_task", label: "Reopen", detail: "Open it again, paused, waiting for a message." },
    t.state !== "running" && !t.scheduled && { name: "make_side_chat", label: "Make a side chat", detail: "It stops being a task and becomes a chat of its own." },
  ].filter(Boolean) : [];
  const plan = (t && t.plan) || [];
  const done = plan.filter((s) => s.status === "done").length;
  const now = plan.find((s) => s.status === "doing") || plan.find((s) => s.status !== "done");
  return html`<div class="task-view">
    <header class="panel-head">
      <button type="button" class="text-btn task-back" onClick=${back} title="Back to the tasks">
        <span>${"<"}</span>${t && t.number ? html`<span class="num">#${t.number}</span>` : null}<span class="task-title">${data ? data.title : ""}</span>
      </button>
      ${shut}
    </header>
    ${t ? html`<div class="task-bar">
      <${Deck} t=${t} act=${act} />
      <span class="task-state"><span class=${`state ${t.state}`}>${state}</span>${t.why && t.why !== state && t.why !== "ready" ? ` (${t.why})` : ""}${t.scheduled ? ", scheduled" : ""}</span>
      <span class="gap"></span>
      ${more.length ? html`<${Popover} class="below right" trigger="text-btn" title="More" label="[...]">
        ${(close) => more.map((m) => html`<button type="button" onClick=${() => { close(); const r = act(m.name); if (m.name === "make_side_chat") r.then(back); }}>
          <span class="pick-name">${m.label}</span><span class="pick-detail">${m.detail}</span></button>`)}
      <//>` : null}
    </div>` : null}
    ${plan.length ? html`<div class="task-plan">
      <button type="button" class="plan-line" aria-expanded=${planOpen} onClick=${() => setPlanOpen(!planOpen)}>
        <span>plan ${done}/${plan.length}</span>${now && !planOpen ? html`<span class="plan-now">${"> "}${now.text}</span>` : null}
        <span class="gap"></span><span>${planOpen ? "-" : "+"}</span>
      </button>
      ${planOpen ? html`<ul class="plan">${plan.map((s) => html`<li class=${s.status}>
        ${s.status === "done" ? "[x]" : s.status === "doing" ? "[>]" : "[ ]"} ${s.text}</li>`)}</ul>` : null}
    </div>` : null}
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    <div class="task-scroll" ref=${scroller} onScroll=${end.onScroll} data-look="round">
      ${data ? html`<${Messages} conv=${conv} scroller=${scroller} />` : html`<p class="quiet pad"><span class="sb-spinner"></span></p>`}
    </div>
    <div class="task-composer" data-look="round">
      <${Latest} end=${end} />
      <${Composer} conversation=${id} running=${data && data.running} small onSent=${() => { end.stick(); conv.setSent(true); }} />
    </div>
  </div>`;
}

// --- scheduled jobs ---------------------------------------------------------------------------------------------

function Scheduled({ open, tick }) {
  const [got, setGot] = useState(null);
  const [editing, setEditing] = useState(null);                  // null, "new", or a job's id
  const [expanded, setExpanded] = useState(null);
  const [asking, setAsking] = useState(null);                    // a job's id: delete it?
  const [problem, setProblem] = useState("");
  const load = () => sb.call("schedules").then((g) => { setGot(g); setProblem(""); }, (e) => setProblem(e.message));
  useEffect(() => { load(); }, [tick]);
  const act = (name, args) => sb.call(name, args).then(load, (e) => setProblem(e.message));
  if (!got) return html`<p class="quiet pad"><span class="sb-spinner"></span></p>`;
  if (!got.on) return html`<p class="quiet pad">Scheduling is off: the timekeeper plugin isn't running.</p>`;
  return html`<div>
    <div class="tab-top">
      ${editing === "new" ? null : html`<button type="button" class="text-btn" onClick=${() => setEditing("new")}>+ new job</button>`}
    </div>
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    ${editing === "new" ? html`<${JobForm} done=${() => { setEditing(null); load(); }} />` : null}
    ${!got.jobs.length && editing !== "new" ? html`<p class="quiet pad">Nothing is scheduled. A job runs a task by itself at its times, and its result shows in the main chat. Ask the agent ("every morning at 8, ...") or add one here.</p>` : null}
    <ul class="rows">${got.jobs.map((j) => {
      if (editing === j.id) return html`<li key=${j.id}><${JobForm} job=${j} done=${() => { setEditing(null); load(); }} /></li>`;
      const on = expanded === j.id;
      return html`<li key=${j.id} class=${on ? "open" : ""}>
        <button type="button" class="row" aria-expanded=${on} onClick=${() => setExpanded(on ? null : j.id)}>
          <span class="row-top"><span class="row-title">${j.title}</span>
            <span class=${`state${j.paused ? " paused" : ""}`}>${j.paused ? "paused" : j.next_text ? `next ${j.next_text}` : "done"}</span></span>
          <span class="row-detail">${j.schedule}${j.last_text ? ` - last ${j.last_text}${j.state && j.state !== "gone" ? `, ${stateWord(j)}` : ""}` : ""}</span>
        </button>
        ${on ? html`<div class="job">
          <p class="job-prompt">${j.prompt}</p>
          <div class="task-acts">
            <button type="button" class="text-btn" onClick=${() => act("run_schedule", { job: j.id })}>[ run now ]</button>
            ${j.next_run || j.paused ? html`<button type="button" class="text-btn" onClick=${() => act("pause_schedule", { job: j.id, paused: !j.paused })}>${j.paused ? "[ resume ]" : "[ pause ]"}</button>` : null}
            <button type="button" class="text-btn" onClick=${() => setEditing(j.id)}>[ edit ]</button>
            ${asking === j.id
              ? html`<span class="ask">delete it? <button type="button" class="text-btn bad" onClick=${() => { setAsking(null); act("remove_schedule", { job: j.id }); }}>yes</button> <button type="button" class="text-btn" onClick=${() => setAsking(null)}>no</button></span>`
              : html`<button type="button" class="text-btn" onClick=${() => setAsking(j.id)}>[ delete ]</button>`}
          </div>
          ${j.runs.length ? html`<h3 class="eyebrow">Runs</h3><ul class="rows runs">${j.runs.map((r) => html`<li key=${r.task}>
            <button type="button" class="row run" onClick=${() => open(r.task)}>
              <span class="row-top"><span class="row-title">${r.at_text}</span>
              ${r.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
              <span class=${`state ${r.state}`}>${stateWord(r)}</span></span>
            </button></li>`)}</ul>` : html`<p class="quiet">It hasn't run yet.</p>`}
        </div>` : null}
      </li>`;
    })}</ul>
  </div>`;
}

function JobForm({ job, done }) {
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault();
    const f = e.currentTarget;
    const args = { title: f.title.value, prompt: f.prompt.value, when: f.when.value };
    setBusy(true);
    try {
      if (job) await sb.call("edit_schedule", { job: job.id, ...args });
      else await sb.call("add_schedule", args);
      done();
    } catch (err) {
      setProblem(err.message);
      setBusy(false);
    }
  };
  return html`<form class="job-form" onSubmit=${submit}>
    <label><span>Title</span><input name="title" defaultValue=${job ? job.title : ""} placeholder="Morning summary" /></label>
    <label><span>What to do</span><textarea name="prompt" rows="4" required=${!job} placeholder="Read notes/todo.md and list what is due this week, in three lines." defaultValue=${job ? job.prompt : ""}></textarea></label>
    <label><span>When</span><input name="when" required=${!job} placeholder=${job ? job.schedule : "every day at 08:00"} />
      <small>every 2h, every day at 08:00, every monday at 09:00, at 17:30 (once)${job ? "; empty keeps it" : ""}</small></label>
    ${problem ? html`<p class="problem" role="alert">${problem}</p>` : null}
    <div class="task-acts">
      <button type="submit" class="text-btn" disabled=${busy}>[ ${job ? "save" : "schedule"} ]</button>
      <button type="button" class="text-btn" onClick=${done}>[ cancel ]</button>
    </div>
  </form>`;
}
