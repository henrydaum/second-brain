// The side panels, in the kit's Blocky look. The left one lists the chats: the main chat, then the side chats.
// The right one shows what grew out of the open chat, in three tabs: its tasks (one opens in the panel, with its
// own transcript and a box to message it), the scheduled jobs (whose runs open the same way; the agent makes and
// changes them, when asked) and its files.

import { html, useState, useEffect, useRef, useKept, Icon } from "/kit/v1/ui.js";
import { useConversation, Messages, Composer, Latest, useEnd, usePrefs, stateWord, plain, ago, viewFile, openFolder, CHANGES } from "./chat.js";

// --- the left panel: chats ---------------------------------------------------------------------------------

// A rename or a delete shows at once (made): until the list read again has it, or put back if it failed.
export function LeftPanel({ chats: read, current, go }) {
  const [editing, setEditing] = useState("");                  // the chat being renamed
  const [deleting, setDeleting] = useState("");                // the chat asked about
  const [problem, setProblem] = useState("");
  const [made, setMade] = useState({ titles: {}, gone: [] });  // renames and deletes the list does not have yet
  useEffect(() => {                                            // the list has them now
    if (!read) return;
    setMade((m) => ({ titles: Object.fromEntries(Object.entries(m.titles).filter(([c, t]) => read.chats.some((x) => x.conversation === c && x.title !== t))),
      gone: m.gone.filter((c) => read.chats.some((x) => x.conversation === c)) }));
  }, [read]);
  const chats = read && { ...read, chats: read.chats.filter((c) => !made.gone.includes(c.conversation))
    .map((c) => (made.titles[c.conversation] ? { ...c, title: made.titles[c.conversation] } : c)) };
  const fresh = async () => {
    try { go(await sb.call("new_chat")); } catch (e) { setProblem(e.message); }
  };
  const rename = async (c, title) => {
    setEditing("");
    if (title.trim() && title.trim() !== c.title) {
      setMade((m) => ({ ...m, titles: { ...m.titles, [c.conversation]: title.trim() } }));
      try {
        await sb.call("rename", { conversation: c.conversation, title: title.trim() });
      } catch (e) {
        setMade((m) => { const titles = { ...m.titles }; delete titles[c.conversation]; return { ...m, titles }; });
        setProblem(e.message);
      }
    }
  };
  const remove = async (c) => {
    setDeleting("");
    setMade((m) => ({ ...m, gone: [...m.gone, c.conversation] }));
    if (current === c.conversation) go("");
    try {
      await sb.call("delete", { conversation: c.conversation });
    } catch (e) {
      setMade((m) => ({ ...m, gone: m.gone.filter((x) => x !== c.conversation) }));
      setProblem(e.message);
    }
  };
  const main = chats && chats.main;
  return html`<div class="panel-body">
    <header class="panel-head">
      <h2>Chats</h2>
      <span class="gap"></span>
      <button type="button" class="text-btn" onClick=${fresh} title="Start a side chat">+ new</button>
    </header>
    <div class="panel-scroll">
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
    </div>
  </div>`;
}

// --- the right panel: tasks, scheduled jobs, files -----------------------------------------------------------

// tasks: what tasks() gave ({tasks, done}); more() asks for more of the done ones; chat: the open chat's id; files:
// the files of its turns on screen, from its transcript (a changed list is also the cue to read the tab's again).
export function RightPanel({ tab, setTab, task, openTask, closeTask, openChat, tasks, more, chat, files, tick }) {
  if (task) return html`<div class="panel-body"><${TaskView} id=${task} back=${closeTask} openChat=${openChat} tick=${tick} /></div>`;
  const tabs = [{ id: "tasks", label: "Tasks" }, { id: "scheduled", label: "Scheduled" }, { id: "files", label: "Files" }];
  return html`<div class="panel-body">
    <header class="panel-head tabs-head">
      <div class="tabs" role="tablist">
        ${tabs.map((t) => html`<button type="button" role="tab" aria-selected=${tab === t.id} onClick=${() => setTab(t.id)}>${t.label}</button>`)}
      </div>
    </header>
    <div class="panel-scroll">
      ${tab === "tasks" ? html`<${Tasks} tasks=${tasks.tasks} done=${tasks.done} more=${more} open=${openTask} />` : null}
      ${tab === "scheduled" ? html`<${Scheduled} open=${openTask} tick=${tick} />` : null}
      ${tab === "files" ? html`<${Files} chat=${chat} cue=${files} />` : null}
    </div>
  </div>`;
}

// A fold's head: "+ Done (12)", opened and shut on a click.
function Fold({ open, set, children }) {
  return html`<button type="button" class="fold" aria-expanded=${open} onClick=${() => set(!open)}>
    <span>${open ? "-" : "+"}</span><span>${children}</span></button>`;
}

// The tasks not done on top, newest first: those at work and those waiting on someone. The done ones fold away below,
// shut at first, so the chat's own work comes back into view once a task is over; the newest come first, and "more"
// reads older ones.
function Tasks({ tasks, done, more, open }) {
  const [shown, setShown] = useKept("done-open", false);
  const row = (t) => html`<li key=${t.task}>
    <button type="button" class="row" onClick=${() => open(t.task)}>
      <span class="row-top"><span class="num">#${t.number}</span><span class="row-title">${t.title}</span>
        ${t.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
        <span class=${`state ${t.state}`}>${stateWord(t)}</span></span>
      ${t.doing ? html`<span class="row-detail">${plain(t.doing)}</span>` : null}
    </button>
  </li>`;
  const active = tasks.filter((t) => t.state !== "stopped").reverse();
  const finished = tasks.filter((t) => t.state === "stopped").reverse();
  if (!active.length && !done) return html`<p class="quiet pad">No tasks in this chat. The agent starts one when a piece of the work can go on by itself; it works in the background and reports back here.</p>`;
  return html`<div>
    ${active.length ? html`<ul class="rows">${active.map(row)}</ul>` : html`<p class="quiet pad">No task at work. The finished ones are below.</p>`}
    ${done ? html`<${Fold} open=${shown} set=${setShown}>Done (${done})</${Fold}>` : null}
    ${done && shown ? html`<ul class="rows folded">${finished.map(row)}</ul>
      ${finished.length < done ? html`<button type="button" class="text-btn more" onClick=${more}>[ ${done - finished.length} more ]</button>` : null}` : null}
  </div>`;
}
const RECENT = 25;                                             // files shown before "Earlier files"

// The chat's files, newest first: the last RECENT touched, then the rest folded under "Earlier files", read when it
// opens.
function Files({ chat, cue }) {
  const [all, setAll] = useKept("earlier-open", false);
  const [got, setGot] = useState(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let live = true;
    sb.call("files", { conversation: chat, count: all ? 0 : RECENT })
      .then((g) => { if (live) { setGot(g); setProblem(""); } }, (e) => live && setProblem(e.message));
    return () => { live = false; };
  }, [chat, cue, all]);
  const files = got ? got.files : [];
  const row = (f) => {
    const [mark, word] = CHANGES[f.change] || ["?", f.change];
    return html`<li key=${f.path}>
      <div class="row file-row">
        <button type="button" class="file-name" disabled=${f.change === "deleted"} onClick=${() => viewFile(f.path)} title=${f.path}>${f.name}</button>
        <button type="button" class="file-folder" onClick=${() => openFolder(f.folder)} title=${`Open ${f.folder}`}>${f.where || "workspace"}</button>
        <abbr class=${`file-change ${f.change}`} title=${word} aria-label=${word}>${mark}</abbr>
      </div>
    </li>`;
  };
  const earlier = all ? files.length - Math.min(RECENT, files.length) : got ? got.more : 0;
  return html`<div>
    ${problem ? html`<p class="problem" role="alert">${problem}</p>` : null}
    ${!got ? (problem ? null : html`<p class="quiet pad"><span class="sb-spinner"></span></p>`)
      : files.length ? html`<h3 class="eyebrow">Files in this chat</h3><ul class="rows">${files.slice(0, RECENT).map(row)}</ul>`
      : html`<p class="quiet pad">No files yet. Files the agent or its tasks change or read show here.</p>`}
    ${earlier ? html`<${Fold} open=${all} set=${setAll}>Earlier files (${earlier})</${Fold}>` : null}
    ${all && earlier ? html`<ul class="rows folded">${files.slice(RECENT).map(row)}</ul>` : null}
  </div>`;
}

// --- a task, opened in the panel ------------------------------------------------------------------------------

// A tick drawn in pixels, on a grid of 9, for the done key.
const TICK = [[1, 4], [2, 5], [3, 6], [4, 5], [5, 4], [6, 3], [7, 2]].map(([x, y]) => `M${x} ${y}h1v2h-1z`).join("");

// A task in the panel: its name (back to the list) in the panel's head; one bar with the one thing the person decides
// about it, done or not, and the way to make it a side chat; its plan in one line, opened on a click; then its
// transcript and a box to message it. Whether it is working shows in its transcript, and the box's Stop stops it
// (nothing goes back to the chat that started it).
function TaskView({ id, back, openChat, tick }) {
  const conv = useConversation(id, { onGone: back });
  const prefs = usePrefs();
  const scroller = useRef(null);
  const [problem, setProblem] = useState("");
  const [planOpen, setPlanOpen] = useState(false);
  const { data } = conv;
  useEffect(() => { if (tick) conv.reload(); }, [tick]);
  const lastItem = conv.items.length ? conv.items[conv.items.length - 1].id : "";
  const end = useEnd(scroller, id, [lastItem, conv.live, conv.sent, Boolean(data)], prefs.after_sending);
  const act = (name, args = {}) => sb.call(name, { task: id, ...args }).then(() => { conv.reload(); return true; },
    (e) => { setProblem(e.message); return false; });
  const t = data && data.task;
  const done = Boolean(t && t.state === "stopped");
  const trouble = t && t.state === "paused" && t.why !== "ready" ? stateWord(t) : "";   // stopped, out of steps, failed
  const plan = (t && t.plan) || [];
  const ticked = plan.filter((s) => s.status === "done").length;
  const now = plan.find((s) => s.status === "doing") || plan.find((s) => s.status !== "done");
  return html`<div class="task-view">
    <header class="panel-head">
      <button type="button" class="text-btn task-back" onClick=${back} title="Back to the tasks">
        <span>${"<"}</span>${t && t.number ? html`<span class="num">#${t.number}</span>` : null}<span class="task-title">${data ? data.title : ""}</span>
      </button>
    </header>
    ${t ? html`<div class="task-bar">
      <button type="button" class="done-key" aria-pressed=${done} onClick=${() => act("task_done", { done: !done })}
        title=${done ? "Done. Click to mark it not done (saying something to it opens it again too)" : "Mark it done: nothing more to do. A turn it is running stops."}>
        <span class="done-box"><svg class="glyph-px" viewBox="0 0 9 9" aria-hidden="true" shape-rendering="crispEdges"><path d=${TICK} /></svg></span>done</button>
      ${trouble ? html`<span class="task-state" title=${t.why}>${trouble}</span>` : null}
      <span class="gap"></span>
      ${t.scheduled ? null : html`<button type="button" class="text-btn" disabled=${t.state === "running"}
        title=${t.state === "running" ? "Once it stops working, it can become a side chat" : "It stops being a task and becomes a chat of its own"}
        onClick=${() => act("make_side_chat").then((ok) => ok && openChat(id))}>[ make side chat ]</button>`}
    </div>` : null}
    ${plan.length ? html`<div class="task-plan">
      <button type="button" class="plan-line" aria-expanded=${planOpen} onClick=${() => setPlanOpen(!planOpen)}>
        <span>plan ${ticked}/${plan.length}</span>${now && !planOpen ? html`<span class="plan-now">${"> "}${now.text}</span>` : null}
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
      <${Composer} conversation=${id} running=${data && data.running} waiting=${conv.sent} compacting=${conv.compacting} small
        onSend=${(text, attachments) => { end.sent(); return conv.say(text, attachments); }} />
    </div>
  </div>`;
}

// --- scheduled jobs ---------------------------------------------------------------------------------------------

// The jobs, laid out as the tasks are: those still to run on top, newest first; the done ones (a one-time job that has
// run, its run over) folded under "Done (N)" below, newest first. Opened, a job shows what it does, run now, pause or
// resume, delete, and its runs. Making and changing jobs is the agent's (or a task's): the person says what they want
// in their own words.
function Scheduled({ open, tick }) {
  const [got, setGot] = useState(null);
  const [expanded, setExpanded] = useState(null);
  const [asking, setAsking] = useState(null);                    // a job's id: delete it?
  const [problem, setProblem] = useState("");
  const [shown, setShown] = useKept("jobs-done-open", false);
  const load = () => sb.call("schedules").then((g) => { setGot(g); setProblem(""); }, (e) => setProblem(e.message));
  useEffect(() => { load(); }, [tick]);
  const act = (name, args) => sb.call(name, args).then(load, (e) => setProblem(e.message));
  if (!got) return html`<p class="quiet pad"><span class="sb-spinner"></span></p>`;
  if (!got.on) return html`<p class="quiet pad">Scheduling is off: the timekeeper plugin isn't running.</p>`;
  const over = (j) => !j.next_run && !j.paused && j.state !== "running";
  const active = got.jobs.filter((j) => !over(j)).reverse();
  const done = got.jobs.filter(over).sort((a, b) => (b.last_run || 0) - (a.last_run || 0));
  const row = (j) => {
    const on = expanded === j.id;
    return html`<li key=${j.id} class=${on ? "open" : ""}>
      <button type="button" class="row" aria-expanded=${on} onClick=${() => setExpanded(on ? null : j.id)}>
        <span class="row-top"><span class="num">#${j.number}</span><span class="row-title">${j.title}</span>
          ${j.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
          <span class=${`state${j.paused ? " paused" : j.state === "running" ? " running" : ""}`}>${j.paused ? "paused"
            : j.state === "running" ? "working" : j.next_text ? `next ${j.next_text}` : "done"}</span></span>
        <span class="row-detail">${j.schedule}${j.notify ? "" : " - silent"}${j.last_text ? ` - last ${j.last_text}${j.state && j.state !== "gone" && j.state !== "running" ? `, ${stateWord(j)}` : ""}` : ""}</span>
      </button>
      ${on ? html`<div class="job">
        <p class="job-prompt">${j.prompt}</p>
        <div class="task-acts">
          <button type="button" class="text-btn" onClick=${() => act("run_schedule", { job: j.id })}>[ run now ]</button>
          ${j.next_run || j.paused ? html`<button type="button" class="text-btn" onClick=${() => act("pause_schedule", { job: j.id, paused: !j.paused })}>${j.paused ? "[ resume ]" : "[ pause ]"}</button>` : null}
          <button type="button" class="text-btn" aria-pressed=${j.notify} title=${j.notify ? "Each run reports in the main chat, with a notification" : "Runs report nowhere: no message, no notification"}
            onClick=${() => act("notify_schedule", { job: j.id, notify: !j.notify })}>${j.notify ? "[ notify: on ]" : "[ notify: off ]"}</button>
          ${asking === j.id
            ? html`<span class="ask">delete it? <button type="button" class="text-btn bad" onClick=${() => { setAsking(null); act("remove_schedule", { job: j.id }); }}>yes</button> <button type="button" class="text-btn" onClick=${() => setAsking(null)}>no</button></span>`
            : html`<button type="button" class="text-btn" onClick=${() => setAsking(j.id)}>[ delete ]</button>`}
        </div>
        ${j.runs.length ? html`<h3 class="eyebrow">Runs</h3><ul class="rows runs">${j.runs.map((r) => html`<li key=${r.task}>
          <button type="button" class="row run" onClick=${() => open(r.task)}>
            <span class="row-top"><span class="row-title">${r.at_text}</span>
            ${r.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
            <span class=${`state ${r.state}`}>${stateWord(r)}</span><span class="run-open" aria-hidden="true">[ open ]</span></span>
          </button></li>`)}</ul>` : html`<p class="quiet">It hasn't run yet.</p>`}
      </div>` : null}
    </li>`;
  };
  return html`<div>
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    ${!got.jobs.length ? html`<p class="quiet pad">Nothing is scheduled. To schedule something, ask the agent, in your own words ("every weekday at 8, sum up my inbox", "remind me tomorrow at noon to call Ann"). A job runs a task by itself at its times, and its result shows in the main chat.</p>`
      : active.length ? html`<ul class="rows">${active.map(row)}</ul>` : html`<p class="quiet pad">Nothing left to run. The done jobs are below.</p>`}
    ${done.length ? html`<${Fold} open=${shown} set=${setShown}>Done (${done.length})</${Fold}>` : null}
    ${done.length && shown ? html`<ul class="rows folded">${done.map(row)}</ul>` : null}
    ${got.jobs.length ? html`<p class="quiet pad">To add a job or change one, ask the agent.</p>` : null}
  </div>`;
}
