// The side panels, in the kit's Blocky look. The left one lists the chats: the main chat, then the side chats.
// The right one shows what grew out of the open chat, in three tabs: its tasks (one opens in the panel, with its
// own transcript and a box to message it), the scheduled jobs (one opens in the panel as pages, a level deeper each:
// the job, its past runs, a run; the agent makes and changes them, when asked) and its files.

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
// view: where the panel is, from the address ({j, p, r, t}: see Scheduled); openView goes there, back one level up.
export function RightPanel({ tab, setTab, view, openView, back, openTask, openChat, tasks, more, chat, files, tick }) {
  if (view.t) return html`<div class="panel-body"><${TaskView} id=${view.t} back=${back} openChat=${openChat} tick=${tick}
    backTitle=${view.j ? (view.p ? "Back to the runs" : "Back to the job") : "Back to the tasks"} /></div>`;
  if (view.j) return html`<div class="panel-body"><${JobPages} id=${view.j} runs=${view.p === "runs"} run=${view.r} openView=${openView} back=${back} tick=${tick} /></div>`;
  const tabs = [{ id: "tasks", label: "Tasks" }, { id: "scheduled", label: "Scheduled" }, { id: "files", label: "Files" }];
  return html`<div class="panel-body">
    <header class="panel-head tabs-head">
      <div class="tabs" role="tablist">
        ${tabs.map((t) => html`<button type="button" role="tab" aria-selected=${tab === t.id} onClick=${() => setTab(t.id)}>${t.label}</button>`)}
      </div>
    </header>
    <div class="panel-scroll">
      ${tab === "tasks" ? html`<${Tasks} tasks=${tasks.tasks} done=${tasks.done} more=${more} open=${openTask} />` : null}
      ${tab === "scheduled" ? html`<${Scheduled} openView=${openView} tick=${tick} />` : null}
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
function TaskView({ id, back, backTitle, openChat, tick }) {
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
      <button type="button" class="text-btn task-back" onClick=${back} title=${backTitle}>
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

// A job is opened as pages in the panel, each a level deeper, and back goes one level up: the job (what it does,
// what to do about it, its last run), its past runs, and one run (a brief's opens its task; a script's shows what it
// returned). Where the panel is comes from the address: j (a job), p=runs (its past runs), r (a script's run), t (a
// task); see app.js. Making and changing jobs is the agent's (or a task's): the person says what they want in their
// own words.

// What the last run, or a run, came to: working, failed or done. A run failed when it ended for a reason other than
// finishing, or the person or the agent stopping it.
const FINE = ["finished", "ready", "stopped by you", "stopped by the agent"];
const failed = (r) => r.state !== "running" && Boolean(r.why) && !FINE.includes(r.why);
const runWord = (r) => (r.state === "running" ? "working" : failed(r) ? "failed" : "done");

// The jobs (timekeeper.jobs_list), read again when something changes: {got, problem, act}. act calls one of the page's
// methods and reads the jobs again.
function useJobs(tick) {
  const [got, setGot] = useState(null);
  const [problem, setProblem] = useState("");
  const load = () => sb.call("schedules").then((g) => { setGot(g); setProblem(""); }, (e) => setProblem(e.message));
  useEffect(() => { load(); }, [tick]);
  const act = (name, args) => sb.call(name, args).then((r) => { load(); return r; }, (e) => { setProblem(e.message); return null; });
  return { got, problem, setProblem, act };
}

// The list, laid out as the tasks are: those still to run on top, newest first; the done ones (a one-time job that has
// run, its run over) folded under "Done (N)" below, newest first. A row is drawn as a task's is: the job's name on
// top, with a word when something is up (working, paused, failed, done), and its next run (or its last) beneath, in
// grey; a click opens the job.
function Scheduled({ openView, tick }) {
  const { got, problem, setProblem } = useJobs(tick);
  const [shown, setShown] = useKept("jobs-done-open", false);
  if (!got) return problem ? html`<p class="problem" role="alert">${problem}</p>` : html`<p class="quiet pad"><span class="sb-spinner"></span></p>`;
  if (!got.on) return html`<p class="quiet pad">Scheduling is off: the timekeeper plugin isn't running.</p>`;
  const over = (j) => !j.next_run && !j.paused && j.state !== "running";
  const active = got.jobs.filter((j) => !over(j)).reverse();
  const done = got.jobs.filter(over).sort((a, b) => (b.last_run || 0) - (a.last_run || 0));
  const row = (j) => {
    const bad = j.last_text && failed(j);
    const word = j.state === "running" ? "working" : j.paused ? "paused" : bad ? "failed" : j.next_text ? "" : "done";
    const when = j.next_text ? `next ${j.next_text}` : j.last_text ? `last ran ${j.last_text}` : "";
    return html`<li key=${j.id}>
      <button type="button" class="row" onClick=${() => openView({ j: j.id })}>
        <span class="row-top"><span class="num">#${j.number}</span><span class="row-title">${j.title}</span>
          ${j.script ? html`<span class="job-kind" title="Runs a script, with no model">script</span>` : null}
          ${j.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
          ${word ? html`<span class=${`state${j.paused ? " paused" : j.state === "running" ? " running" : bad ? " failed" : ""}`}>${word}</span>` : null}</span>
        ${when ? html`<span class="row-detail">${when}</span>` : null}
      </button>
    </li>`;
  };
  return html`<div>
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    ${!got.jobs.length ? html`<p class="quiet pad">Nothing is scheduled. To schedule something, ask the agent, in your own words ("every weekday at 8, sum up my inbox", "remind me tomorrow at noon to call Ann"). A job runs a task, or a script, by itself at its times, and its result comes as a notification.</p>`
      : active.length ? html`<ul class="rows">${active.map(row)}</ul>` : html`<p class="quiet pad">Nothing left to run. The done jobs are below.</p>`}
    ${done.length ? html`<${Fold} open=${shown} set=${setShown}>Done (${done.length})</${Fold}>` : null}
    ${done.length && shown ? html`<ul class="rows folded">${done.map(row)}</ul>` : null}
    ${got.jobs.length ? html`<p class="quiet pad">To add a job or change one, ask the agent.</p>` : null}
  </div>`;
}

// A job opened in the panel: the job's own page, its past runs (runs), or a script's run (run: its id). openView goes
// a level deeper, back one level up.
function JobPages({ id, runs, run, openView, back, tick }) {
  const { got, problem, setProblem, act } = useJobs(tick);
  const job = got && got.on ? got.jobs.find((j) => String(j.id) === String(id)) : null;
  const head = html`<header class="panel-head">
    <button type="button" class="text-btn task-back" onClick=${back} title=${run ? "Back to the runs" : runs ? "Back to the job" : "Back to the scheduled jobs"}>
      <span>${"<"}</span>${job ? html`<span class="num">#${job.number}</span>` : null}<span class="task-title">${job ? job.title : ""}</span>
    </button>
  </header>`;
  const body = !got ? (problem ? null : html`<p class="quiet pad"><span class="sb-spinner"></span></p>`)
    : !job ? html`<p class="quiet pad">That job is gone.</p>`
    : run ? html`<${ScriptRun} job=${job} run=${job.runs.find((r) => String(r.run) === String(run))} />`
    : runs ? html`<${PastRuns} job=${job} openView=${openView} />`
    : html`<${Job} job=${job} act=${act} openView=${openView} back=${back} />`;
  return html`<div class="task-view">
    ${head}
    ${problem ? html`<p class="problem" role="alert" onClick=${() => setProblem("")}>${problem}</p>` : null}
    <div class="panel-scroll">${body}</div>
  </div>`;
}

// Opens one of a job's runs: a brief's run is a task; a script's run is shown here.
const runView = (job, r, runs) => (r.task ? { j: job.id, ...(runs ? { p: "runs" } : {}), t: r.task }
  : { j: job.id, ...(runs ? { p: "runs" } : {}), r: r.run });

// The job's own page: four keys in a square (run now, pause, notify, delete), when it runs, what it does (the brief,
// folded to a few lines, or the script, which opens in the viewer), its last run, and the way to its past runs.
function Job({ job, act, openView, back }) {
  const [asking, setAsking] = useState(false);              // delete it?
  const [whole, setWhole] = useState(false);                // the whole brief, not its first lines
  const last = job.runs[0];
  const canPause = Boolean(job.next_run || job.paused);
  const when = job.paused ? `${job.schedule}, paused` : job.next_text ? `${job.schedule}, next ${job.next_text}`
    : `${job.schedule}, done: a one-time job that has run`;
  return html`<div class="job-page">
    <div class="job-keys">
      <button type="button" class="text-btn" onClick=${() => act("run_schedule", { job: job.id })}>[ run now ]</button>
      <button type="button" class="text-btn" disabled=${!canPause} title=${canPause ? "" : "A one-time job that has run: ask the agent for a new time"}
        onClick=${() => act("pause_schedule", { job: job.id, paused: !job.paused })}>${job.paused ? "[ resume ]" : "[ pause ]"}</button>
      <button type="button" class="text-btn" aria-pressed=${job.notify} title=${job.notify ? "Each run ends with a notification" : "Runs report nowhere: no message, no notification"}
        onClick=${() => act("notify_schedule", { job: job.id, notify: !job.notify })}>${job.notify ? "[ notify: on ]" : "[ notify: off ]"}</button>
      ${asking
        ? html`<span class="ask">delete it? <button type="button" class="text-btn bad" onClick=${() => { setAsking(false); act("remove_schedule", { job: job.id }).then((r) => r !== null && back()); }}>yes</button> <button type="button" class="text-btn" onClick=${() => setAsking(false)}>no</button></span>`
        : html`<button type="button" class="text-btn" onClick=${() => setAsking(true)}>[ delete ]</button>`}
    </div>
    <p class="job-when">${when}</p>
    ${job.script ? html`<h3 class="eyebrow">Script</h3>
      <p class="job-script"><button type="button" class="file-name" onClick=${() => viewFile(job.script_path)} title=${job.script_path}>${job.script}</button></p>`
    : html`<button type="button" class="eyebrow job-fold" aria-expanded=${whole} onClick=${() => setWhole(!whole)}>
        <span>Brief</span><span>${whole ? "-" : "+"}</span></button>
      <p class=${`job-prompt${whole ? "" : " clamped"}`} onClick=${() => !whole && setWhole(true)}>${job.prompt}</p>`}
    <h3 class="eyebrow">Last run</h3>
    ${last ? html`<button type="button" class="row run" onClick=${() => openView(runView(job, last, false))}>
        <span class="row-top"><span class="row-title">${last.at_text}</span>
          ${last.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
          <span class=${`state${failed(last) ? " failed" : ""}`}>${runWord(last)}</span><span class="run-open" aria-hidden="true">${">"}</span></span>
        ${failed(last) ? html`<span class="row-detail">${last.why}</span>`
          : job.said ? html`<span class="run-said">${plain(job.said)}</span>` : null}
      </button>
      ${job.runs.length > 1 ? html`<button type="button" class="text-btn job-more" onClick=${() => openView({ j: job.id, p: "runs" })}>[ See past runs (${job.runs.length}) ]</button>` : null}`
    : html`<p class="quiet">It hasn't run yet.</p>`}
  </div>`;
}

// A job's past runs, newest first; each opens: a brief's in its task, a script's in what it returned.
function PastRuns({ job, openView }) {
  return html`<div>
    <h3 class="eyebrow">Past runs</h3>
    ${job.runs.length ? html`<ul class="rows">${job.runs.map((r) => html`<li key=${r.task || r.run}>
      <button type="button" class="row run" onClick=${() => openView(runView(job, r, true))}>
        <span class="row-top"><span class="row-title">${r.at_text}</span>
          ${r.state === "running" ? html`<span class="sb-spinner" aria-hidden="true"></span>` : null}
          <span class=${`state${failed(r) ? " failed" : ""}`}>${runWord(r)}</span><span class="run-open" aria-hidden="true">${">"}</span></span>
        ${failed(r) ? html`<span class="row-detail">${r.why}</span>` : r.said ? html`<span class="row-detail">${plain(r.said)}</span>` : null}
      </button></li>`)}</ul>` : html`<p class="quiet">It hasn't run yet.</p>`}
  </div>`;
}

// One run of a script job: when, how it went, and what it returned (or why it failed), whole.
function ScriptRun({ job, run }) {
  if (!run) return html`<p class="quiet pad">That run is no longer kept: a job keeps its last 10 runs.</p>`;
  return html`<div class="job-page">
    <h3 class="eyebrow">Run</h3>
    <p class="job-when">${run.at_text}, ${run.state === "running" ? "working" : failed(run) ? "failed" : "finished"}
      ${run.state === "running" ? html` <span class="sb-spinner" aria-hidden="true"></span>` : null}</p>
    ${run.state === "running" ? null : html`<h3 class="eyebrow">${failed(run) ? "What went wrong" : "What it returned"}</h3>
      ${run.said ? html`<pre class="run-output">${run.said}</pre>` : html`<p class="quiet">Nothing.</p>`}`}
  </div>`;
}
