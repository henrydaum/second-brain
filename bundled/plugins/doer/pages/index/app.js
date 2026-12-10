// The Doer page, at /doer. Left, the Doer's column: requests and their answers, and the box to type in. Under each
// answer one quiet line says how it came (a command ran, an agent wrote one, or an agent answered) and what the
// decision model made of the message. Right, the agents: one per command, newest first, each marked while it works
// (*) or waits on the person (!). One opens in the panel at ?t=<id>, with its conversation and a box to talk to it:
// that is how a command is changed. On a narrow screen the panel takes the page, by its button in the header.

import { html, mount, useState, useEffect, useRef, Button, Spinner, Icon, useCall, useAction, useKept, useAddress }
  from "/kit/v1/ui.js";
import { Markdown } from "/kit/v1/markdown.js";

const HOW = { ran: "ran", made: "written and run", answered: "answered by an agent" };

// Read a page member that yields, item by item, until the returned function is called.
function listen(name, args, onItem) {
  const it = sb.stream(name, args);
  let open = true;
  (async () => {
    try {
      for (;;) {
        const r = await it.next();
        if (r.done || !open) break;
        onItem(r.value);
      }
    } catch (e) { /* the stream ended: the next "changed" reads again */ }
  })();
  return () => { open = false; it.return(); };
}

// A box to type in, Enter to send (Shift+Enter for a new line). busy: sending; stop: shown in place of Send.
function Composer({ placeholder, onSend, busy, stop, small, draftKey }) {
  const [text, setText] = useKept(draftKey, "");
  const send = () => {
    const t = text.trim();
    if (!t || busy) return;
    onSend(t).then(() => setText(""), () => {});
  };
  return html`<div class=${`composer${small ? " small" : ""}`}>
    <textarea rows="1" value=${text} placeholder=${placeholder} aria-label="Message"
      onInput=${(ev) => setText(ev.currentTarget.value)}
      onKeyDown=${(ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send(); } }}></textarea>
    ${stop ? html`<button class="send stop" type="button" title="Stop" aria-label="Stop" onClick=${stop}>
        <span class="square"></span></button>`
      : html`<button class="send" type="button" title="Send" aria-label="Send" disabled=${!text.trim() || busy}
        onClick=${send}><${Icon} name="arrow-up" /></button>`}
  </div>`;
}

function App() {
  const [params, go] = useAddress();
  const open = params.get("t") || "";
  const [panel, setPanel] = useState(false);          // on a narrow screen: the panel instead of the column
  const agents = useCall("agents");
  const waiting = agents.data ? agents.data.filter((a) => a.needs).length : 0;
  const openAgent = (id) => { go(id ? `?t=${id}` : ""); setPanel(Boolean(id) || panel); };
  return html`<div class=${`doer${panel || open ? " panel-shown" : ""}`}>
    <header class="head">
      <h1>Doer</h1>
      <button class="text-btn narrow-only" type="button" onClick=${() => { setPanel(!(panel || open)); if (open) go(""); }}>
        ${panel || open ? "< Back to the Doer" : `Agents${waiting ? ` (${waiting} waiting)` : ""}`}
      </button>
    </header>
    <div class="split">
      <${Column} openAgent=${openAgent} />
      <aside class="panel">
        ${open ? html`<${AgentView} key=${open} id=${open} back=${() => openAgent("")} reload=${agents.reload} />`
          : html`<${Agents} agents=${agents} openAgent=${openAgent} />`}
      </aside>
    </div>
  </div>`;
}

// --- the column ------------------------------------------------------------------------------------------------

function Column({ openAgent }) {
  const log = useCall("history");
  const [say, saying] = useAction("say");
  const [clear, clearing] = useAction("clear");
  const end = useRef(null);
  const entries = log.data ? log.data.entries : [];
  const last = entries[entries.length - 1];
  useEffect(() => { end.current && end.current.scrollIntoView({ block: "end" }); },
    [entries.length, last && last.state, last && last.step]);
  return html`<section class="main">
    <div class="column" data-look="round">
      ${log.error ? html`<p class="problem">${log.error.message}</p>` : null}
      ${!log.data && !log.error ? html`<${Spinner} />` : null}
      ${log.data && !entries.length ? html`<p class="intro">Ask for something. If a saved command does it, it runs.
        If none does, an agent writes one and it runs; the next time you ask for that kind of thing, it just runs.
        Each command has its agent, on the right: open it to have the command changed.</p>` : null}
      ${entries.map((e) => html`<${Entry} key=${e.id} e=${e} openAgent=${openAgent} />`)}
      <div ref=${end}></div>
    </div>
    <div class="dock" data-look="round">
      ${saying.error ? html`<p class="problem">${saying.error.message}</p>` : null}
      <${Composer} placeholder="Ask the Doer" draftKey="draft" busy=${saying.busy}
        onSend=${(message) => say({ message }).then(log.reload)} />
      ${entries.length ? html`<button class="text-btn clear" type="button" disabled=${clearing.busy}
        onClick=${() => clear().then(log.reload)}>Clear the column</button>` : null}
    </div>
  </section>`;
}

function Entry({ e, openAgent }) {
  const how = [e.command && `${e.command}: ${HOW[e.how] || e.how}`, !e.command && e.how && HOW[e.how], e.jev]
    .filter(Boolean).join(" - ");
  const link = e.task ? (e.state === "working" ? "watch the agent" : e.command ? "change it" : "its agent") : "";
  return html`<div class="pair">
    <div class="msg user"><div class="bubble">${e.message}</div></div>
    <div class="msg doer">
      ${e.output ? html`<${Markdown} text=${e.output} />` : null}
      ${e.printed ? html`<details class="printed"><summary>What it printed</summary><pre>${e.printed}</pre></details>` : null}
      ${e.error ? html`<p class="problem">${e.error}</p>` : null}
      ${e.state === "working" ? html`<p class="step"><${Spinner} label=${e.step} /> ${e.step}</p>` : null}
      <p class="how">${how}${link ? html`${how ? " - " : ""}<button class="link" type="button"
        onClick=${() => openAgent(e.task)}>${link}</button>` : null}</p>
    </div>
  </div>`;
}

// --- the panel: the agents, and one agent --------------------------------------------------------------------------

function Agents({ agents, openAgent }) {
  const [drop] = useAction("drop");
  const [asking, setAsking] = useState("");
  if (agents.error) return html`<p class="problem pad">${agents.error.message}</p>`;
  if (!agents.data) return html`<div class="pad"><${Spinner} /></div>`;
  return html`<div>
    <h2 class="eyebrow">Agents and their commands</h2>
    ${!agents.data.length ? html`<p class="quiet">None yet. Each command the Doer learns gets an agent here.</p>` : null}
    <ul class="rows">
      ${agents.data.map((a) => html`<li key=${a.conversation}>
        <button class="row" type="button" onClick=${() => openAgent(a.conversation)}>
          <span class="row-title">
            ${a.needs ? html`<span class="mark needs" title="Waiting on you">!</span>` : null}
            ${a.running ? html`<span class="mark" title="Working">*</span>` : null}
            ${a.command || a.title}
          </span>
          <span class="row-detail">${a.command ? a.description : "no command yet"}</span>
          ${a.uses.length ? html`<span class="row-detail">calls ${a.uses.join(", ")}</span>` : null}
          ${a.command ? html`<span class="row-detail">${a.script} - run ${a.runs} ${a.runs === 1 ? "time" : "times"}</span>` : null}
        </button>
        ${asking === a.conversation ? html`<div class="ask">
            Delete ${a.command || "this agent"}${a.command ? `, its script ${a.script},` : ""} and its conversation?
            <button class="text-btn bad" type="button" onClick=${() => drop({ conversation: a.conversation })
              .then(agents.reload, () => {})}>Delete</button>
            <button class="text-btn" type="button" onClick=${() => setAsking("")}>Keep</button>
          </div>`
          : html`<button class="text-btn drop" type="button" title="Delete" onClick=${() => setAsking(a.conversation)}>x</button>`}
      </li>`)}
    </ul>
  </div>`;
}

function AgentView({ id, back, reload }) {
  const read = useCall("transcript", { conversation: id });
  const [send, sending] = useAction("send");
  const [halt] = useAction("halt");
  const [live, setLive] = useState("");                 // what the model writes now, until its node lands
  const end = useRef(null);
  useEffect(() => listen("follow", { conversation: id }, (item) => {
    if (item.type === "text") setLive((s) => s + item.delta);
    else if (item.type === "changed" || item.type === "done") { setLive(""); read.reload(); reload(); }
  }), [id]);
  const items = read.data ? read.data.items : [];
  useEffect(() => { end.current && end.current.scrollIntoView({ block: "end" }); }, [items.length, live.length > 0]);
  if (read.error) return html`<div class="pad"><button class="text-btn" onClick=${back}>${"<"} Agents</button>
    <p class="problem">${read.error.message}</p></div>`;
  const d = read.data;
  return html`<div class="agent">
    <div class="panel-head">
      <button class="text-btn" type="button" onClick=${back}>${"<"} Agents</button>
      <span class="agent-title">${d ? d.command || d.title : ""}</span>
      <span class="state">${d ? (d.running ? "working" : d.needs ? "waiting on you" : "") : ""}</span>
    </div>
    <div class="transcript" data-look="round">
      ${!d ? html`<${Spinner} />` : null}
      ${items.map((it, i) => html`<${Item} key=${i} it=${it} />`)}
      ${live ? html`<div class="msg agent"><${Markdown} text=${live} /></div>` : null}
      <div ref=${end}></div>
    </div>
    <div class="dock small" data-look="round">
      ${sending.error ? html`<p class="problem">${sending.error.message}</p>` : null}
      <${Composer} small placeholder="Message this agent" draftKey=${`draft-${id}`} busy=${sending.busy}
        stop=${d && d.running ? () => halt({ conversation: id }) : null}
        onSend=${(text) => send({ conversation: id, text }).then(() => { read.reload(); reload(); })} />
    </div>
  </div>`;
}

function Item({ it }) {
  if (it.who === "you") return html`<div class="msg user"><div class="bubble">${it.text}</div></div>`;
  if (it.who === "agent") return html`<div class="msg agent"><${Markdown} text=${it.text} /></div>`;
  if (it.who === "tool") return html`<p class="line">> ${it.text}</p>`;
  if (it.who === "note") return html`<p class="line">${it.text}</p>`;
  return html`<details class="brief">
    <summary>${it.brief ? "The Doer's brief" : "From the Doer"}</summary>
    <div class="brief-text">${it.brief ? `${it.brief}\n\n${it.text}` : it.text}</div>
  </details>`;
}

mount(App);
