// The chat page, at /chat (the main chat) and /chat?c=<id> (a side chat); &t=<id> opens a task in the right panel, and
// &j=<id> a scheduled job (with &p=runs its past runs, and &r=<id> one of a script's runs, or &t= one of a brief's).
// /chat?small shows only the newest exchange, the person's last message and what came of it, with the box and no
// panels: for a small window beside other work (a popup on the desktop).
//
// Three zones. The centre is the open chat and nothing else: no header, the messages, and the box to write in, which
// sits in the middle under the logo while the chat is empty. The left panel lists the chats; the right one holds the
// chat's tasks, the scheduled jobs and the chat's files. Each panel is shown and hidden by one button (Toggle) at the
// window's outer corner on its side, where the panel opens: the button is in the same place whether the panel is
// open or not, so a second click undoes the first without the pointer moving. On a wide screen the panels are
// columns, made wider or narrower by dragging their inner edge (Handle); both kept with sb.keep. Narrower than
// 70rem the right panel is a sheet over the centre; on a phone both are. Panels come and go at once, with no
// sliding. Bubbles and the composer are rounded (the kit's Round look, data-look="round") and the chat columns
// scroll smoothly: what looks like more than Python made it is Rounded; everything else is Blocky.
//
// What changes elsewhere (a chat's turn, a task, a job) comes through the plugin's watch stream; the open chat's own
// words come through its follow stream (chat.js).

import { html, mount, useState, useEffect, useRef, useKept, useAddress, useCrumbs } from "/kit/v1/ui.js";
import { useConversation, Messages, Composer, Latest, useEnd, usePrefs, listen } from "./chat.js";
import { LeftPanel, RightPanel } from "./panels.js";

const PHONE = matchMedia("(max-width: 47.99rem)");        // both panels are sheets
const NARROW = matchMedia("(max-width: 69.99rem)");       // the right panel is a sheet
const DONE = 20;                                          // done tasks read at a time, for the Tasks tab's fold

function useMedia(query) {
  const [on, set] = useState(query.matches);
  useEffect(() => {
    const changed = () => set(query.matches);
    query.addEventListener("change", changed);
    return () => query.removeEventListener("change", changed);
  }, [query]);
  return on;
}

// Takes answers in the order they were asked for: a read that was overtaken by a later one is dropped, so a slow old
// answer never replaces a newer one. take(promise, set, fail).
function useInOrder() {
  const at = useRef({ asked: 0, shown: 0 });
  return (promise, set, fail) => {
    const mine = ++at.current.asked;
    const ours = (fn) => (value) => { if (mine > at.current.shown) { at.current.shown = mine; fn(value); } };
    promise.then(ours(set), fail ? ours(fail) : () => {});
  };
}

function Page() {
  const [params, go] = useAddress();
  return params.has("small") ? html`<${Small} id=${params.get("c") || ""} go=${go} />` : html`<${App} />`;
}

function Small({ id, go }) {
  const whole = (more) => go({ ...(id ? { c: id } : {}), ...more });      // the usual page, at this chat
  return html`<div class="chat-app small">
    <${Centre} key=${id} id=${id} main=${!id} small tasks=${NONE} onTask=${(t) => whole({ t })} gone=${() => go({})} setFiles=${ignore} />
  </div>`;
}
const NONE = [], ignore = () => {};

function App() {
  const [params, go] = useAddress();
  const chosen = params.get("c") || "";                   // "" is the main chat
  const task = params.get("t") || "";
  const view = { j: params.get("j") || "", p: params.get("p") || "", r: params.get("r") || "", t: task };
  const inView = Boolean(view.t || view.j);                // something is open in the right panel
  const phone = useMedia(PHONE);
  const narrow = useMedia(NARROW);
  const [left, setLeft] = useKept("left", true);           // the columns, on a wide screen
  const [right, setRight] = useKept("right", true);
  const [leftWidth, setLeftWidth] = useKept("left-width", 0);   // px a column was dragged to; 0 for the usual
  const [rightWidth, setRightWidth] = useKept("right-width", 0);
  const [dragging, setDragging] = useState(null);           // {side, px} while a column's edge is dragged
  const [sheet, setSheet] = useState("");                  // "left" or "right": the sheet open over the centre
  const [tab, setTab] = useKept("tab", "tasks");
  const [tick, setTick] = useState(0);                     // something changed somewhere: read the lists again
  const [chats, setChats] = useState(null);
  const [taskList, setTaskList] = useState({ tasks: [], done: 0 });   // the open chat's: tasks() for its id
  const [doneCount, setDoneCount] = useState(DONE);        // how many of its done tasks to read
  const [files, setFiles] = useState([]);                  // the files of its turns on screen, from its transcript

  const takeChats = useInOrder(), takeTasks = useInOrder();

  // One stream for every change to the chats, tasks and jobs. Changes made while it was cut are not sent again, so the
  // lists are read afresh when it is opened again, and when the page is seen again or the shell had lost touch.
  useEffect(() => {
    let alive = true, stop = null;
    const again = () => setTick((t) => t + 1);
    const open = () => { stop = listen("watch", {}, again, () => setTimeout(() => { if (alive) { open(); again(); } }, 2000)); };
    open();
    const off = sb.on("changed", (e) => { if (e.reason !== "used") again(); });
    return () => { alive = false; if (stop) stop(); off(); };
  }, []);
  useEffect(() => { takeChats(sb.call("chats"), setChats); }, [tick]);

  const mainId = chats && chats.main ? chats.main.conversation : "";
  const id = chosen;                                       // "" is the main chat to every method: nothing to wait for
  useEffect(() => {
    takeTasks(sb.call("tasks", { conversation: id, done: doneCount }), setTaskList, () => setTaskList({ tasks: [], done: 0 }));
  }, [id, tick, doneCount]);
  useEffect(() => { setFiles([]); setDoneCount(DONE); }, [id]);
  const tasks = taskList.tasks;

  const leftSheet = phone;
  const rightSheet = narrow;
  const address = (c, t) => {
    const next = {};
    if (c) next.c = c;
    if (t) next.t = t;
    return next;
  };
  const closeTask = () => go(address(chosen, ""), { replace: true });
  // What is open in the right panel, kept in the address beside the chat: going deeper adds a level, back takes the
  // deepest off (a run or a task, then the past runs, then the job).
  const toView = (v) => {
    const next = address(chosen, v.t);
    for (const k of ["j", "p", "r"]) if (v[k]) next[k] = String(v[k]);
    return next;
  };
  const back = () => go(toView(view.t || view.r ? { j: view.j, p: view.p } : view.p ? { j: view.j } : {}), { replace: true });

  // A task in the address (?t=) is shown: its panel opens with it, and hiding the panel takes it out of the address,
  // so a link to it opens it again.
  const leftShown = leftSheet ? sheet === "left" : left;
  const rightShown = rightSheet ? sheet === "right" : right;
  const showLeft = (on) => (leftSheet ? setSheet(on ? "left" : "") : setLeft(on));
  const showRight = (on) => {
    if (!on && inView) closeTask();
    if (rightSheet) setSheet(on ? "right" : ""); else setRight(on);
  };
  const shutSheet = () => (sheet === "right" ? showRight(false) : setSheet(""));
  useEffect(() => { if (inView) showRight(true); }, [inView]);
  useEffect(() => { setSheet(inView && narrow ? "right" : ""); }, [phone, narrow]);
  useEffect(() => {
    if (!sheet) return undefined;
    const key = (e) => { if (e.key === "Escape" && !e.defaultPrevented) { e.preventDefault(); shutSheet(); } };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [sheet, inView]);

  const goChat = (c) => { go(address(c === mainId ? "" : c, "")); if (leftSheet) setSheet(""); };
  const openTask = (t) => { go(address(chosen, t)); showRight(true); };
  const openView = (v) => { go(toView(v)); showRight(true); };


  const width = (side) => (dragging && dragging.side === side ? dragging.px : side === "left" ? leftWidth : rightWidth);
  const panel = (side, isSheet, shown, body) => html`<aside class=${`side ${side}${isSheet ? " sheet" : ""}${shown ? " open" : ""}`}
      aria-label=${side === "left" ? "Chats" : "Tasks, schedules and files"} hidden=${!isSheet && !shown} inert=${isSheet && !shown}>
    ${body}
    ${isSheet ? null : html`<${Handle} side=${side} px=${width(side)} other=${width(side === "left" ? "right" : "left")}
      drag=${(px) => setDragging(px === null ? null : { side, px })}
      keep=${(px) => (side === "left" ? setLeftWidth(px) : setRightWidth(px))} />`}
  </aside>`;
  const columns = {};
  if (width("left")) columns["--lw"] = `${width("left")}px`;
  if (width("right")) columns["--rw"] = `${width("right")}px`;

  return html`<div style=${columns} class=${`chat-app${dragging ? " dragging" : ""}${leftSheet || !left ? " left-shut" : ""}${rightSheet || !right ? " right-shut" : ""}`}>
    <${Toggle} side="left" shown=${leftShown} show=${showLeft} />
    ${panel("left", leftSheet, leftShown, html`<${LeftPanel} chats=${chats} current=${id} go=${goChat} />`)}
    <${Centre} key=${id} id=${id} main=${!id || id === mainId} tasks=${tasks} onTask=${openTask}
      gone=${() => goChat("")} setFiles=${setFiles} />
    ${panel("right", rightSheet, rightShown, html`<${RightPanel} tab=${tab} setTab=${setTab}
        view=${view} openView=${openView} back=${back} openTask=${openTask} openChat=${(c) => go(address(c, ""))} tasks=${taskList} more=${() => setDoneCount((n) => n + DONE)} chat=${id} files=${files}
        tick=${tick} />`)}
    ${sheet ? html`<div class="scrim" onClick=${shutSheet}></div>` : null}
    <${Toggle} side="right" shown=${rightShown} show=${showRight} count=${tasks.filter((t) => t.state === "running").length} />
  </div>`;
}

// The button that shows and hides a side panel, at the window's corner on that side (the panel's header leaves it
// room). Its glyph is a window with that side's strip, filled while the panel is open. count: tasks working, shown
// beside it while the right panel is hidden.
const PANEL = {                                             // pixels, on a grid of 16
  frame: "M1 2h14v12H1zM2 3v10h12V3z",
  left: { line: "M5 3h1v10H5z", strip: "M2 3h3v10H2z" },
  right: { line: "M10 3h1v10h-1z", strip: "M11 3h3v10h-3z" },
};

function Toggle({ side, shown, show, count = 0 }) {
  const what = side === "left" ? "the chats" : "tasks, schedules and files";
  return html`<button type="button" class=${`toggle ${side}${shown ? " on" : ""}`} aria-expanded=${shown}
      aria-label=${`${shown ? "Hide" : "Show"} ${what}`} title=${`${shown ? "Hide" : "Show"} ${what}`} onClick=${() => show(!shown)}>
    <svg viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges">
      <path fill-rule="evenodd" d=${PANEL.frame} /><path d=${PANEL[side].line} />${shown ? html`<path d=${PANEL[side].strip} />` : null}
    </svg>
    ${!shown && count ? html`<span class="toggle-count" aria-label=${`${count} working`}>${count}</span>` : null}
  </button>`;
}

// The edge of a side column, dragged to make it wider or narrower (within LIMITS, and leaving the centre CENTRE_MIN);
// double-click it, or Home, for the usual width again; the arrow keys move it too. px: its width now (0: the usual);
// other: the other column's; drag(px) while it moves (null when it stops); keep(px) when it stops.
const LIMITS = { left: [192, 448], right: [288, 768] };     // px, at least and at most
const USUAL = { left: 272, right: 384 };                    // 17rem and 24rem, as style.css has them
const CENTRE_MIN = 360;

function Handle({ side, px, other, drag, keep }) {
  const clamp = (want) => {
    const [least, most] = LIMITS[side];
    const room = window.innerWidth - (other || USUAL[side === "left" ? "right" : "left"]) - CENTRE_MIN;
    return Math.round(Math.max(least, Math.min(want, most, room)));
  };
  const start = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const handle = e.currentTarget;
    const column = handle.parentElement.getBoundingClientRect();
    handle.setPointerCapture(e.pointerId);
    let last = px || USUAL[side], moved = false, over = false;
    // The drag ends on the release, or at the first move with the button up: a release the page never hears (over
    // another frame, outside the window, a capture the browser dropped) must not leave the edge stuck to the pointer.
    const move = (m) => {
      if (!(m.buttons & 1)) return stop();
      moved = true;
      last = clamp(side === "left" ? m.clientX - column.left : column.right - m.clientX);
      drag(last);
    };
    const stop = () => {
      if (over) return;
      over = true;
      for (const [name, fn] of HEARD) { handle.removeEventListener(name, fn); window.removeEventListener(name, fn); }
      drag(null);
      if (moved) keep(last);                                 // a click alone leaves the width as it was
    };
    const HEARD = [["pointermove", move], ["pointerup", stop], ["pointercancel", stop], ["lostpointercapture", stop], ["blur", stop]];
    for (const [name, fn] of HEARD) (name === "blur" ? window : handle).addEventListener(name, fn);
    window.addEventListener("pointerup", stop);
  };
  const key = (e) => {
    const step = e.shiftKey ? 64 : 16, now = px || USUAL[side];
    const wider = side === "left" ? "ArrowRight" : "ArrowLeft", narrower = side === "left" ? "ArrowLeft" : "ArrowRight";
    if (e.key === wider) keep(clamp(now + step));
    else if (e.key === narrower) keep(clamp(now - step));
    else if (e.key === "Home") keep(0);
    else return;
    e.preventDefault();
  };
  return html`<div class=${`handle ${side}`} role="separator" aria-orientation="vertical" tabindex="0"
    aria-label=${`Width of the ${side === "left" ? "chats" : "tasks"} panel`} aria-valuenow=${px || USUAL[side]}
    aria-valuemin=${LIMITS[side][0]} aria-valuemax=${LIMITS[side][1]}
    title="Drag to widen or narrow; double-click for the usual width"
    onPointerDown=${start} onDblClick=${() => keep(0)} onKeyDown=${key}></div>`;
}

function Centre({ id, main, small, tasks, onTask, gone, setFiles }) {
  const all = useConversation(id, { onGone: gone });
  const conv = small ? newest(all) : all;
  const prefs = usePrefs();
  const scroller = useRef(null);
  const { data } = conv;
  const lastItem = conv.items.length ? conv.items[conv.items.length - 1].id : "";
  const first = small && conv.items.length ? conv.items[0].key || conv.items[0].id : "";
  const end = useEnd(scroller, id + first, [lastItem, conv.live, conv.sent, data && data.running],
    small && prefs.after_sending === "top" ? "start" : prefs.after_sending);
  useCrumbs(data ? [main ? "Main chat" : data.title] : []);
  useEffect(() => {
    if (data) setFiles(data.files);
  }, [data]);
  const empty = data && !conv.items.length && !data.running && !conv.sent;

  return html`<section class="centre" aria-label=${main ? "Main chat" : data ? data.title : "Chat"}>
    <div class=${`scroll${empty ? " empty" : ""}`} ref=${scroller} onScroll=${end.onScroll} data-look="round">
      ${conv.error ? html`<p class="problem pad">${conv.error.message}</p>` : null}
      ${!data ? html`<div class="loading"><span class="sb-spinner" aria-label="Loading"></span></div>`
        : empty ? html`<div class="hello"><div class="logotype" role="img" aria-label="Second Brain"></div></div>`
        : html`<${Messages} conv=${conv} tasks=${tasks} onTask=${onTask} scroller=${scroller} />`}
      <div class="dock">
        <${Latest} end=${end} />
        <${Composer} conversation=${id} running=${data && data.running} waiting=${conv.sent} compacting=${conv.compacting} autofocus
          onSend=${(text, attachments) => { end.sent(); return conv.say(text, attachments); }} />
      </div>
    </div>
  </section>`;
}

// A conversation from the person's last message on.
function newest(conv) {
  const at = conv.items.findLastIndex((i) => i.type === "user" && i.from === "person" && !i.node);
  return at < 0 ? conv : { ...conv, items: conv.items.slice(at), more: false };
}

mount(Page);
