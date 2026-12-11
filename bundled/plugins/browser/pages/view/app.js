// The browser page: the agent's tab, live (the plugin's watch stream ticks, and each new picture is read through
// sb.url), with what happened beside it. "Take over" makes the tab yours: your clicks, keys and addresses go to it,
// the agent's are refused, and nothing you do is judged. "Give back" returns it, and the agent is told.

import { html, mount, useState, useEffect, useRef, useCallback, Page, Cluster, Button, Select, Empty, Callout, Spinner,
  useCall, useAddress } from "/kit/v1/ui.js";

function App() {
  const [params, go] = useAddress();
  const tabs = useCall("tabs");
  const list = tabs.data || [];
  const key = params.get("tab") || (list[0] && list[0].key) || "";
  const tab = list.find((t) => t.key === key);

  if (tabs.loading && !tabs.data) return html`<${Page} title="Browser"><${Spinner} /><//>`;
  if (!tab) {
    return html`<${Page} title="Browser">
      <${Empty} title="No tab is open">The agent opens one when it browses. You can open your own here.<//>
      <${Address} onGo=${async (url) => { const got = await sb.call("person", { key: "", action: "go", args: { url } }); go({ tab: got.key }); tabs.reload(); }} />
    <//>`;
  }
  const choose = list.length > 1
    ? html`<${Select} aria-label="Tab" value=${key} options=${list.map((t) => ({ value: t.key, label: t.label }))}
        onChange=${(e) => go({ tab: e.target.value })} />`
    : null;
  return html`<${Tab} key=${key} tab=${tab} choose=${choose} reload=${tabs.reload} />`;
}

// One tab: its picture, the controls, and its story.
function Tab({ tab, choose, reload }) {
  const { src, live } = usePicture(tab.key, reload);
  const mine = live ? live.person : tab.person;
  const [error, setError] = useState(null);
  const act = useActions(tab.key, setError);
  const url = (live && live.url) || tab.url;

  const actions = html`<${Cluster} gap="0.5rem">
    ${choose}
    ${mine
      ? html`<${Button} variant="secondary" onClick=${() => act("give").then(reload)}>Give back<//>`
      : html`<${Button} onClick=${() => act("take").then(reload)}>Take over<//>`}
  <//>`;
  return html`<${Page} title=${tab.label} subtitle=${url} wide actions=${actions}>
    ${error ? html`<${Callout} tone="bad" title="That did not work">${error}<//>` : null}
    ${mine ? html`<${Address} onGo=${(u) => act("go", { url: u })} onBack=${() => act("back")}
        onText=${(t) => act("text", { text: t })} />` : null}
    <div class="browser">
      <${Screen} src=${src} mine=${mine} act=${act} />
      <${Story} events=${tab.events} />
    </div>
  <//>`;
}

// The tab's latest picture: the watch stream says when there is a new one, and only the newest is read.
function usePicture(key, reload) {
  const [src, setSrc] = useState(null);
  const [live, setLive] = useState(null);
  useEffect(() => {
    let on = true, loading = false, want = 0, shown = -1, events = -1;
    const load = async () => {
      if (loading || want === shown || !on) return;
      loading = true;
      const n = want;
      const address = await sb.url("frame", { key, n });
      const img = new Image();
      img.onload = img.onerror = () => { if (on) setSrc(address); shown = n; loading = false; load(); };
      img.src = address;
    };
    const stream = sb.stream("watch", { key })[Symbol.asyncIterator]();
    (async () => {
      try {
        for (;;) {
          const { value, done } = await stream.next();
          if (done || !on) break;
          setLive(value);
          want = value.n;
          load();
          if (value.events !== events) { events = value.events; reload(); }
        }
      } catch (e) { /* the tab closed, or the page is going: the list says so when it reads again */ }
    })();
    return () => { on = false; stream.return && stream.return(); };
  }, [key]);
  return { src, live };
}

// What the person does goes through one member, in order: a key typed fast arrives as typed.
function useActions(key, setError) {
  const queue = useRef(Promise.resolve());
  return useCallback((action, args = {}) => {
    const run = queue.current.then(() => sb.call("person", { key, action, args }))
      .then((got) => { setError(null); return got; }, (e) => { setError(e.message); });
    queue.current = run;
    return run;
  }, [key, setError]);
}

const NAMED = new Set(["Enter", "Tab", "Escape", "Backspace", "Delete", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
  "PageUp", "PageDown", "Home", "End", " "]);

// The picture. While the tab is yours, a click there clicks the page, and keys typed with it focused go to it.
function Screen({ src, mine, act }) {
  const box = useRef(null);
  const where = (e) => {   // as a fraction of the picture, which is the page's whole view
    const r = box.current.querySelector("img").getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
  };
  const wheel = useRef(0);
  const onClick = (e) => { if (mine) { box.current.focus(); act("click", where(e)); } };
  const onWheel = (e) => {
    if (!mine) return;
    e.preventDefault();
    wheel.current += e.deltaY;
    if (wheel.timer) return;
    const at = where(e);
    wheel.timer = setTimeout(() => { act("wheel", { ...at, dy: wheel.current }); wheel.current = 0; wheel.timer = null; }, 100);
  };
  const onKeyDown = (e) => {
    if (!mine || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) return;   // Ctrl+K stays the shell's
    if (e.key.length !== 1 && !NAMED.has(e.key)) return;
    e.preventDefault();
    act("key", { key: e.key === " " ? "Space" : e.key, shift: e.shiftKey, ctrl: e.ctrlKey, alt: e.altKey, meta: e.metaKey });
  };
  return html`<div class=${"screen" + (mine ? " mine" : "")} ref=${box} tabindex=${mine ? 0 : -1}
      onKeyDown=${onKeyDown} onWheel=${onWheel}>
    ${src ? html`<img src=${src} alt="The browser tab" draggable="false" onClick=${onClick} />` : html`<${Spinner} />`}
    ${mine ? html`<div class="hint">Yours: click the picture, then type. The agent waits until you give it back.</div>` : null}
  </div>`;
}

// An address to go to, and while the tab is yours, back and a line of text to type (a paste).
function Address({ onGo, onBack, onText }) {
  const [url, setUrl] = useState("");
  const [text, setText] = useState("");
  return html`<div>
    <form class="bar" onSubmit=${(e) => { e.preventDefault(); if (url.trim()) onGo(url.trim()); }}>
      ${onBack ? html`<${Button} variant="secondary" onClick=${onBack}>Back<//>` : null}
      <input aria-label="Address" placeholder="https://..." value=${url} onInput=${(e) => setUrl(e.target.value)} />
      <button class="sb-btn sb-primary" type="submit">Go</button>
    </form>
    ${onText ? html`<form class="bar" onSubmit=${(e) => { e.preventDefault(); if (text) { onText(text); setText(""); } }}>
      <input aria-label="Text to type" placeholder="Text to type into the page, where it has focus" value=${text}
        onInput=${(e) => setText(e.target.value)} />
      <button class="sb-btn sb-secondary" type="submit">Type</button>
    </form>` : null}
  </div>`;
}

// What happened in the tab, newest first: the agent's actions, what was sent, what was stopped.
function Story({ events }) {
  const rows = (events || []).slice().reverse();
  return html`<aside class="story">
    <h2>What happened</h2>
    ${rows.length ? html`<ol>${rows.map((e) => html`<li class=${e.text.startsWith("STOPPED") ? "stopped" : e.text.startsWith("The agent:") ? "agent" : ""}>
        <time>${e.at}</time>${e.text}</li>`)}</ol>` : html`<p class="none">Nothing yet.</p>`}
  </aside>`;
}

mount(App);
