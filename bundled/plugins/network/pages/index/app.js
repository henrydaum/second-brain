// The Network page, at /network: the person's computers that run Second Brain.
//   /network            which are connected, drawn (map.js) and in a list, with what one uses from another
//   /network?c=<name>   one computer: its approval mode and power, its plugins (turned on or off there, or used here),
//                       and removing it
//   /network?add=1      connecting another one. One of the two makes an invitation and the other takes it, and this view
//                       has both halves, so it is the same one on either computer.
// It is read again whenever the plugin says something changed (watch).

import { html, mount, useState, useEffect, useRef, Page, Section, List, Row, Pill, Callout, Empty, Spinner, Button,
  Field, Menu, Select, Switch, Cluster, useCall, useAction, useAddress, useCrumbs, useFollow } from "/kit/v1/ui.js";
import { network } from "./map.js";
import { mark, unfinished } from "./mark.js";

const SYSTEMS = { win32: "Windows", darwin: "macOS", linux: "Linux" };
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const to = (name) => `?c=${encodeURIComponent(name)}`;

function App() {
  const [params, go] = useAddress();
  const net = useCall("overview");
  useFollow("watch", {}, net.reload);
  const [joined, setJoined] = useState("");        // the computer connected a moment ago: the drawing lets it grow in
  const [tested, testing] = useTest();
  const chosen = params.get("c") || "", adding = params.has("add");
  useCrumbs(chosen ? [chosen] : adding ? ["connect a computer"] : []);
  const d = net.data;
  if (!d) return html`<${Page} title="Network">${net.error ? html`<${Callout} tone="bad">${net.error.message}<//>` : html`<${Spinner} />`}<//>`;
  if (adding) {
    return html`<${Connect} d=${d} reload=${net.reload} go=${go} done=${(name) => { setJoined(name); net.reload(); go(""); }} />`;
  }
  if (chosen) {
    const n = d.nodes.find((x) => x.name === chosen && x.known);
    return n ? html`<${Computer} key=${n.name} n=${n} uses=${d.uses.filter((u) => u.by === d.name && u.node === n.name)} go=${go} />`
      : html`<${Page} title=${chosen} actions=${html`<${Back} go=${go} />`}><${Callout} tone="caution">No computer named ${chosen} is on the network here.<//><//>`;
  }
  const mine = d.nodes.filter((n) => n.known), others = d.nodes.filter((n) => !n.known);
  return html`<${Page} title="Network" mark=${mine.length ? mark : null}
      subtitle=${mine.length ? null : "Several computers, each with Second Brain, that can use each other's plugins, files and agents."}>
    ${d.deaf ? html`<${Callout} tone="caution" title="Your other computers can't reach this one">${d.deaf}<//>` : null}
    ${!mine.length ? html`<${Empty} mark=${unfinished} title=${`Only ${d.name} so far`}
        action=${html`<${Button} size="sm" onClick=${() => go("?add=1")}>Connect a computer<//>`}>Install Second Brain on another computer, then connect the two.<//>`
      : html`<${Drawing} d=${d} joined=${joined} seen=${() => setJoined("")} choose=${(name) => go(to(name))} />
      <${Section} title="Computers" actions=${html`<${Button} size="sm" icon="plus" onClick=${() => go("?add=1")}>Connect a computer<//>`}>
        ${tested}
        <${List}>
          <${Row} title=${html`${d.name}<${Pill}>this one<//>`} detail=${`${SYSTEMS[d.platform] || d.platform}, ${count(d.plugins, "plugin")} running`} />
          ${mine.map((n) => html`<${Row} key=${n.name} onClick=${() => go(to(n.name))}
            title=${html`${n.name}<${Pill} tone=${n.connected ? "" : "caution"}>${n.connected ? "connected" : "away"}<//>`}
            detail=${n.connected ? `${SYSTEMS[n.platform] || n.platform}, ${count(n.plugins, "plugin")} running` : sentence(n.why)} actions=${testing(n.name)} />`)}
          ${others.map((n) => html`<${Row} key=${n.name} title=${n.name} detail=${`Connected to ${beside(d, n.name)}, not to this computer`} />`)}
        <//>
      <//>
      ${d.uses.length ? html`<${Section} title="Used from another computer">
        <${List}>${d.uses.map((u) => html`<${Row} key=${`${u.plugin} ${u.by}`} onClick=${u.by === d.name ? () => go(to(u.node)) : null}
          title=${u.plugin} detail=${`Runs on ${u.node}, used by ${u.by}`} meta=${u.runs ? null : "not running"} />`)}<//>
      <//>` : null}`}
  <//>`;
}

// Testing a connection: [what the last test came to, the button that runs one].
function useTest() {
  const [tested, setTested] = useState(null);        // {name, text, tone}, with no text while it runs
  const test = async (name) => {
    setTested({ name });
    try {
      setTested({ name, tone: "good", text: `${name} answered in ${await sb.call("ping", { node: name })} ms.` });
    } catch (error) {
      setTested({ name, tone: "bad", text: sentence(error.message) });
    }
  };
  const busy = tested && !tested.text;
  return [tested && tested.text ? html`<${Callout} tone=${tested.tone}>${tested.text}<//>` : null,
    (name) => html`<${Button} variant="secondary" size="sm" busy=${busy && tested.name === name} disabled=${busy} onClick=${() => test(name)}>Test<//>`];
}

const beside = (d, name) => d.links.filter((l) => l.includes(name)).map(([a, b]) => (a === name ? b : a)).join(" and ");

function Back({ go }) {
  return html`<${Button} variant="secondary" size="sm" icon="chevron-left" onClick=${() => go("")}>Go back<//>`;
}

// The drawing. joined: a computer it first shows the network without, so that it is seen to come.
function Drawing({ d, joined, seen, choose }) {
  const box = useRef(null), map = useRef(null), latest = useRef(null);
  latest.current = choose;
  useEffect(() => {
    try {
      map.current = network(box.current, (name) => latest.current(name));
    } catch (error) {
      console.error("the drawing:", error);          // the list below says the same
    }
    return () => map.current?.end();
  }, []);
  useEffect(() => {
    if (!joined) { map.current?.show(d); return undefined; }
    map.current?.show({ ...d, nodes: d.nodes.filter((n) => n.name !== joined), links: d.links.filter((l) => !l.includes(joined)),
      uses: d.uses.filter((u) => u.by !== joined && u.node !== joined) });
    const wait = setTimeout(seen, 500);
    return () => clearTimeout(wait);
  }, [d, joined]);
  const n = d.nodes.length, tall = n < 3 ? 15 : n < 6 ? 20 : 26;
  return html`<div ref=${box} class="net-map" style=${`--tall: ${tall}rem`} role="img" aria-label=${says(d)}></div>`;
}

function says(d) {
  const away = d.nodes.filter((n) => !n.connected).map((n) => n.name);
  return `${d.links.map(([a, b]) => `${a} and ${b} are connected.`).join(" ")}${away.length ? ` Away: ${away.join(", ")}.` : ""}`;
}

// One computer: whether it is there, its controls, what this one uses from it, and its plugins.
function Computer({ n, uses, go }) {
  const [use, using] = useAction("change");
  const [remove, removing] = useAction("change");
  const [sure, setSure] = useState(false);
  const [instead, setInstead] = useState("");       // a plugin of this computer's own that the other's would take the place of
  const [busy, setBusy] = useState("");
  const more = useCall("their_plugins", { node: n.name });
  const [tested, testing] = useTest();
  const [leaving, setLeaving] = useLeaving(n.connected);
  const [flip, flipping] = useAction("call");
  const [flipped, setFlipped] = useState("");       // the plugin last turned on or off there
  useEffect(() => { if (n.connected) more.reload(); }, [n]);       // the overview was read again: something changed
  const turn = (p) => {
    setFlipped(p.name);
    flip({ node: n.name, method: p.on ? "plugins.disable" : "plugins.enable", args: [p.name] })
      .catch(() => {}).then(() => more.reload());
  };
  const change = (plugin, node) => {
    setBusy(plugin);
    use({ what: "use", args: { plugin, node } }).then(() => { setInstead(""); more.reload(); }, () => {}).then(() => setBusy(""));
  };
  const row = (p) => {
    const failed = flipped === p.name && problem(flipping.error), waits = p.on && !p.running;
    return html`<${Row} key=${p.name} title=${html`${p.name}${waits ? html`<${Pill} tone="caution">not running<//>` : null}`}
      detail=${failed ? html`<span class="net-problem">${failed}</span>` : waits && p.error ? sentence(p.error) : p.description.split(/\r?\n/)[0]}
      actions=${html`${p.usable ? html`<${Button} variant=${p.here ? "ghost" : "secondary"} size="sm" busy=${busy === p.name} disabled=${Boolean(busy)}
          onClick=${() => (p.here ? setInstead(p.name) : change(p.name, n.name))}>Use here<//>` : null}
        <${Switch} checked=${p.on} disabled=${flipping.busy} title=${p.on ? "Turn it off there" : "Turn it on there"}
          aria-label=${`${p.name} on ${n.name}`} onChange=${() => turn(p)} />`} />`;
  };
  const items = [...(n.web ? [{ label: "Open its pages", icon: "external", onClick: () => sb.open(n.web) }] : []),
    { label: "Remove", icon: "trash", danger: true, onClick: () => setSure(true) }];
  return html`<${Page} title=${n.name} subtitle=${n.connected ? `${SYSTEMS[n.platform] || n.platform}, ${count(n.plugins, "plugin")} running` : null}
      actions=${html`<${Cluster} gap="0.25rem"><${Back} go=${go} />${testing(n.name)}<${Menu} label="More" items=${items} /><//>`}>
    ${sure ? html`<${Callout} tone="caution" title=${`Remove ${n.name}?`}>
        <p>The two can no longer reach each other${uses.length ? `, and ${uses.map((u) => u.plugin).join(", ")} ${uses.length === 1 ? "is" : "are"} no longer used from it` : ""}. Connecting them again takes a new invitation.</p>
        <${Cluster}><${Button} variant="danger" size="sm" busy=${removing.busy} onClick=${() => remove({ what: "remove", args: { node: n.name } }).then(() => go(""), () => {})}>Remove<//>
          <${Button} variant="ghost" size="sm" onClick=${() => setSure(false)}>Keep it<//><//>
        ${removing.error ? html`<p class="net-problem">${removing.error.message}</p>` : null}
      <//>` : null}
    ${tested}
    ${n.connected ? null : leaving === "app.shutdown" ? html`<${Callout} title="It was shut down">Start Second Brain on ${n.name} itself, and it is connected again.<//>`
      : leaving ? html`<${Callout} title="It is restarting">It is connected again in a moment.<//>`
      : html`<${Callout} tone="caution" title="It is away">${sentence(n.why)} It is connected again as soon as it can be reached.<//>`}
    ${using.error ? html`<${Callout} tone="bad">${using.error.message}<//>` : null}
    ${instead ? html`<${Callout} tone="caution" title=${`Use ${n.name}'s ${instead}?`}>
        <p>It takes the place of this computer's own ${instead}, whose settings and data stay as they are.</p>
        <${Cluster}><${Button} size="sm" busy=${using.busy} onClick=${() => change(instead, n.name)}>Use it<//>
          <${Button} variant="ghost" size="sm" onClick=${() => setInstead("")}>Keep this one's<//><//>
      <//>` : null}
    ${n.connected ? html`<${Section} title="Controls"><${List} class="net-controls">
      <${ApprovalMode} n=${n} /><${Power} n=${n} leaving=${leaving} leave=${setLeaving} /><//><//>` : null}
    <${Section} title="Used on this computer">
      ${uses.length ? html`<${List}>${uses.map((u) => html`<${Row} key=${u.plugin} title=${u.plugin} meta=${u.runs ? null : "not running"}
          actions=${html`<${Button} variant="ghost" size="sm" busy=${busy === u.plugin} onClick=${() => change(u.plugin, "here")}>Stop using it<//>`} />`)}<//>`
        : html`<p class="net-muted">Nothing yet. A plugin you use from ${n.name} works here like any other, and runs there.</p>`}
    <//>
    ${n.connected ? html`<${Section} title=${`Plugins on ${n.name}`}>
      ${more.error ? html`<p class="net-problem">${more.error.message}</p>`
        : !more.data ? html`<${Spinner} />`
        : html`<${List} class="net-plugins">${more.data.map(row)}<//>`}
    <//>` : null}
  <//>`;
}

// The controls are plain calls of that computer's SDK ("call" is what sdk.node(...) uses): it judges them, and what has
// to be asked is asked here. Home has the same two for this computer.
function ApprovalMode({ n }) {
  const modes = useCall("call", { node: n.name, method: "approvals.modes" });
  const [set, setting] = useAction("call");
  useEffect(() => { modes.reload(); }, [n]);
  const now = (modes.data || []).find((m) => m.current) || (modes.data || [])[0];
  const choose = (name) => set({ node: n.name, method: "approvals.set_mode", args: [name] })
    .catch(() => {}).then(() => modes.reload());
  const failed = problem(setting.error || modes.error);
  return html`<${Row} title="Approval mode"
    detail=${failed ? html`<span class="net-problem">${failed}</span>` : now ? now.description.trim().split(/\r?\n/)[0] : "Reading the modes"}
    actions=${now ? html`<${Select} options=${modes.data.map((m) => ({ value: m.name, label: modeLabel(m) }))} value=${now.name}
      disabled=${setting.busy} aria-label=${`Approval mode on ${n.name}`} onChange=${(e) => choose(e.currentTarget.value)} />` : null} />`;
}

const modeLabel = (m) => {
  const name = m.name === "yolo" ? "YOLO" : m.name[0].toUpperCase() + m.name.slice(1);
  return m.provider === "kernel" || m.provider === m.name ? name : `${name} (${m.provider})`;
};

// Updating, restarting and quitting Second Brain there. The question comes here, and says what an update brings.
function Power({ n, leaving, leave }) {
  const [run, running] = useAction("call");
  const [said, setSaid] = useState("");
  const act = (method) => {
    setSaid("");
    run({ node: n.name, method }).then((out) => {
      if (method === "app.update" && !out.restarting) setSaid(`${n.name} is up to date.`);
      else leave(method);
    }, () => {});
  };
  const items = [
    { label: "Update and restart", icon: "download", onClick: () => act("app.update") },
    { label: "Restart", icon: "refresh", onClick: () => act("app.restart") },
    { label: "Quit", icon: "power", danger: true, onClick: () => act("app.shutdown") },
  ];
  const failed = problem(running.error);
  return html`<${Row} title="Power"
    detail=${failed ? html`<span class="net-problem">${failed}</span>` : leaving ? (leaving === "app.shutdown" ? "Shutting down." : "Restarting.")
      : said || "Update Second Brain there, restart it, or quit. Once it has quit, it can only be started on that computer."}
    actions=${running.busy || leaving ? html`<${Spinner} label="Working" />` : html`<${Menu} label="Power" icon="power" items=${items} />`} />`;
}

// What was done to it, "app.restart" say, from its yes until it is connected again. A restart that takes longer than
// two minutes is no longer called one: then the page says why it is away.
function useLeaving(connected) {
  const [leaving, set] = useState("");
  const was = useRef(connected);
  useEffect(() => {
    if (connected && !was.current) set("");
    was.current = connected;
  }, [connected]);
  useEffect(() => {
    if (!leaving || leaving === "app.shutdown" && !connected) return undefined;
    const wait = setTimeout(() => set(""), 120000);
    return () => clearTimeout(wait);
  }, [leaving, connected]);
  return [leaving, set];
}

const problem = (error) => (error && error.code !== "refused" ? sentence(error.message) : "");       // refused: the person said no

const sentence = (words) => (words ? `${words[0].toUpperCase()}${words.slice(1).replace(/\.$/, "")}.` : "");

// Connecting another computer. The invitation is made on one and taken on the other, whichever is easier.
function Connect({ d, reload, go, done }) {
  const [invite, inviting] = useAction("change");
  const [tailscale, asking] = useAction("change");
  const [join, joining] = useAction("change");
  const [made, setMade] = useState("");              // the invitation
  const had = useRef([]);                            // who was connected when it was made, or one was taken here
  const [address, setAddress] = useState(d.address);
  const [other, setOther] = useState(false);         // the person types this computer's address
  const [taken, setTaken] = useState("");
  const [said, setSaid] = useState("");
  const [copied, setCopied] = useState(false);
  const link = useRef(null);
  const before = () => { had.current = d.nodes.filter((n) => n.connected).map((n) => n.name); };
  const ask = (address) => {
    before();
    return invite({ what: "invite", args: { address } }).then((link) => { setCopied(false); setMade(link); reload(); }, () => {});
  };
  useEffect(() => {                                  // the other computer took ours, or we took its: it is here now
    const came = (said || made && !d.invited) && d.nodes.find((n) => n.connected && n.known && !had.current.includes(n.name));
    if (came) done(came.name);
  }, [d, made, said]);
  const until = useRef(0);
  if (d.invited) until.current = d.invited * 1000;
  const over = until.current && Date.now() > until.current;
  const copy = () => {
    link.current.select();
    setCopied(document.execCommand("copy"));
  };
  const take = () => { before(); return join({ what: "join", args: { invitation: taken } }).then((words) => { setSaid(words); reload(); }, () => {}); };
  return html`<${Page} title="Connect a computer" subtitle="One computer makes an invitation, and the other one takes it. Afterwards each can do on the other what your own agent can."
      actions=${html`<${Back} go=${go} />`}>
    <${Section} title=${`Invite it to ${d.name}`}><div class="net-half">
      ${made ? html`
          <p>On the other computer, open Network, choose Connect a computer, and paste this under "I have an invitation".</p>
          <div class="net-link"><input ref=${link} readonly value=${made} aria-label="The invitation" onFocus=${(e) => e.target.select()} />
            <${Button} icon=${copied ? "check" : "copy"} onClick=${copy}>${copied ? "Copied" : "Copy"}<//></div>
          ${over ? html`<p class="net-problem">It is too old now. <${Button} variant="ghost" size="sm" onClick=${() => ask("")}>Make a new one<//></p>`
            : html`<p class="net-muted"><${Spinner} label="Waiting" /> Waiting for it. The invitation works once${until.current ? `, until ${new Date(until.current).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : ""}.</p>`}`
        : d.address && !other ? html`
          <p>It will reach this computer at <strong>${d.address}</strong>. <${Button} variant="ghost" size="sm" onClick=${() => setOther(true)}>Change<//></p>
          <${Button} busy=${inviting.busy} onClick=${() => ask("")}>Make an invitation<//>`
        : html`
          <p>First, this computer needs an address the other one can reach. Tailscale gives it one that only your own devices reach. It is free, and has to be installed and signed in on both.</p>
          <${Button} variant=${other ? "secondary" : "primary"} busy=${asking.busy || (inviting.busy && !other)} onClick=${() => tailscale({ what: "tailscale" }).then((at) => { setAddress(at); setOther(false); return ask(at); }, () => {})}>Use Tailscale<//>
          ${asking.error ? html`<p class="net-problem">${asking.error.message}</p>` : null}
          ${other ? html`
            <${Field} label="Its address" hint=${`An https:// address that leads to port ${d.port} on this computer.`}>
              <input value=${address} placeholder="https://" spellcheck="false" autocapitalize="off" onInput=${(e) => setAddress(e.target.value)}
                onKeyDown=${(e) => e.key === "Enter" && address.trim() && ask(address)} /><//>
            <${Cluster}><${Button} busy=${inviting.busy} disabled=${!address.trim()} onClick=${() => ask(address)}>Make an invitation<//>
              <${Button} variant="ghost" onClick=${() => { setAddress(d.address); setOther(false); }}>Cancel<//><//>`
            : html`<${Button} variant="ghost" size="sm" onClick=${() => setOther(true)}>It has another address<//>`}`}
      ${inviting.error ? html`<p class="net-problem">${inviting.error.message}</p>` : null}
    </div><//>
    <${Section} class="net-or" title="I have an invitation"><div class="net-half">
      <p>From the other computer. ${d.name} connects to it now, and again whenever the connection is lost.</p>
      <${Field} label="The invitation" error=${joining.error ? joining.error.message : null}>
        <input value=${taken} spellcheck="false" autocapitalize="off" placeholder="https://...#..." onInput=${(e) => { setTaken(e.target.value); setSaid(""); }}
          onKeyDown=${(e) => e.key === "Enter" && taken.trim() && take()} /><//>
      <${Button} busy=${joining.busy} disabled=${!taken.trim()} onClick=${take}>Connect<//>
      ${said ? html`<${Callout}>${said}<//>` : null}
    </div><//>
  <//>`;
}

mount(App);
