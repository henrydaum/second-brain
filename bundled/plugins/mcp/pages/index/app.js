// The MCP page, at /mcp: the MCP servers whose tools the agent is offered, and the OAuth clients they sign in with.
//   /mcp            every server and its state (ready with its tools, needs you to sign in, down); below, apart,
//                   the sign-in clients (a provider's credentials file, for servers like Google's)
//   /mcp?s=<name>   one server: its tools, sign in or out, its secrets; edit or remove it
//   /mcp?find=<words>   servers to add: a search of the MCP registry (with none, Google's, which it lacks), or by
//                   hand; choosing one fills in the form. Every view but the list has "Go back".
//   /mcp?add=1, /mcp?edit=<name>   the form
// Opening the page reaches the servers on the web it has not tried yet; a program is started only when asked (Start),
// since starting one asks the person. Signing in opens the provider's page in Second Brain's own browser, shown in a
// popup (the browser page), from any device. It comes back to /mcp/signed-in in that browser, which finishes it and
// closes the tab. Or the person opens it in a tab of their own: on the computer Second Brain runs on it comes back the
// same way, and elsewhere the address it ended on is pasted here.

import { html, mount, useState, useEffect, useRef, Page, Section, List, Row, Pill, Callout, Empty, Spinner, Button,
  IconButton, Field, Select, Menu, Cluster, useCall, useAction, useAddress, useCrumbs } from "/kit/v1/ui.js";
import { mark, unfinished } from "./mark.js";

const STATES = { ready: "", sign_in: "caution", down: "bad", starting: "", unknown: "" };

function stateWord(s) {
  if (s.state === "ready") return `${s.tools.length} tool${s.tools.length === 1 ? "" : "s"}`;
  if (s.state === "sign_in") return "sign in";
  if (s.state === "down") return "down";
  if (s.state === "starting") return "starting";
  return s.address ? "connecting" : "not started";
}

function App() {
  const [params, go] = useAddress();
  const servers = useCall("servers");
  const chosen = params.get("s") || "", editing = params.get("edit") || "", adding = params.has("add");
  const finding = params.has("find");
  const [found, setFound] = useState(null);       // the entry chosen in Find, filling in the form
  useCrumbs(chosen ? [chosen] : editing ? [editing, "edit"] : adding || finding ? ["add a server"] : []);
  const [refresh, refreshing] = useAction("refresh");
  const tried = useRef(new Set());
  useEffect(() => {                               // reach the web servers not tried yet; a program waits for Start
    for (const s of servers.data || []) {
      if (s.state !== "unknown") tried.current.delete(s.name);   // so after a sign-in, it is reached again
      if (s.state !== "unknown" || !s.address || tried.current.has(s.name)) continue;
      tried.current.add(s.name);
      sb.call("connect", { name: s.name }).catch(() => {}).then(servers.reload);
    }
  }, [servers.data]);
  if (servers.error) return html`<${Page} title="MCP servers"><${Callout} tone="bad">${servers.error.message}<//><//>`;
  if (!servers.data) return html`<${Page} title="MCP servers"><${Spinner} /><//>`;
  const list = servers.data;
  if (finding) {
    return html`<${Find} query=${params.get("find") || ""} go=${go} choose=${(entry) => { setFound(entry); go("?add=1"); }} />`;
  }
  if (adding || editing) {
    return html`<${Form} server=${list.find((s) => s.name === editing)} found=${editing ? null : found}
      taken=${list.map((s) => s.name)} done=${(name) => { setFound(null); go(name ? `?s=${encodeURIComponent(name)}` : ""); }}
      back=${editing ? `?s=${encodeURIComponent(editing)}` : "?find="} go=${(to) => { setFound(null); go(to); }} />`;
  }
  if (chosen) {
    const s = list.find((x) => x.name === chosen);
    return s ? html`<${Server} s=${s} go=${go} reload=${servers.reload} />`
      : html`<${Page} title=${chosen}><${Callout} tone="caution">There is no server named ${chosen}.<//><//>`;
  }
  return html`<${Page} title="MCP servers" mark=${list.length ? mark : null}
      subtitle="Servers that give the agent more tools: on the web, or a program on this computer.">
    <${Section} title="Servers" actions=${list.length ? html`<div class="sb-actions"><${IconButton} icon="refresh" label="Reconnect them all"
        disabled=${refreshing.busy} onClick=${() => refresh().then(() => { tried.current.clear(); servers.reload(); })} />
        <${Button} size="sm" icon="plus" onClick=${() => go("?find=")}>Add a server<//></div>` : null}>
      ${!list.length ? html`<${Empty} mark=${unfinished} title="No servers yet"
          action=${html`<${Button} size="sm" onClick=${() => go("?find=")}>Find one to add<//>`}>Gmail, Drive, GitHub, Notion and many more.<//>`
        : html`<${List}>${list.map((s) => html`<${Row} key=${s.name}
            title=${html`${s.name}<${Pill} tone=${STATES[s.state]}>${stateWord(s)}<//>`} detail=${s.address || s.command}
            onClick=${() => go(`?s=${encodeURIComponent(s.name)}`)} />`)}<//>`}
    <//>
    <${Clients} />
  <//>`;
}

// Back to where the person came from, the same words on every view.
function Back({ to, go }) {
  return html`<${Button} variant="secondary" size="sm" icon="chevron-left" onClick=${() => go(to)}>Go back<//>`;
}

// One server: what to do about it first (sign in, try again, start), then its tools, how it signs in, and its secrets.
// Under its name, where it is in a few words; its whole address or command is in "How it is reached", at the end.
function Server({ s, go, reload }) {
  const [connect, connecting] = useAction("connect");
  const [signOut] = useAction("sign_out");
  const [remove] = useAction("remove_server");
  const [sure, setSure] = useState(false);
  const items = [{ label: "Edit", icon: "pencil", onClick: () => go(`?edit=${encodeURIComponent(s.name)}`) },
    { label: "Remove", icon: "trash", danger: true, onClick: () => setSure(true) }];
  return html`<${Page} title=${s.name} subtitle=${s.address ? `On the web: ${host(s.address)}` : "A program on this computer"}
      actions=${html`<${Cluster} gap="0.25rem"><${Back} to="" go=${go} /><${Menu} label="More" items=${items} /><//>`}>
    ${sure ? html`<${Callout} tone="caution" title=${`Remove ${s.name}?`}>
        <p>Its tools are no longer offered, and its token, environment and sign-in are forgotten.</p>
        <${Cluster}><${Button} variant="danger" size="sm" onClick=${() => remove({ name: s.name }).then(() => go(""))}>Remove<//>
          <${Button} variant="ghost" size="sm" onClick=${() => setSure(false)}>Keep it<//><//>
      <//>` : null}
    ${missing(s).length ? html`<${Callout} tone="caution" title="It needs more before it works">
        Set ${missing(s).map((w) => w.name || "its token").join(", ")} below.<//>` : null}
    ${s.state === "sign_in" ? html`<${SignIn} s=${s} />`
      : s.state === "down" ? html`<${Callout} tone="bad" title="It could not be reached">
          <p>${s.why}</p>
          <${Button} size="sm" busy=${connecting.busy} onClick=${() => connect({ name: s.name }).then(reload, () => {})}>Try again<//>
          ${connecting.error ? html`<p class="mcp-problem">${connecting.error.message}</p>` : null}
        <//>`
      : s.state === "ready" ? null
      : s.address ? html`<p><${Spinner} label="Connecting" /> Connecting...</p>`
      : html`<${Callout} title="Not started">
          <p>Starting it runs the program, which asks you first unless you always allowed it. The agent starts it too, the first time it looks for tools.</p>
          <${Button} size="sm" busy=${connecting.busy} onClick=${() => connect({ name: s.name }).then(reload, () => {})}>Start<//>
          ${connecting.error ? html`<p class="mcp-problem">${connecting.error.message}</p>` : null}
        <//>`}
    ${s.state === "ready" ? html`<${Section} title=${`Tools (${s.tools.length})`}>
        ${s.tools.length ? html`<${List}>${s.tools.map((t) => html`<${Row} key=${t.name} title=${t.name}
            detail=${t.description.split(/\r?\n/)[0]} />`)}<//>` : html`<p class="mcp-muted">It offers no tools.</p>`}
      <//>` : null}
    ${s.address && !s.token ? html`<${Section} title="Sign-in">
        ${s.state === "sign_in" ? null
          : s.signed_in ? html`<p>Signed in. <${Button} variant="ghost" size="sm" onClick=${() => signOut({ name: s.name })}>Sign out<//></p>`
          : html`<${SignIn} s=${s} quiet />`}
        <dl class="mcp-facts">
          <dt>With</dt><dd>${s.client ? `the client "${s.client}"` : "whatever the server offers"}</dd>
          ${s.scopes ? html`<dt>Asks for</dt><dd><code>${s.scopes}</code></dd>` : null}
        </dl>
      <//>` : null}
    <${Secrets} s=${s} />
    <${Section} title="How it is reached">
      <dl class="mcp-facts">
        ${s.address ? html`<dt>Address</dt><dd><code>${s.address}</code></dd>` : html`<dt>Runs</dt><dd><code>${s.command}</code></dd>`}
      </dl>
    <//>
  <//>`;
}

// A web address's host, or the address itself when it is not one.
function host(address) {
  try {
    return new URL(address).host || address;
  } catch {
    return address;
  }
}

// What a server needs and has not got: the required secrets its listing named (wants), unset.
function missing(s) {
  return s.wants.filter((w) => w.required && (w.name ? !s.env.includes(w.name) : !s.token));
}

// A server's secrets: a fixed token, or the environment its program reads, with the ones its listing says it
// wants. Their values are asked for in the shell's own question (set_secret) and never come to this page; only
// their names do.
function Secrets({ s }) {
  const [set, setting] = useAction("set_secret");
  const [remove] = useAction("remove_secret");
  const [variable, setVariable] = useState("");
  const ask = (v, want) => set({ name: s.name, variable: v, hidden: want ? want.secret : true }).catch(() => {});
  const row = (v, title, have, want) => html`<${Row} key=${v || "token"} title=${title}
      detail=${have ? "Set" : (want && want.description) || "Not set"}
      meta=${!have && want && want.required ? html`<${Pill} tone="caution">needed<//>` : null}
      actions=${have ? html`<${Cluster} gap="0.25rem">
          <${Button} variant="secondary" size="sm" onClick=${() => ask(v, want)}>Change<//>
          <${Button} variant="ghost" size="sm" onClick=${() => remove({ name: s.name, variable: v })}>Remove<//>
        <//>` : html`<${Button} variant="secondary" size="sm" busy=${setting.busy} onClick=${() => ask(v, want)}>Set<//>`} />`;
  const problem = setting.error ? html`<p class="mcp-problem">${setting.error.message}</p>` : null;
  if (s.address) {
    const want = s.wants.find((w) => !w.name);
    return html`<${Section} title="Token">
      ${s.token || want ? html`<${List}>${row("", "Token", s.token, want)}<//>`
        : html`<p class="mcp-muted">Only for a server that takes a fixed token instead of a sign-in.</p>
            <div class="mcp-upload-btn"><${Button} variant="secondary" size="sm" busy=${setting.busy} onClick=${() => ask("")}>Set a token<//></div>`}
      ${problem}
    <//>`;
  }
  const names = [...new Set([...s.wants.map((w) => w.name).filter(Boolean), ...s.env])];
  const add = () => set({ name: s.name, variable }).then((done) => done && setVariable(""), () => {});
  return html`<${Section} title="Environment">
    ${names.length ? html`<${List}>${names.map((v) => row(v, v, s.env.includes(v), s.wants.find((w) => w.name === v)))}<//>`
      : html`<p class="mcp-muted">An API key the program reads, like GITHUB_TOKEN.</p>`}
    <div class="mcp-add">
      <input value=${variable} placeholder="VARIABLE_NAME" aria-label="Variable name" onInput=${(e) => setVariable(e.currentTarget.value)}
        onKeyDown=${(e) => e.key === "Enter" && variable.trim() && add()} />
      <${Button} variant="secondary" size="sm" busy=${setting.busy} disabled=${!variable.trim()} onClick=${add}>Set another<//>
    </div>
    ${problem}
  <//>`;
}

// Signing in: the provider's page opens in a popup, in Second Brain's own browser; once it comes back, the plugin
// finishes it and closes the tab, and so the popup. Or in a tab of the person's own browser: on the computer Second Brain runs on it
// comes back the same way; anywhere else that page does not load, and its address is pasted here.
function SignIn({ s, quiet }) {
  const [here, starting] = useAction("sign_in_here");
  const [begin, beginning] = useAction("sign_in");
  const [finish, finishing] = useAction("signed_in");
  const [opened, setOpened] = useState(false);
  const [address, setAddress] = useState("");
  const [said, setSaid] = useState("");
  const start = () => here({ name: s.name }).then((tab) => sb.panel("/browser?tab=" + encodeURIComponent(tab)), () => {});
  const own = () => begin({ name: s.name }).then((link) => { setOpened(true); sb.open(link); }, () => {});
  const problem = starting.error || beginning.error;
  const body = html`
    <p>${quiet ? "Not signed in. Some servers list their tools to anyone, and ask for a sign-in only when one is used. " : ""}Sign in
      in Second Brain's browser, from this device: what you sign in to there stays out of the agent's other tabs.</p>
    <${Cluster}>
      <${Button} size="sm" busy=${starting.busy} onClick=${start}>Sign in<//>
      <${Button} variant="secondary" size="sm" busy=${beginning.busy} onClick=${own}>${opened ? "Open it again in my browser" : "Use my own browser"}<//>
    <//>
    ${problem ? html`<p class="mcp-problem">${problem.message}</p>` : null}
    ${opened ? html`<div class="mcp-paste">
        <${Field} label="Signed in on another device?" hint="Its last page did not load: copy that page's address, and paste it here.">
          <input value=${address} placeholder="http://localhost:8765/mcp/signed-in?code=..." onInput=${(e) => setAddress(e.currentTarget.value)} />
        <//>
        <${Button} variant="secondary" size="sm" busy=${finishing.busy} disabled=${!address.includes("code=") && !address.includes("error=")}
          onClick=${() => finish({ address }).then(setSaid, () => {})}>Finish<//>
        ${finishing.error ? html`<p class="mcp-problem">${finishing.error.message}</p>` : said ? html`<p>${said}</p>` : null}
      </div>` : null}`;
  return quiet ? html`<div>${body}</div>` : html`<${Callout} tone="caution" title=${`Sign in to ${s.name}`}>${body}<//>`;
}

// The OAuth clients: a provider's credentials file, uploaded once and named; a server names the one it signs in with.
function Clients() {
  const clients = useCall("clients");
  const [remove] = useAction("remove_client");
  const [upload, uploading] = useAction("upload_client");
  const [file, setFile] = useState(null);                  // {data, name}
  const [problem, setProblem] = useState("");
  const picker = useRef(null);
  const pick = async (event) => {
    const f = event.currentTarget.files[0];
    event.currentTarget.value = "";
    if (!f) return;
    setProblem("");
    try {
      const data = JSON.parse(await f.text());
      const inner = data.client_id ? data : Object.values(data)[0] || {};
      const host = String(inner.auth_uri || "").replace(/^https?:\/\//, "").split(/[/:]/)[0];
      setFile({ data, name: host.endsWith("google.com") ? "google" : host.split(".").slice(-2, -1)[0] || "client" });
    } catch {
      setProblem(`${f.name} is not a JSON file`);
    }
  };
  const list = clients.data || [];
  return html`<${Section} title="Sign-in clients" class="mcp-clients">
    <input type="file" accept=".json,application/json" hidden ref=${picker} onChange=${pick} />
    <p class="mcp-muted">Only for servers that sign in as an app of your own, like Google's. Download the app's OAuth
      client (a JSON file) from the provider's console, and upload it here; it is kept as a secret.</p>
    ${list.length ? html`<${List}>${list.map((c) => html`<${Row} key=${c.name} title=${c.name} detail=${c.provider}
        actions=${html`<${Menu} label="More" items=${[{ label: "Remove", icon: "trash", danger: true, onClick: () => remove({ name: c.name }) }]} />`} />`)}<//>`
      : null}
    ${file ? null : html`<div class="mcp-upload-btn"><${Button} variant="secondary" size="sm" icon="upload"
        onClick=${() => picker.current.click()}>Upload a credentials file<//></div>`}
    ${problem ? html`<p class="mcp-problem">${problem}</p>` : null}
    ${file ? html`<div class="mcp-upload">
        <${Field} label="Name it" hint="What a server's settings call it">
          <input value=${file.name} onInput=${(e) => setFile({ ...file, name: e.currentTarget.value })} />
        <//>
        <${Cluster}>
          <${Button} size="sm" busy=${uploading.busy} onClick=${() => upload({ name: file.name, data: file.data }).then(() => setFile(null), () => {})}>Upload<//>
          <${Button} variant="ghost" size="sm" onClick=${() => setFile(null)}>Cancel<//>
        <//>
        ${uploading.error ? html`<p class="mcp-problem">${uploading.error.message}</p>` : null}
      </div>` : null}
  <//>`;
}

// Finding a server to add: a search of the MCP registry, the publisher's own first; with nothing searched yet, the
// known servers the registry lacks (Google's) stand in for the results. Choosing one fills in the form, where it is
// checked and added; "Add it by hand" opens the form empty.
function Find({ query, go, choose }) {
  const [text, setText] = useState(query);
  const first = useCall("find", { query });
  const [extra, setExtra] = useState({ servers: [], cursor: null, busy: false, error: null });   // pages after the first
  useEffect(() => { setText(query); setExtra({ servers: [], cursor: null, busy: false, error: null }); }, [query]);
  const cursor = extra.cursor === null ? first.data && first.data.cursor : extra.cursor;
  const more = () => {
    setExtra((e) => ({ ...e, busy: true }));
    sb.call("find", { query, cursor }).then((d) => setExtra((e) => ({ servers: [...e.servers, ...d.servers], cursor: d.cursor, busy: false, error: null })),
      (error) => setExtra((e) => ({ ...e, busy: false, error })));
  };
  const search = () => go(`?find=${encodeURIComponent(text.trim())}`);
  const list = [...((first.data && first.data.servers) || []), ...extra.servers];
  return html`<${Page} title="Add a server" subtitle="Find it in the MCP registry, or add it by hand."
      actions=${html`<${Back} to="" go=${go} />`}>
    <${Section} title="Search the MCP registry">
      <p class="mcp-muted">The public list of MCP servers: thousands, and anyone may publish one. It checks who published
        a server, not what it does, so a service's own server is listed first.</p>
      <div class="mcp-add">
        <input type="search" value=${text} placeholder="gmail, github, notion..." aria-label="Search the MCP registry"
          onInput=${(e) => setText(e.currentTarget.value)} onKeyDown=${(e) => e.key === "Enter" && search()} />
        <${Button} size="sm" icon="search" onClick=${search}>Search<//>
      </div>
    <//>
    ${first.error ? html`<${Callout} tone="bad">${first.error.message}<//>` : null}
    <${Section} title=${query ? `Found for "${query}"` : "Google's servers"}>
      ${query ? null : html`<p class="mcp-muted">Google Workspace's own, which the registry lacks.</p>`}
      ${first.loading && !first.data ? html`<${Spinner} />`
        : !list.length ? html`<p class="mcp-muted">Nothing found. The registry matches part of a server's name: try one word.</p>`
        : html`<${List}>${list.map((e) => html`<${Row} key=${e.id} title=${e.title}
            detail=${[e.publisher, e.description].filter(Boolean).join(": ")}
            meta=${html`<${Pill} tone=${e.unsupported ? "bad" : ""}>${e.unsupported ? "can't add" : e.address ? "web" : "program"}<//>`}
            onClick=${e.unsupported ? undefined : () => choose(e)}
            actions=${e.site ? html`<${IconButton} icon="external" label="Its page" onClick=${(ev) => { ev.stopPropagation(); sb.open(e.site); }} />` : null}>
            ${e.unsupported ? html`<span class="mcp-why">Can't be added: ${e.unsupported}.</span>` : null}<//>`)}<//>`}
      ${extra.error ? html`<p class="mcp-problem">${extra.error.message}</p>` : null}
      ${cursor ? html`<${Button} variant="secondary" size="sm" busy=${extra.busy} onClick=${more}>More<//>` : null}
    <//>
    <${Section} title="By hand">
      <p class="mcp-muted">Know its address, or the program to run? <${Button} variant="secondary" size="sm"
        onClick=${() => choose(null)}>Add it by hand<//></p>
    <//>
  <//>`;
}

// Adding or changing a server. Its secrets (a token, the environment) are set on its own page, not here. back: where
// "Go back" leads (the search, or the server being changed).
function Form({ server, found, taken, done, back, go }) {
  const f = found || {};
  const unique = (n) => { let out = n, i = 2; while (n && taken.includes(out)) out = `${n}-${i++}`; return out; };
  const s = server || { name: unique(f.name || ""), address: f.address || "", command: f.command || "", client: f.client || "", scopes: f.scopes || "" };
  const clients = useCall("clients");
  const [save, saving] = useAction("save_server");
  const [name, setName] = useState(s.name || "");
  const editing = Boolean(server);
  const [kind, setKind] = useState(s.command ? "program" : "address");
  const [address, setAddress] = useState(s.address || "");
  const [command, setCommand] = useState(s.command || "");
  const [client, setClient] = useState(s.client || "");
  const [scopes, setScopes] = useState(s.scopes || "");
  const submit = () => save({ name, address: kind === "address" ? address : "", command: kind === "program" ? command : "",
    client, scopes, was: editing ? s.name : "", ...(found ? { headers: found.headers, wants: found.wants } : {}) })
    .then(() => done(name.trim()), () => {});
  const names = (clients.data || []).map((c) => ({ value: c.name, label: `${c.name} (${c.provider})` }));
  if (client && clients.data && !names.some((n) => n.value === client)) names.push({ value: client, label: `${client} (not uploaded yet)` });
  return html`<${Page} title=${editing ? `Edit ${s.name}` : found ? `Add ${f.title}` : "Add a server"}
      subtitle=${found ? [f.publisher, f.description].filter(Boolean).join(": ") : ""} actions=${html`<${Back} to=${back} go=${go} />`}>
    <div class="mcp-form">
      ${f.note ? html`<${Callout} tone="caution">${f.note}<//>` : null}
      ${found && f.wants.length ? html`<p class="mcp-muted">It reads ${f.wants.map((w) => w.name || "a token").join(", ")}: set
        ${f.wants.length === 1 ? "it" : "them"} on its page once it is added.</p>` : null}
      <${Field} label="Name" hint=${"Short: the agent calls its tools <name>/<tool>"}>
        <input value=${name} placeholder="gmail" onInput=${(e) => setName(e.currentTarget.value)} />
      <//>
      <${Field} label="Where it is">
        <${Select} value=${kind} onChange=${(e) => setKind(e.currentTarget.value)}
          options=${[{ value: "address", label: "On the web, at an address" }, { value: "program", label: "A program on this computer" }]} />
      <//>
      ${kind === "address" ? html`
        <${Field} label="Address"><input value=${address} placeholder="https://gmailmcp.googleapis.com/mcp/v1"
          onInput=${(e) => setAddress(e.currentTarget.value)} /><//>
        <${Field} label="Signs in with" hint="Most servers say how to sign in themselves. Google's need your own client: upload it under Sign-in clients on the MCP page.">
          <${Select} value=${client} onChange=${(e) => setClient(e.currentTarget.value)}
            options=${[{ value: "", label: "Whatever the server offers" }, ...names]} />
        <//>
        <${Field} label="Asks for (scopes)" hint="Space between them; empty for what the server says. Google's servers list theirs in their docs.">
          <input value=${scopes} placeholder="https://www.googleapis.com/auth/gmail.readonly" onInput=${(e) => setScopes(e.currentTarget.value)} />
        <//>`
      : html`
        <${Field} label="Program" hint='Its words as you would type them; "quoted words" may hold spaces.'>
          <input value=${command} placeholder="npx -y @modelcontextprotocol/server-filesystem ~/notes" onInput=${(e) => setCommand(e.currentTarget.value)} />
        <//>`}
      ${saving.error ? html`<p class="mcp-problem">${saving.error.message}</p>` : null}
      <div>
        <${Button} busy=${saving.busy} disabled=${!name.trim() || !(kind === "address" ? address.trim() : command.trim())} onClick=${submit}>
          ${editing ? "Save" : "Add"}<//>
      </div>
    </div>
  <//>`;
}

mount(App);
