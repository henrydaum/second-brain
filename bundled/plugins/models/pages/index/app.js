// The Models page, at /models: every kind of model (language models, decision models...), and at ?kind=<kind> one
// kind's profiles (one is the default) and the keys that reach its providers. Adding or editing a profile opens a
// form in place: the provider (its key, when it takes one and has none: a custom server's is optional), the model
// (from the provider's list, or typed), a name, and the kind's parameters, as its meta lists them. A key is sent
// once and never shown again; the page only learns whether one is stored. A provider signed in to instead (signs_in:
// a ChatGPT plan) has a Sign in button where its key would be: its backend asks what it needs, in a dialog. "Try it"
// sends a profile one small request as you: the first time, reaching its server asks you here, and "Always allow"
// lets callers that may not ask you (an approval mode) reach it too.

import {
  html, mount, useState, useEffect, Page, Section, List, Row, Button, Field, Select, Menu, Pill, Callout, Empty, Spinner, Card,
  Switch, useCall, useAddress, useCrumbs,
} from "/kit/v1/ui.js";
import { mark, unfinished } from "./mark.js";

const where = (p) => `${p.backend}:${p.provider}`;

function App() {
  const [address, go] = useAddress();
  const kind = address.get("kind") || "";
  return kind ? html`<${Kind} key=${kind} kind=${kind} back=${() => go("")} />` : html`<${Kinds} go=${go} />`;
}

// Every kind of model, with how many profiles each has.
function Kinds({ go }) {
  const got = useCall("overview");
  useCrumbs([]);
  const kinds = got.data ? got.data.kinds : [];
  return html`<${Page} title="Models" subtitle="Every kind of model Second Brain uses. Each has its own profiles and keys." mark=${got.data ? mark : null}>
    ${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>` : null}
    ${!got.data ? (got.error ? null : html`<${Spinner} />`)
      : kinds.length ? html`<${List}>${kinds.map((k) => html`<${Row} key=${k.kind} title=${k.title} detail=${k.about}
          meta=${k.profiles ? `${k.profiles} ${k.profiles === 1 ? "profile" : "profiles"}, default ${k.default}` : "none set up"}
          onClick=${() => go(`?kind=${encodeURIComponent(k.kind)}`)} />`)}<//>`
      : html`<${Empty} title="No kinds of model">No running plugin offers one.<//>`}
  <//>`;
}

// One kind's profiles and keys.
function Kind({ kind, back }) {
  const got = useCall("overview", { kind });
  const [form, setForm] = useState(null);                  // null, or the profile being edited ({} to add one)
  const [problem, setProblem] = useState(null);
  const [tried, setTried] = useState(null);                // {name, text, tone}: what the last "Try it" came to
  const title = got.data ? got.data.kind.title : "";
  useCrumbs(title ? [title] : []);
  const act = async (name, args) => {
    setProblem(null);
    try { await sb.call(name, { kind, ...args }); got.reload(); return true; } catch (error) { setProblem(error); return false; }
  };
  const tryIt = async (name) => {
    setTried({ name, text: "Asking...", tone: "notice" });
    try {
      const r = await sb.call("try_it", { kind, name });
      setTried({ name, tone: "good", text: `${r.model} answered in ${r.ms} ms: ${r.said}` });
    } catch (error) {
      setTried({ name, tone: "bad", text: error.message });
    }
  };
  if (!got.data) {
    const all = html`<${Button} variant="secondary" size="sm" onClick=${back}>All models<//>`;
    return html`<${Page} title="Models" actions=${all}>${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>` : html`<${Spinner} />`}<//>`;
  }
  const { profiles, providers } = got.data;
  const about = got.data.kind;
  return html`<${Page} title=${about.title} subtitle=${about.about} mark=${profiles.length ? mark : null}>
    ${problem ? html`<${Callout} tone="bad">${problem.message}<//>` : null}
    ${tried ? html`<${Callout} tone=${tried.tone}>${tried.name}: ${tried.text}<//>` : null}
    ${form ? html`<${ProfileForm} key=${form.name || "new"} kind=${kind} fields=${about.params} profile=${form}
        providers=${providers} first=${!profiles.length} done=${() => { setForm(null); got.reload(); }} signedIn=${got.reload} />` : null}
    <${Section} title="Profiles" actions=${form ? null : html`<${Button} size="sm" icon="plus" onClick=${() => setForm({})}>Add a model<//>`}>
      ${profiles.length ? html`<${List}>${profiles.map((p) => html`<${Row} key=${p.name}
          title=${html`${p.name}${p.default ? html`<${Pill} tone="notice">default<//>` : null}`}
          detail=${[p.label, p.model, p.base_url, summary(about.params, p.params)].filter(Boolean).join(" · ")}
          actions=${html`<${Button} variant="secondary" size="sm" onClick=${() => tryIt(p.name)}>Try it<//>
            <${Menu} label=${`Actions for ${p.name}`} items=${[
              ...(p.default ? [] : [{ label: "Make it the default", icon: "check", onClick: () => act("choose", { name: p.name }) }]),
              { label: "Edit", icon: "pencil", onClick: () => setForm(p) },
              ...(p.default && profiles.length > 1 ? [] : [{ label: "Remove", icon: "trash", danger: true, onClick: () => act("drop", { name: p.name }) }]),
            ]} />`} />`)}<//>`
        : html`<${Empty} mark=${unfinished} title="Nothing set up yet">${about.empty}<//>`}
    <//>
    ${providers.some((p) => p.takes_key || p.signs_in) ? html`<${Section} title=${providers.some((p) => p.signs_in) ? "Keys and sign-ins" : "Keys"}>
      <${List}>${providers.filter((p) => p.takes_key || p.signs_in).map((p) => p.signs_in
        ? html`<${SignInRow} key=${where(p)} kind=${kind} provider=${p} saved=${got.reload} />`
        : html`<${KeyRow} key=${where(p)} kind=${kind} provider=${p} saved=${got.reload} />`)}<//>
    <//>` : null}
  <//>`;
}

// What a profile's parameters come to, in a few words: the ones the kind's fields name.
function summary(fields, params) {
  return fields.filter((f) => params[f.name] !== undefined && params[f.name] !== "")
    .map((f) => `${f.label.toLowerCase()} ${f.type === "choice" ? (f.options.find((o) => o.value === params[f.name]) || { label: params[f.name] }).label.toLowerCase() : params[f.name]}`)
    .join(", ");
}

// One provider's key: set or not, and a field to set or replace it.
function KeyRow({ kind, provider, saved }) {
  const [open, setOpen] = useState(false);
  return html`<${Row} title=${provider.label} meta=${provider.key ? "set" : provider.needs_key ? "not set" : "not set (optional)"}
      actions=${open ? null : html`<${Button} variant="secondary" size="sm" onClick=${() => setOpen(true)}>${provider.key ? "Replace" : "Set"}<//>`}>
    ${open ? html`<${KeyForm} kind=${kind} provider=${provider} done=${() => { setOpen(false); saved(); }} />` : null}
  <//>`;
}

// One provider signed in to instead of keyed: signed in or not, a button that signs in (the backend's dialog asks
// the rest), and under it, once it has, who is signed in or what went wrong.
function SignInRow({ kind, provider, saved }) {
  const signing = useSignIn(kind, provider, saved);
  return html`<${Row} title=${provider.label} meta=${provider.key ? "signed in" : "not signed in"}
      actions=${html`<${SignInButton} provider=${provider} signing=${signing} />`}>
    ${signing.said ? html`<p class="sb-hint signed" role="status">${signing.said}</p>` : null}
  <//>`;
}

// Signing in: waits for the person to finish in the dialog; said is the backend's words after (who is signed in), or
// what went wrong.
function useSignIn(kind, provider, done) {
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState("");
  const go = async () => {
    setBusy(true);
    setSaid("");
    try { const out = await sb.call("sign_in", { kind, backend: provider.backend, provider: provider.provider }); setSaid(out.said || ""); done(); }
    catch (error) { setSaid(error.message); }
    finally { setBusy(false); }
  };
  return { busy, said, go };
}

function SignInButton({ provider, signing }) {
  return html`<${Button} variant="secondary" size="sm" busy=${signing.busy} onClick=${signing.go}>
    ${provider.key ? "Sign in again" : "Sign in"}<//>`;
}

function KeyForm({ kind, provider, done }) {
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const store = async () => {
    setBusy(true);
    setProblem("");
    try { await sb.call("key", { kind, backend: provider.backend, provider: provider.provider, key }); done(); }
    catch (error) { setProblem(error.message); }
    finally { setBusy(false); }
  };
  return html`<div class="key-form">
    <input type="password" autocomplete="off" placeholder=${`${provider.label} API key`} aria-label=${`${provider.label} API key`}
      value=${key} onInput=${(e) => setKey(e.currentTarget.value)} onKeyDown=${(e) => e.key === "Enter" && key.trim() && store()} />
    <${Button} size="sm" busy=${busy} disabled=${!key.trim()} onClick=${store}>Save<//>
    <${Button} variant="ghost" size="sm" onClick=${done}>Cancel<//>
    ${problem ? html`<span class="sb-problem" role="alert">${problem}</span>` : null}
  </div>`;
}

// One parameter's field, as the kind's meta describes it: a number, a whole number, a choice, or text.
function Param({ field, value, set }) {
  const input = field.type === "choice"
    ? html`<${Select} value=${value} onChange=${(e) => set(e.currentTarget.value)}
        options=${[{ value: "", label: "The model's own" }, ...field.options]} />`
    : field.type === "text"
      ? html`<input value=${value} onInput=${(e) => set(e.currentTarget.value)} />`
      : html`<input type="number" min=${field.min} max=${field.max} step=${field.step ?? (field.type === "integer" ? 1 : "any")}
          value=${value} onInput=${(e) => set(e.currentTarget.value)} />`;
  return html`<${Field} label=${field.label} hint=${field.hint}>${input}<//>`;
}

// Ollama drops the start of a prompt that is too long (the instructions and the tools) and says nothing.
const OLLAMA = ". Set the context length in Ollama to at least 64000, or it may forget its instructions and tools";

// Add a profile ({}), or edit one. first: it is the first, so it becomes the default.
function ProfileForm({ kind, fields, profile, providers: offered, first, done, signedIn }) {
  const editing = Boolean(profile.name);
  const mine = editing && offered.find((p) => p.backend === profile.backend
    && (p.provider === profile.provider || (!profile.provider && p.provider === p.backend)));
  // A profile whose backend lists no providers keeps its own, as the first choice.
  const providers = editing && !mine ? [{ backend: profile.backend, provider: profile.provider || profile.backend,
    label: profile.label, base_url: profile.base_url, needs_key: false, key: true }, ...offered] : offered;
  const start = editing ? mine || providers[0] : providers.find((p) => p.key) || providers[0];
  const [at, setAt] = useState(start ? where(start) : "");
  const chosen = providers.find((p) => where(p) === at) || null;
  const [model, setModel] = useState(profile.model || "");
  const [name, setName] = useState(profile.name || "");
  const [named, setNamed] = useState(editing);             // the person typed a name: the model no longer names it
  const [base, setBase] = useState(profile.base_url || "");
  const params = profile.params || {};
  const [values, setValues] = useState(() => Object.fromEntries(fields.map((f) => [f.name, params[f.name] ?? ""])));
  const [makeDefault, setMakeDefault] = useState(first);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [models, setModels] = useState([]);

  useEffect(() => {                            // the provider's models, for the model field's suggestions
    if (!chosen || ((chosen.needs_key || chosen.signs_in) && !chosen.key)) { setModels([]); return undefined; }
    let live = true;
    sb.call("catalog", { kind, backend: chosen.backend, provider: chosen.provider }).then((m) => live && setModels(m), () => live && setModels([]));
    return () => { live = false; };
  }, [at, chosen && chosen.key]);

  const needsKey = chosen && chosen.needs_key && !chosen.key;
  const asksKey = chosen && chosen.takes_key && !chosen.key;     // needed, or optional (a custom server's)
  const save = async () => {
    setBusy(true);
    setProblem("");
    try {
      if (asksKey && key.trim()) await sb.call("key", { kind, backend: chosen.backend, provider: chosen.provider, key });
      const out = { ...params };                          // what the form does not show is kept as it was
      for (const f of fields) {
        delete out[f.name];
        const v = values[f.name];
        if (v === "" || v === undefined) continue;
        out[f.name] = f.type === "number" ? Number(v) : f.type === "integer" ? Number.parseInt(v, 10) : v;
      }
      await sb.call("save", { kind, name: name.trim(), backend: chosen.backend, provider: chosen.provider === chosen.backend ? "" : chosen.provider,
        model: model.trim(), base_url: base.trim(), params: out, was: profile.name || "", default: makeDefault });
      done();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };
  const local = chosen && !chosen.signs_in && (!chosen.needs_key || chosen.provider === "custom");
  const signsIn = chosen && chosen.signs_in && !chosen.key;      // signed in to, and nobody is yet
  const signing = useSignIn(kind, chosen || {}, signedIn);
  const noServer = chosen && chosen.provider === "custom" && !chosen.base_url && !base.trim();
  return html`<${Card} title=${editing ? `Edit ${profile.name}` : "Add a model"} class="model-form">
    <${Field} label="Provider">
      <${Select} value=${at} onChange=${(e) => setAt(e.currentTarget.value)}
        options=${providers.map((p) => ({ value: where(p), label: p.needs_key && !p.key ? `${p.label} (no key yet)`
          : p.signs_in && !p.key ? `${p.label} (not signed in)` : p.label }))} />
    <//>
    ${asksKey ? html`<${Field} label=${`${chosen.label} API key${needsKey ? "" : " (optional)"}`}
        hint=${needsKey ? "Stored as a secret: it is never shown again." : "Only if the server asks for one. Stored as a secret: it is never shown again."}>
        <input type="password" autocomplete="off" value=${key} onInput=${(e) => setKey(e.currentTarget.value)} />
      <//>` : null}
    ${signsIn ? html`<${Field} label=${`${chosen.label} account`} hint="Sign in to list its models. A profile can be added before, and works once you have.">
        <div><${SignInButton} provider=${chosen} signing=${signing} /></div>
        ${signing.said ? html`<p class="sb-hint signed" role="status">${signing.said}</p>` : null}
      <//>` : null}
    <div class="two">
      <${Field} label="Model" hint=${models.length ? `${models.length} on offer; pick one or type its id` : "Its id, as the provider names it"}>
        <input list="models" value=${model} onInput=${(e) => { setModel(e.currentTarget.value); if (!named) setName(e.currentTarget.value); }} />
        <datalist id="models">${models.map((m) => html`<option value=${m.id}>${m.label && m.label !== m.id ? m.label : ""}</option>`)}</datalist>
      <//>
      <${Field} label="Name" hint="How pickers and settings name it">
        <input value=${name} onInput=${(e) => { setName(e.currentTarget.value); setNamed(true); }} />
      <//>
    </div>
    ${local ? html`<${Field} label="Server address" hint=${chosen.base_url ? `Leave it empty for ${chosen.base_url}${chosen.provider === "ollama" ? OLLAMA : ""}` : "Where the server's API is, e.g. http://my-server:8000/v1"}>
        <input value=${base} placeholder=${chosen.base_url} onInput=${(e) => setBase(e.currentTarget.value)} />
      <//>` : null}
    ${fields.length ? html`<div class="two">${fields.map((f) => html`<${Param} key=${f.name} field=${f} value=${values[f.name]}
        set=${(v) => setValues((now) => ({ ...now, [f.name]: v }))} />`)}</div>` : null}
    ${profile.default ? null : html`<${Switch} checked=${makeDefault} onChange=${setMakeDefault} label="Make it the default" />`}
    ${problem ? html`<p class="sb-problem" role="alert">${problem}</p>` : null}
    <div class="buttons">
      <${Button} variant="ghost" onClick=${done}>Cancel<//>
      <${Button} busy=${busy} disabled=${!chosen || !model.trim() || !name.trim() || (needsKey && !key.trim()) || noServer} onClick=${save}>
        ${editing ? "Save" : "Add"}<//>
    </div>
  <//>`;
}

mount(App);
