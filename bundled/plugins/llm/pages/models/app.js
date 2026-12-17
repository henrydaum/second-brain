// The Models page, at /llm/models: the model profiles the agent's chats choose from (one is the default), and the
// API keys that reach the providers. Adding or editing a profile opens a form in place: the provider (its key, when
// it takes one and has none: a custom server's is optional), the model (from the provider's list, or typed), a name, and a few parameters.
// A key is sent once and never shown again; the page only learns whether one is stored. A provider signed in to instead
// (signs_in: a ChatGPT plan) has a Sign in button where its key would be: its backend asks what it needs, in a dialog.

import {
  html, mount, useState, useEffect, Page, Section, List, Row, Button, Field, Select, Menu, Pill, Callout, Empty, Spinner, Card,
  Switch, useCall,
} from "/kit/v1/ui.js";

const EFFORTS = [{ value: "", label: "The model's own" }, { value: "low", label: "Low" }, { value: "medium", label: "Medium" },
  { value: "high", label: "High" }];
const where = (p) => `${p.backend}:${p.provider}`;

function App() {
  const got = useCall("overview");
  const [form, setForm] = useState(null);                  // null, or the profile being edited ({} to add one)
  const [problem, setProblem] = useState(null);
  const act = async (name, args) => {
    setProblem(null);
    try { await sb.call(name, args); got.reload(); return true; } catch (error) { setProblem(error); return false; }
  };
  if (!got.data) {
    return html`<${Page} title="Models">${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>` : html`<${Spinner} />`}<//>`;
  }
  const { profiles, providers } = got.data;
  return html`<${Page} title="Models" subtitle="The models the agent can use, and the keys that reach them. Each chat picks one; new chats start on the default."
      actions=${form ? null : html`<${Button} icon="plus" onClick=${() => setForm({})}>Add a model<//>`}>
    ${problem ? html`<${Callout} tone="bad">${problem.message}<//>` : null}
    ${form ? html`<${ProfileForm} key=${form.name || "new"} profile=${form} providers=${providers} first=${!profiles.length}
        done=${() => { setForm(null); got.reload(); }} signedIn=${got.reload} />` : null}
    <${Section} title="Profiles">
      ${profiles.length ? html`<${List}>${profiles.map((p) => html`<${Row} key=${p.name}
          title=${html`${p.name}${p.default ? html`<${Pill} tone="notice">default<//>` : null}`}
          detail=${[p.label, p.model, summary(p.params)].filter(Boolean).join(" · ")}
          actions=${html`<${Menu} label=${`Actions for ${p.name}`} items=${[
            ...(p.default ? [] : [{ label: "Make it the default", icon: "check", onClick: () => act("choose", { name: p.name }) }]),
            { label: "Edit", icon: "pencil", onClick: () => setForm(p) },
            ...(p.default ? [] : [{ label: "Remove", icon: "trash", danger: true, onClick: () => act("drop", { name: p.name }) }]),
          ]} />`} />`)}<//>`
        : html`<${Empty} title="No models yet">Add one to start chatting.<//>`}
    <//>
    <${Section} title=${providers.some((p) => p.signs_in) ? "Keys and sign-ins" : "Keys"}>
      <${List}>${providers.filter((p) => p.takes_key || p.signs_in).map((p) => p.signs_in
        ? html`<${SignInRow} key=${where(p)} provider=${p} saved=${got.reload} />`
        : html`<${KeyRow} key=${where(p)} provider=${p} saved=${got.reload} />`)}<//>
    <//>
  <//>`;
}

// What a profile's parameters come to, in a few words.
function summary(params) {
  const out = [];
  if (params.temperature !== undefined) out.push(`temperature ${params.temperature}`);
  if (params.max_output_tokens) out.push(`${params.max_output_tokens} tokens out`);
  if (params.reasoning_effort) out.push(`${params.reasoning_effort} effort`);
  if (params.context) out.push(`${params.context} tokens of context`);
  return out.join(", ");
}

// One provider's key: set or not, and a field to set or replace it.
function KeyRow({ provider, saved }) {
  const [open, setOpen] = useState(false);
  return html`<${Row} title=${provider.label} meta=${provider.key ? "set" : provider.needs_key ? "not set" : "not set (optional)"}
      actions=${open ? null : html`<${Button} variant="secondary" size="sm" onClick=${() => setOpen(true)}>${provider.key ? "Replace" : "Set"}<//>`}>
    ${open ? html`<${KeyForm} provider=${provider} done=${() => { setOpen(false); saved(); }} />` : null}
  <//>`;
}

// One provider signed in to instead of keyed: signed in or not, a button that signs in (the backend's dialog asks
// the rest), and under it, once it has, who is signed in or what went wrong.
function SignInRow({ provider, saved }) {
  const signing = useSignIn(provider, saved);
  return html`<${Row} title=${provider.label} meta=${provider.key ? "signed in" : "not signed in"}
      actions=${html`<${SignInButton} provider=${provider} signing=${signing} />`}>
    ${signing.said ? html`<p class="sb-hint signed" role="status">${signing.said}</p>` : null}
  <//>`;
}

// Signing in: waits for the person to finish in the dialog; said is the backend's words after (who is signed in), or
// what went wrong.
function useSignIn(provider, done) {
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState("");
  const go = async () => {
    setBusy(true);
    setSaid("");
    try { const out = await sb.call("sign_in", { backend: provider.backend, provider: provider.provider }); setSaid(out.said || ""); done(); }
    catch (error) { setSaid(error.message); }
    finally { setBusy(false); }
  };
  return { busy, said, go };
}

function SignInButton({ provider, signing }) {
  return html`<${Button} variant="secondary" size="sm" busy=${signing.busy} onClick=${signing.go}>
    ${provider.key ? "Sign in again" : "Sign in"}<//>`;
}

function KeyForm({ provider, done }) {
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const store = async () => {
    setBusy(true);
    setProblem("");
    try { await sb.call("key", { backend: provider.backend, provider: provider.provider, key }); done(); }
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

// Add a profile ({}), or edit one. first: it is the first, so it becomes the default.
function ProfileForm({ profile, providers: offered, first, done, signedIn }) {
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
  const [temperature, setTemperature] = useState(params.temperature ?? "");
  const [effort, setEffort] = useState(params.reasoning_effort || "");
  const [context, setContext] = useState(params.context ?? "");
  const [makeDefault, setMakeDefault] = useState(first);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [models, setModels] = useState([]);

  useEffect(() => {                            // the provider's models, for the model field's suggestions
    if (!chosen || ((chosen.needs_key || chosen.signs_in) && !chosen.key)) { setModels([]); return undefined; }
    let live = true;
    sb.call("catalog", { backend: chosen.backend, provider: chosen.provider }).then((m) => live && setModels(m), () => live && setModels([]));
    return () => { live = false; };
  }, [at, chosen && chosen.key]);

  const needsKey = chosen && chosen.needs_key && !chosen.key;
  const asksKey = chosen && chosen.takes_key && !chosen.key;     // needed, or optional (a custom server's)
  const save = async () => {
    setBusy(true);
    setProblem("");
    try {
      if (asksKey && key.trim()) await sb.call("key", { backend: chosen.backend, provider: chosen.provider, key });
      const out = { ...params };                          // what the form does not show is kept as it was
      for (const k of ["temperature", "reasoning_effort", "context"]) delete out[k];
      if (temperature !== "") out.temperature = Number(temperature);
      if (effort) out.reasoning_effort = effort;
      if (context !== "") out.context = Number.parseInt(context, 10);
      await sb.call("save", { name: name.trim(), backend: chosen.backend, provider: chosen.provider === chosen.backend ? "" : chosen.provider,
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
  const signing = useSignIn(chosen || {}, signedIn);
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
      <${Field} label="Name" hint="How the chats' model picker shows it">
        <input value=${name} onInput=${(e) => { setName(e.currentTarget.value); setNamed(true); }} />
      <//>
    </div>
    ${local ? html`<${Field} label="Server address" hint=${chosen.base_url ? `Leave it empty for ${chosen.base_url}` : "Where the server's API is, e.g. http://my-server:8000/v1"}>
        <input value=${base} placeholder=${chosen.base_url} onInput=${(e) => setBase(e.currentTarget.value)} />
      <//>` : null}
    <div class="two">
      <${Field} label="Temperature" hint="0 to 2; empty for the model's own">
        <input type="number" min="0" max="2" step="0.1" value=${temperature} onInput=${(e) => setTemperature(e.currentTarget.value)} />
      <//>
      <${Field} label="Reasoning effort">
        <${Select} value=${effort} onChange=${(e) => setEffort(e.currentTarget.value)} options=${EFFORTS} />
      <//>
    </div>
    <${Field} label="Maximum context size" hint="In tokens. Empty: the model's own, up to 200,000. Chats are summarized as they near it, so less costs less.">
      <input type="number" min="1000" step="1000" value=${context} onInput=${(e) => setContext(e.currentTarget.value)} />
    <//>
    ${profile.default ? null : html`<${Switch} checked=${makeDefault} onChange=${setMakeDefault} label="Make it the default" />`}
    ${problem ? html`<p class="sb-problem" role="alert">${problem}</p>` : null}
    <div class="buttons">
      <${Button} variant="ghost" onClick=${done}>Cancel<//>
      <${Button} busy=${busy} disabled=${!chosen || !model.trim() || !name.trim() || (needsKey && !key.trim())} onClick=${save}>
        ${editing ? "Save" : "Add"}<//>
    </div>
  <//>`;
}

mount(App);
