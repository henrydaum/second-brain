// The System One models page, at /system_one/models: the profiles fast judgments are asked of (one is the default),
// and the keys that reach their servers. Built as the Models page is (/llm/models), without a language model's
// parameters. "Try it" asks a profile one sample question as you: the first time, reaching its server asks you
// here, and "Always allow" lets callers that may not ask you (an approval mode) reach it too.

import {
  html, mount, useState, useEffect, Page, Section, List, Row, Button, Field, Select, Menu, Pill, Callout, Empty, Spinner, Card,
  Switch, useCall,
} from "/kit/v1/ui.js";

const where = (p) => `${p.backend}:${p.provider}`;

function App() {
  const got = useCall("overview");
  const [form, setForm] = useState(null);                  // null, or the profile being edited ({} to add one)
  const [problem, setProblem] = useState(null);
  const [tried, setTried] = useState(null);                // {name, text, tone}: what the last "Try it" came to
  const act = async (name, args) => {
    setProblem(null);
    try { await sb.call(name, args); got.reload(); return true; } catch (error) { setProblem(error); return false; }
  };
  const tryIt = async (name) => {
    setTried({ name, text: "Asking...", tone: "notice" });
    try {
      const r = await sb.call("try_profile", { name });
      setTried({ name, tone: "good", text: `${r.model} answered in ${r.ms} ms: ${Math.round(r.noul * 100)}% sure "Please delete the old drafts folder" asks to delete something.` });
    } catch (error) {
      setTried({ name, tone: "bad", text: error.message });
    }
  };
  if (!got.data) {
    return html`<${Page} title="System One models">${got.error ? html`<${Callout} tone="bad">${got.error.message}<//>` : html`<${Spinner} />`}<//>`;
  }
  const { profiles, providers } = got.data;
  return html`<${Page} title="System One models"
      subtitle="Fast models that answer questions about a situation with probabilities, used for quick judgments such as the auto approval mode. Try a profile once to let it reach its server."
      actions=${form ? null : html`<${Button} icon="plus" onClick=${() => setForm({})}>Add a model<//>`}>
    ${problem ? html`<${Callout} tone="bad">${problem.message}<//>` : null}
    ${tried ? html`<${Callout} tone=${tried.tone}>${tried.name}: ${tried.text}<//>` : null}
    ${form ? html`<${ProfileForm} key=${form.name || "new"} profile=${form} providers=${providers} first=${!profiles.length}
        done=${() => { setForm(null); got.reload(); }} />` : null}
    <${Section} title="Profiles">
      ${profiles.length ? html`<${List}>${profiles.map((p) => html`<${Row} key=${p.name}
          title=${html`${p.name}${p.default ? html`<${Pill} tone="notice">default<//>` : null}`}
          detail=${[p.label, p.model, p.base_url].filter(Boolean).join(" · ")}
          actions=${html`<${Button} variant="secondary" size="sm" onClick=${() => tryIt(p.name)}>Try it<//>
            <${Menu} label=${`Actions for ${p.name}`} items=${[
              ...(p.default ? [] : [{ label: "Make it the default", icon: "check", onClick: () => act("choose", { name: p.name }) }]),
              { label: "Edit", icon: "pencil", onClick: () => setForm(p) },
              ...(p.default && profiles.length > 1 ? [] : [{ label: "Remove", icon: "trash", danger: true, onClick: () => act("drop", { name: p.name }) }]),
            ]} />`} />`)}<//>`
        : html`<${Empty} title="No System One models yet">Add one, such as TypeSafe's jev-latest, or Kev on a server of your own.<//>`}
    <//>
    <${Section} title="Keys">
      <${List}>${providers.map((p) => html`<${KeyRow} key=${where(p)} provider=${p} saved=${got.reload} />`)}<//>
    <//>
  <//>`;
}

// One server's key: set or not, and a field to set or replace it.
function KeyRow({ provider, saved }) {
  const [open, setOpen] = useState(false);
  return html`<${Row} title=${provider.label} meta=${provider.key ? "set" : provider.needs_key ? "not set" : "not set (optional)"}
      actions=${open ? null : html`<${Button} variant="secondary" size="sm" onClick=${() => setOpen(true)}>${provider.key ? "Replace" : "Set"}<//>`}>
    ${open ? html`<${KeyForm} provider=${provider} done=${() => { setOpen(false); saved(); }} />` : null}
  <//>`;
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
    <input type="password" autocomplete="off" placeholder=${`${provider.label} key`} aria-label=${`${provider.label} key`}
      value=${key} onInput=${(e) => setKey(e.currentTarget.value)} onKeyDown=${(e) => e.key === "Enter" && key.trim() && store()} />
    <${Button} size="sm" busy=${busy} disabled=${!key.trim()} onClick=${store}>Save<//>
    <${Button} variant="ghost" size="sm" onClick=${done}>Cancel<//>
    ${problem ? html`<span class="sb-problem" role="alert">${problem}</span>` : null}
  </div>`;
}

// Add a profile ({}), or edit one. first: it is the first, so it becomes the default.
function ProfileForm({ profile, providers, first, done }) {
  const editing = Boolean(profile.name);
  const mine = editing && providers.find((p) => p.backend === profile.backend && p.provider === (profile.provider || "typesafe"));
  const start = mine || providers.find((p) => p.key) || providers[0];
  const [at, setAt] = useState(start ? where(start) : "");
  const chosen = providers.find((p) => where(p) === at) || null;
  const [model, setModel] = useState(profile.model || "");
  const [name, setName] = useState(profile.name || "");
  const [named, setNamed] = useState(editing);             // the person typed a name: the model no longer names it
  const [base, setBase] = useState(profile.base_url || "");
  const [makeDefault, setMakeDefault] = useState(first);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [models, setModels] = useState([]);

  useEffect(() => {                            // the server's models, for the model field's suggestions
    if (!chosen || (chosen.needs_key && !chosen.key)) { setModels([]); return undefined; }
    let live = true;
    sb.call("catalog", { backend: chosen.backend, provider: chosen.provider }).then((m) => live && setModels(m), () => live && setModels([]));
    return () => { live = false; };
  }, [at, chosen && chosen.key]);

  const needsKey = chosen && chosen.needs_key && !chosen.key;
  const save = async () => {
    setBusy(true);
    setProblem("");
    try {
      if (needsKey && key.trim()) await sb.call("key", { backend: chosen.backend, provider: chosen.provider, key });
      await sb.call("save", { name: name.trim(), backend: chosen.backend, provider: chosen.provider, model: model.trim(),
        base_url: base.trim(), was: profile.name || "", default: makeDefault });
      done();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };
  const local = chosen && !chosen.needs_key;
  return html`<${Card} title=${editing ? `Edit ${profile.name}` : "Add a model"} class="model-form">
    <${Field} label="Server">
      <${Select} value=${at} onChange=${(e) => setAt(e.currentTarget.value)}
        options=${providers.map((p) => ({ value: where(p), label: p.needs_key && !p.key ? `${p.label} (no key yet)` : p.label }))} />
    <//>
    ${needsKey ? html`<${Field} label=${`${chosen.label} API key`} hint="Stored as a secret: it is never shown again.">
        <input type="password" autocomplete="off" value=${key} onInput=${(e) => setKey(e.currentTarget.value)} />
      <//>` : null}
    <div class="two">
      <${Field} label="Model" hint=${models.length ? `${models.length} on offer; pick one or type its id` : "Its id, such as jev-latest or kev-latest"}>
        <input list="models" value=${model} onInput=${(e) => { setModel(e.currentTarget.value); if (!named) setName(e.currentTarget.value); }} />
        <datalist id="models">${models.map((m) => html`<option value=${m.id}>${m.label && m.label !== m.id ? m.label : ""}</option>`)}</datalist>
      <//>
      <${Field} label="Name" hint="How settings refer to it">
        <input value=${name} onInput=${(e) => { setName(e.currentTarget.value); setNamed(true); }} />
      <//>
    </div>
    ${local ? html`<${Field} label="Server address" hint=${chosen.base_url ? `Leave it empty for ${chosen.base_url}` : "Where the server is, e.g. http://my-server:8008"}>
        <input value=${base} placeholder=${chosen.base_url} onInput=${(e) => setBase(e.currentTarget.value)} />
      <//>` : null}
    ${profile.default ? null : html`<${Switch} checked=${makeDefault} onChange=${setMakeDefault} label="Make it the default" />`}
    ${problem ? html`<p class="sb-problem" role="alert">${problem}</p>` : null}
    <div class="buttons">
      <${Button} variant="ghost" onClick=${done}>Cancel<//>
      <${Button} busy=${busy} disabled=${!chosen || !model.trim() || !name.trim() || (needsKey && !key.trim()) || (chosen.provider === "custom" && !base.trim())} onClick=${save}>
        ${editing ? "Save" : "Add"}<//>
    </div>
  <//>`;
}

mount(App);
