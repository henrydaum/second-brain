"""The /model command: which model answers, and the profiles and API keys behind it.

Small subcommands, each one step and safe to run again:

    /model                         the default profile, and the subcommands
    /model list                    the profiles (numbered, * the default) and which providers have a key
    /model <n|name>                make that profile the default
    /model add                     a new profile, asked step by step in dialogs
    /model key <provider>          store a provider's API key (asked in a dialog, never typed as an argument)
    /model effort <low|medium|high|off>    the default profile's reasoning effort
    /model set <param> <value>     another parameter of the default profile ("none" removes it)
    /model remove <n|name>         delete a profile

The console stores nothing here: the profiles are the llm plugin's settings (llm.add_profile,
llm.use, llm.set_param...), the keys each backend's own secret settings (set_key). A key only ever
travels from the dialog's answer to set_key; no text this module returns or writes contains it.
"""

import json

HELP = [
    ("/model list", "the profiles, and which providers have a key"),
    ("/model <n|name>", "switch to another profile"),
    ("/model add", "set up a new profile, step by step"),
    ("/model key <provider>", "store a provider's API key"),
    ("/model effort <low|medium|high|off>", "how hard the default profile's model thinks"),
    ("/model set <param> <value>", "another parameter of the default profile (none removes it)"),
    ("/model remove <n|name>", "delete a profile"),
]
EFFORTS = ("low", "medium", "high", "off")
MOST_SHOWN = 49                                # models offered in one list; the rest are typed
TYPE_IT = "type it myself"
KEY_WARNING = "The key will show on screen as you type; nothing else stores or prints it. An empty line leaves it as it is."


def model(console, sdk, conversation, args):
    """/model and its subcommands; the text to show."""
    word, _, rest = args.partition(" ")
    steps = {"": show, "list": list_, "use": use, "add": add, "key": key, "effort": effort, "set": set_,
             "remove": remove}
    if word.lower() not in steps:                  # /model <n|name>: switch to that profile
        return use(console, sdk, args.strip())
    return steps[word.lower()](console, sdk, rest.strip())


# --- reading ----------------------------------------------------------------------------------------

def _backends(sdk):
    """{backend capability: display name} for the running llm backends."""
    out = {}
    for m in sdk.kinds.list("llm_backend"):
        if m["method"] == "chat":
            out[m["capability"]] = (m.get("meta") or {}).get("display_name") or m["capability"]
    return out


def _presets(sdk):
    """openai_compat's providers, [] when it is not running."""
    try:
        return sdk.openai_compat.providers()
    except sdk.Failed:
        return []


def _where(sdk, p, presets=None):
    """Where a profile's model lives, in words: the provider's label, else the backend's name."""
    if p.get("backend") == "openai_compat":
        label = {r["provider"]: r["label"] for r in (presets if presets is not None else _presets(sdk))}
        name = p.get("provider") or "openai"
        where = label.get(name, name)
        return f"{where} at {p['base_url']}" if p.get("base_url") else where
    return _backends(sdk).get(p.get("backend"), p.get("backend") or "?")


def _effort(p):
    return (p.get("params") or {}).get("reasoning_effort") or "off"


def _profiles(sdk):
    profiles = sdk.llm.profiles()
    return list(profiles.items())


def _pick(sdk, rows, arg, what="profile"):
    """The name a /model argument means: a number from /model list, or a name (any case)."""
    names = [name for name, _ in rows]
    if not arg:
        raise sdk.Failed(f"say which {what}: a number or a name from /model list", "invalid_argument")
    if arg.isdigit():
        if not 1 <= int(arg) <= len(names):
            raise sdk.Failed(f"there is no {what} {arg}; /model list numbers them 1 to {len(names)}", "not_found")
        return names[int(arg) - 1]
    if arg in names:
        return arg
    same = [n for n in names if n.lower() == arg.lower()]
    if len(same) == 1:
        return same[0]
    raise sdk.Failed(f"no {what} is called {arg!r}; /model list shows them", "not_found")


def show(console, sdk, args):
    rows = _profiles(sdk)
    current = [(n, p) for n, p in rows if p.get("default")]
    if current:
        name, p = current[0]
        lines = [f"model profile: {name}",
                 f"  backend {p['backend']}, provider {_where(sdk, p)}, model {p['model']}, effort {_effort(p)}"]
    else:
        lines = ["no default model profile; /model add sets one up"]
    width = max(len(c) for c, _ in HELP)
    lines += [f"{c.ljust(width)}  {d}" for c, d in HELP]
    return "\n".join(lines)


def _key_rows(sdk):
    """[(provider, label, backend, has key)] for every provider that takes a key."""
    out = []
    for r in _presets(sdk):
        if r["provider"] != "custom" and r["needs_key"]:
            out.append((r["provider"], r["label"], "openai_compat", r["key"]))
    try:
        out.append(("anthropic", "Anthropic", "anthropic", bool(sdk.anthropic.keys().get("anthropic"))))
    except sdk.Failed:
        pass
    for r in _presets(sdk):
        if r["provider"] == "custom":
            out.append(("custom", "Custom server", "openai_compat", r["key"]))
    return out


def list_(console, sdk, args):
    if args:
        raise sdk.Failed("/model list takes nothing after it", "invalid_argument")
    rows, presets = _profiles(sdk), _presets(sdk)
    lines = ["profiles (* is the default):"]
    width = max([len(n) for n, _ in rows] + [4])
    for i, (name, p) in enumerate(rows, 1):
        effort = _effort(p)
        lines.append(f"{'*' if p.get('default') else ' '} {i}. {name.ljust(width)}  {_where(sdk, p, presets)}, "
                     f"{p['model']}" + (f", effort {effort}" if effort != "off" else ""))
    keys = _key_rows(sdk)
    if keys:
        lines.append("API keys (/model key <provider> sets one):")
        named = [(f"{label} ({provider}{', optional' if provider == 'custom' else ''})", has)
                 for provider, label, _, has in keys]
        label_width = max(len(text) for text, _ in named)
        for text, has in named:
            lines.append(f"  {text.ljust(label_width)}  {'yes' if has else 'no'}")
    return "\n".join(lines)


# --- changing ---------------------------------------------------------------------------------------

def use(console, sdk, args):
    name = _pick(sdk, _profiles(sdk), args)
    p = sdk.llm.use(name)[name]
    return f"now using {name}: {_where(sdk, p)}, model {p['model']}"


def remove(console, sdk, args):
    name = _pick(sdk, _profiles(sdk), args)
    sdk.llm.remove_profile(name)
    return f"removed the profile {name}"


def effort(console, sdk, args):
    if args.lower() not in EFFORTS:
        raise sdk.Failed("say how hard it thinks: /model effort low, medium, high or off", "invalid_argument")
    value = None if args.lower() == "off" else args.lower()
    p = sdk.llm.set_param("", "reasoning_effort", value)
    return f"effort for {_default_name(sdk)}: {_effort(p)}"


def set_(console, sdk, args):
    param, _, text = args.partition(" ")
    text = text.strip()
    if not param or not text:
        raise sdk.Failed("say the parameter and its value: /model set temperature 0.7 (none removes it)",
                         "invalid_argument")
    if text.lower() == "none":
        value = None
    else:
        try:
            value = json.loads(text)                       # numbers, true/false, ["lists"], "quoted text"
        except ValueError:
            value = text
    sdk.llm.set_param("", param, value)
    name = _default_name(sdk)
    return f"{name}: {param} removed" if value is None else f"{name}: {param} = {json.dumps(value)}"


def _default_name(sdk):
    return next((n for n, p in _profiles(sdk) if p.get("default")), "the default profile")


# --- keys ---------------------------------------------------------------------------------------------

def key(console, sdk, args):
    rows = _key_rows(sdk)
    if not rows:
        raise sdk.Failed("no running backend takes an API key", "unavailable")
    if not args:
        args = sdk.dialog.ask("Which provider's API key?", schema=_choice(
            [{"answer": p, "label": f"{label} ({'set' if has else 'not set'})"} for p, label, _, has in rows]))
        if args is None:
            return "no key changed"
    found = [r for r in rows if args.lower() in (r[0], r[1].lower())]
    if not found:
        raise sdk.Failed(f"no provider {args!r} takes a key; these do: {', '.join(r[0] for r in rows)}",
                         "invalid_argument")
    provider, label, backend, _ = found[0]
    if not _ask_key(sdk, provider, label, backend):
        return f"the key for {label} is unchanged"
    return f"the key for {label} is stored"


def _ask_key(sdk, provider, label, backend):
    """Ask for a key in a dialog and store it; False when the person left it. The key goes
    straight from the answer to set_key and is never shown, returned or logged."""
    answer = sdk.dialog.ask(f"API key for {label}", KEY_WARNING, schema={"type": "string", "writeOnly": True})
    if answer is None or not str(answer).strip():
        return False
    if backend == "anthropic":
        sdk.anthropic.set_key("anthropic", answer)
    else:
        sdk.openai_compat.set_key(provider, answer)
    return True


# --- adding -------------------------------------------------------------------------------------------

def add(console, sdk, args):
    if args:
        raise sdk.Failed("/model add takes nothing after it; it asks its questions one at a time", "invalid_argument")
    backends, presets = _backends(sdk), _presets(sdk)
    options = []
    if "openai_compat" in backends:
        for r in presets:
            if r["provider"] != "custom":
                note = "" if not r["needs_key"] else " - key stored" if r["key"] else " - needs a key"
                options.append({"answer": f"openai_compat/{r['provider']}", "label": r["label"] + note})
    for b, label in backends.items():
        if b != "openai_compat":
            options.append({"answer": f"{b}/", "label": label})
    if "openai_compat" in backends:
        options.append({"answer": "custom", "label": "a custom URL (a server that speaks OpenAI's format)"})
    if not options:
        raise sdk.Failed("no language-model backend is running; /plugins says why", "unavailable")
    choice = sdk.dialog.ask("Which provider?", schema=_choice(options))
    if choice is None:
        return "nothing added"
    base_url = ""
    if choice == "custom":
        backend, provider, label = "openai_compat", "custom", "the custom server"
        base_url = sdk.dialog.ask("The server's address", "Its OpenAI-compatible base URL, "
                                                          "for example http://my-server:8000/v1")
        if base_url is None or not base_url.strip():
            return "nothing added"
        base_url = base_url.strip()
        if not base_url.startswith(("http://", "https://")):
            raise sdk.Failed("the address must start with http:// or https://; nothing added", "invalid_argument")
        custom = next((r for r in presets if r["provider"] == "custom"), {})
        if not custom.get("key") and sdk.dialog.ask("Does the server need an API key?", schema={"type": "boolean"}):
            if not _ask_key(sdk, "custom", "the custom server", "openai_compat"):
                return "no key given, so nothing was added"
    else:
        backend, _, provider = choice.partition("/")
        row = next((r for r in presets if r["provider"] == provider), None) if backend == "openai_compat" else None
        label = row["label"] if row else backends.get(backend, backend)
        if backend == "anthropic" and not _has_anthropic_key(sdk):
            row = {"needs_key": True, "key": False}
        if row and row["needs_key"] and not row["key"]:
            console.write(sdk, f"{label} needs an API key first.")
            if not _ask_key(sdk, provider or backend, label, backend):
                return f"no key given, so nothing was added; /model key {provider or backend} stores one later"
    model_id = _ask_model(console, sdk, backend, provider, label, listed=choice != "custom")
    if model_id is None:
        return "nothing added"
    name = sdk.dialog.ask("Name the profile", f"An empty line calls it {model_id}.")
    name = (name or "").strip() or model_id
    replace = False
    if name in sdk.llm.profiles():
        if not sdk.dialog.ask(f"There is already a profile called {name}. Replace it?", schema={"type": "boolean"}):
            return "nothing added"
        replace = True
    sdk.llm.add_profile(name, backend, provider=provider, model=model_id, base_url=base_url, replace=replace)
    out = f"added the profile {name}: {label}, model {model_id}"
    if sdk.dialog.ask("Make it the default?", "The default profile is the one that answers in conversations.",
                      schema={"type": "boolean"}):
        sdk.llm.use(name)
        out += "; it is the default now"
    return out + "\n/model effort and /model set change the default profile's parameters."


def _has_anthropic_key(sdk):
    try:
        return bool(sdk.anthropic.keys().get("anthropic"))
    except sdk.Failed:
        return False


def _ask_model(console, sdk, backend, provider, label, listed=True):
    """The model id: picked from the provider's live list when there is one, else typed. None: left."""
    rows = []
    if listed:
        try:
            rows = [m for m in sdk.llm.models()
                    if m.get("backend") == backend and m.get("provider") == (provider or backend) and m.get("id")]
        except sdk.Failed:
            rows = []
    if rows:
        options = [{"answer": m["id"], "label": m["id"] + (f" ({m['context'] // 1000}k context)"
                                                             if isinstance(m.get("context"), int) and m["context"] >= 1000
                                                             else "")}
                   for m in rows[:MOST_SHOWN]]
        more = f"{len(rows) - MOST_SHOWN} more are not shown; type the id of one of them. " if len(rows) > MOST_SHOWN else ""
        options.append({"answer": TYPE_IT, "label": TYPE_IT})
        picked = sdk.dialog.ask(f"Which {label} model?", more.strip(), schema=_choice(options))
        if picked != TYPE_IT:
            return picked
    elif listed:
        console.write(sdk, f"could not get {label}'s list of models (it did not answer, or lists none); type the id.")
    typed = sdk.dialog.ask("The model's id", f"The name {label} knows the model by, for example gpt-4o or deepseek-chat.")
    if typed is None or not typed.strip():
        return None
    return typed.strip()


def _choice(options):
    """A choice's schema from [{"answer", "label"}]."""
    return {"type": "string", "oneOf": [{"const": o["answer"], "title": o["label"]} for o in options]}
