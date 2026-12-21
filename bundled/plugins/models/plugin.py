"""The bundled models plugin: the profiles every kind of model is set up with, and the page that sets them up.

A kind of model (language models, decision models, voice models...) is a router plugin that does the work: llm
sends chats, decision asks typed questions, voice writes down recordings. Each router is a member of the kind `model_kind`, which this plugin defines, and
each defines a kind of its own for the work its backends do (llm_backend's chat, decision_backend's answer). What
every kind shares is here:

- the *profiles*: a name -> which backend, which of its providers, which model, which parameters; and each kind's
  default. A router reads the one to use with sdk.models.pick(kind, profile).
- the kind `model_backend`: what every backend offers, whatever it serves (its meta model_kind says which kind):
  the providers it reaches, the models they offer, their keys, a sign-in.

The page (pages/index) is at /models, which lists the kinds, and /models?kind=llm is one kind's profiles and keys.
A new kind of model is a new router with a model_kind member, and a kind for its backends' work: its page comes by
itself. A backend serves one kind (a capability's providers method is one kind's member); a backend that serves two
is two plugins, until one needs to be one.
"""

import time

from kernel import Plugin, capability

MAX_NAME = 64                         # characters in a profile's name


class Models(Plugin):
    name = "models"
    description = "Keeps the model profiles of every kind of model (language, decision...) and the page that sets them up."
    settings = {
        "profiles": {"type": "object", "default": {},
                     "description": ("Profiles by kind of model, then by name: {llm: {name: {backend: the backend "
                                     "plugin's capability (openai_compat, anthropic, codex), provider: a preset of that "
                                     "backend (openai, ollama...; optional), model: its model id, base_url: a different "
                                     "server address (optional), params: the kind's parameters (optional)}}, "
                                     "decision: {...}}.")},
        "defaults": {"type": "object", "default": {},
                     "description": ("Each kind's default profile, {llm: name, decision: name}: the one used when a "
                                     "caller names none; while a kind's names none, its first profile.")},
    }
    kinds = {
        "model_kind": {
            "description": (
                "A kind of model people set up profiles for: its router plugin, whose capability names the kind "
                "(llm, decision) and does the work (llm.chat). sample(profile) tries a profile with one small "
                "request, for the page's Try it: {model, said (what came back, in a sentence)}. check(params) checks "
                "a profile's parameters and returns them as they are kept (a value None removes that one), or raises "
                "sdk.Failed (invalid_argument); without it a kind's profiles keep what they are given. The meta "
                "says how the page shows the kind: title ('Language models'), about (a sentence under it), empty "
                "(what it says while there is no profile), params (the profile form's fields: [{name, label, type: "
                "number | integer | choice | text, hint?, min?, max?, step?, options?: [{value, label}]}]), order (lower "
                "first)."
            ),
            "methods": {"sample": ["profile"], "check": ["params"]},
            "required": ["sample"],
            "meta": {"title": "", "about": "", "empty": "", "params": [], "order": 50},
        },
        "model_backend": {
            "description": (
                "What every model backend offers beside its kind's own work (llm_backend's chat...); the meta "
                "model_kind names the kind it serves (llm, decision). providers() lists the providers it reaches "
                "[{provider, label, base_url, needs_key, takes_key?, signs_in?, key}] (takes_key: it can use a key "
                "it does not need; signs_in: it is reached by signing in to an account instead, and key says whether "
                "someone is; key: whether one is stored, never the key). models(servers) lists [{id, label?, "
                "provider?, ...}]: servers is [{provider, base_url}], the profiles' of this backend, so a local "
                "server is asked only when one uses it. set_key(provider, key) stores a key; sign_in(provider) signs "
                "in, asking the person what it needs, and answers who is signed in."
            ),
            "methods": {"providers": [], "models": ["servers"], "set_key": ["provider", "key"],
                        "sign_in": ["provider"]},
            "required": ["providers"],
            "meta": {"model_kind": ""},
        },
    }

    # --- reading the profiles ---------------------------------------------------------------------

    @capability("models", label="list the kinds of model")
    def model_kinds(self, sdk) -> list:
        """The kinds of model there are, from the running routers.

        Returns:
            [{"kind", "title", "about", "empty", "params", "profiles": how many, "default": its default profile's
            name ("" with none)}], in the kinds' order.
        """
        out = []
        for m in sdk.kinds.list("model_kind"):
            if m["method"] == "sample":
                meta, kind = m["meta"], m["capability"]
                out.append({"kind": kind, "title": str(meta.get("title") or kind), "about": str(meta.get("about") or ""),
                            "empty": str(meta.get("empty") or ""), "params": list(meta.get("params") or []),
                            "order": meta.get("order", 50), "profiles": len(self._of(sdk, kind)),
                            "default": self._default(sdk, kind)})
        out.sort(key=lambda k: (k["order"] if isinstance(k["order"], (int, float)) else 50, k["title"]))
        return [{k: v for k, v in row.items() if k != "order"} for row in out]

    @capability("models", label="list the model profiles")
    def profiles(self, sdk, kind: str) -> dict:
        """One kind's profiles, and which is its default.

        Args:
            kind: The kind of model: llm, decision (model_kinds() lists them).

        Returns:
            {name: {"backend", "provider", "model", "base_url", "params", "default": bool}}: provider and base_url
            are "" when the profile gives none.
        """
        chosen = self._default(sdk, kind)
        return {name: {**_entry(p), "default": name == chosen} for name, p in self._of(sdk, kind).items()}

    @capability("models", label="read a model profile")
    def pick(self, sdk, kind: str, profile: str = "") -> dict:
        """The profile a router uses: the one named, or the kind's default.

        Args:
            kind: The kind of model: llm, decision.
            profile: The profile's name; "" for the default.

        Returns:
            {"name", "backend", "provider", "model", "base_url", "params"}.
        """
        profiles = self._of(sdk, kind)
        name = profile or self._default(sdk, kind)
        if not name:
            raise sdk.Failed(f"no {self._title(sdk, kind)} profile is set up yet: add one on its page "
                             f"(/models?kind={kind})", "invalid_argument")
        p = profiles.get(name)
        if not isinstance(p, dict) or not isinstance(p.get("backend"), str) or not p["backend"]:
            known = ", ".join(sorted(profiles)) or "none"
            raise sdk.Failed(f"no {kind} profile {name!r}; the profiles are: {known}", "invalid_argument")
        return {"name": name, **_entry(p)}

    @capability("models", label="list the models on offer")
    def models(self, sdk, kind: str) -> list:
        """Every model every running backend of a kind can reach.

        Args:
            kind: The kind of model: llm, decision.

        Returns:
            [{"backend", "provider", "id", "label", ...}]: each backend's own entries (an llm backend's carry
            context too), tagged with the backend; provider is the backend's preset, or the backend's name when it
            has none. A backend whose listing fails is logged and skipped.
        """
        out, profiles = [], self._of(sdk, kind)
        for member in self._backends(sdk, kind, "models"):
            servers = [{"provider": str(p.get("provider") or ""), "base_url": str(p.get("base_url") or "")}
                       for p in profiles.values() if isinstance(p, dict) and p.get("backend") == member["capability"]]
            try:
                rows = sdk.kinds.call("model_backend", member["name"], {"servers": servers})
            except sdk.Failed as exc:
                sdk.log.warning(f"models: {member['name']} failed: {exc}")
                continue
            out += [dict(r, backend=member["capability"], provider=str(r.get("provider") or member["capability"]),
                         id=str(r.get("id") or ""), label=str(r.get("label") or ""))
                    for r in rows or [] if isinstance(r, dict)]
        return out

    # --- changing them (this plugin's own settings: free) -------------------------------------------

    @capability("models", label="choose the default model profile")
    def use(self, sdk, kind: str, profile: str) -> dict:
        """Make a profile its kind's default.

        Args:
            kind: The kind of model: llm, decision.
            profile: The profile's name.

        Returns:
            The kind's profiles, as profiles() gives them.
        """
        profiles = self._of(sdk, kind)
        if not isinstance(profile, str) or profile not in profiles:
            raise sdk.Failed(f"no {kind} profile {profile!r}; the profiles are: {', '.join(sorted(profiles)) or 'none'}",
                             "invalid_argument")
        sdk.config.write("defaults", {**_dict(sdk.config.read("defaults")), kind: profile})
        return self.profiles(sdk, kind)

    @capability("models", label="add a model profile")
    def add(self, sdk, kind: str, name: str, backend: str, provider: str = "", model: str = "", base_url: str = "",
            params: dict = None, replace: bool = False) -> dict:
        """Add a profile (or replace one, when replace is True).

        Args:
            kind: The kind of model: llm, decision.
            name: The profile's name: up to 64 printable characters.
            backend: The backend plugin's capability: openai_compat, anthropic, typesafe_compat...
            provider: A preset of that backend (openai, ollama, typesafe...); "" when it has none.
            model: The model id the provider knows it by.
            base_url: A different server address; "" for the provider's own.
            params: The kind's parameters (an llm profile's temperature, max_output_tokens, reasoning_effort,
                top_p, stop, context, extra); None for none.
            replace: Overwrite a profile of the same name instead of failing.

        Returns:
            The kind's profiles, as profiles() gives them.
        """
        self._kind(sdk, kind)
        name = name.strip() if isinstance(name, str) else name
        if not isinstance(name, str) or not name or len(name) > MAX_NAME or not name.isprintable():
            raise sdk.Failed(f"a profile name is 1 to {MAX_NAME} printable characters", "invalid_argument")
        for field, value in (("backend", backend), ("model", model)):
            if not isinstance(value, str) or not value.strip():
                raise sdk.Failed(f"the profile needs a {field}", "invalid_argument")
        for field, value in (("provider", provider), ("base_url", base_url)):
            if not isinstance(value, str):
                raise sdk.Failed(f"{field} must be text", "invalid_argument")
        base_url = base_url.strip().rstrip("/")
        if base_url and not base_url.startswith(("http://", "https://")):
            raise sdk.Failed("the server address must start with http:// or https://", "invalid_argument")
        if params is not None and not isinstance(params, dict):
            raise sdk.Failed("params must be a dict", "invalid_argument")
        profiles = self._of(sdk, kind)
        if name in profiles and not replace:
            raise sdk.Failed(f"there is already a {kind} profile called {name!r}", "invalid_argument")
        entry = {"backend": backend.strip(), "model": model.strip()}
        if provider.strip():
            entry["provider"] = provider.strip()
        if base_url:
            entry["base_url"] = base_url
        params = self._check(sdk, kind, params or {})
        if params:
            entry["params"] = params
        self._write(sdk, kind, {**profiles, name: entry})
        return self.profiles(sdk, kind)

    @capability("models", label="remove a model profile")
    def remove(self, sdk, kind: str, name: str) -> dict:
        """Remove a profile. The default one can't be removed while there are others: choose another default first.

        Args:
            kind: The kind of model: llm, decision.
            name: The profile's name.

        Returns:
            The kind's profiles left, as profiles() gives them.
        """
        profiles = self._of(sdk, kind)
        if not isinstance(name, str) or name not in profiles:
            raise sdk.Failed(f"no {kind} profile {name!r}; the profiles are: {', '.join(sorted(profiles)) or 'none'}",
                             "not_found")
        if name == self._default(sdk, kind) and len(profiles) > 1:
            raise sdk.Failed(f"{name!r} is the default profile; make another one the default first", "illegal")
        self._write(sdk, kind, {n: p for n, p in profiles.items() if n != name})
        return self.profiles(sdk, kind)

    @capability("models", label="change a model profile's parameter")
    def set_param(self, sdk, kind: str, profile: str, name: str, value=None) -> dict:
        """Set one parameter of a profile, or remove it. The kind checks it: an llm profile keeps temperature,
        top_p, max_output_tokens, reasoning_effort, stop and context checked in params, and any other name in
        params.extra, sent to the provider as is; context is never sent (it is the most tokens the model reads).

        Args:
            kind: The kind of model: llm, decision.
            profile: The profile's name; "" for the default profile.
            name: The parameter's name.
            value: Its value; None removes the parameter.

        Returns:
            The profile after the change: {"backend", "provider", "model", "base_url", "params", "default"}.
        """
        self._kind(sdk, kind)
        profiles = self._of(sdk, kind)
        profile = profile or self._default(sdk, kind)
        if not isinstance(profile, str) or not isinstance(profiles.get(profile), dict):
            raise sdk.Failed(f"no {kind} profile {profile!r}; the profiles are: {', '.join(sorted(profiles)) or 'none'}",
                             "not_found")
        if not isinstance(name, str) or not name:
            raise sdk.Failed("say which parameter", "invalid_argument")
        entry = dict(profiles[profile])
        params = self._check(sdk, kind, {**_dict(entry.get("params")), name: value})
        entry.pop("params", None)
        if params:
            entry["params"] = params
        self._write(sdk, kind, {**profiles, profile: entry})
        return self.profiles(sdk, kind)[profile]

    # --- the page (pages/index, at /models and /models?kind=<kind>) --------------------------------------

    @capability("models", kind="page")
    def overview(self, sdk, kind: str = "") -> dict:
        """What the page shows. With no kind, {kinds: model_kinds()}. With one, {kind: its entry in model_kinds(),
        profiles: [{name, backend, provider, label, model, base_url, params, default}], providers: [{backend,
        provider, label, base_url, needs_key, takes_key, signs_in, key}]}: label is the provider's name as people
        read it; key says whether a key is stored, or someone signed in (never the key)."""
        if not kind:
            return {"kinds": self.model_kinds(sdk)}
        about = next((k for k in self.model_kinds(sdk) if k["kind"] == kind), None)
        if about is None:
            raise sdk.Failed(f"no kind of model {kind!r} is running", "not_found")
        providers = []
        for member in self._backends(sdk, kind, "providers"):
            try:
                rows = sdk.kinds.call("model_backend", member["name"]) or []
            except sdk.Failed as exc:
                sdk.log.warning(f"models: {member['name']} failed: {exc}")
                continue
            providers += [{"backend": member["capability"], "provider": str(r.get("provider") or ""),
                           "label": str(r.get("label") or r.get("provider") or ""), "base_url": str(r.get("base_url") or ""),
                           "needs_key": bool(r.get("needs_key")), "takes_key": bool(r.get("needs_key") or r.get("takes_key")),
                           "signs_in": bool(r.get("signs_in")), "key": bool(r.get("key"))}
                          for r in rows if isinstance(r, dict)]
        labels = {(p["backend"], p["provider"]): p["label"] for p in providers}
        profiles = [{"name": name, **p, "label": labels.get((p["backend"], p["provider"] or p["backend"]))
                     or labels.get((p["backend"], p["provider"])) or p["provider"] or p["backend"]}
                    for name, p in self.profiles(sdk, kind).items()]
        return {"kind": about, "profiles": profiles, "providers": providers}

    @capability("models", kind="page")
    def catalog(self, sdk, kind: str, backend: str, provider: str = "") -> list:
        """The models one provider offers, for the page's model field: [{id, label}]; [] when it cannot say."""
        want = provider or backend
        return [{"id": r["id"], "label": r["label"]} for r in self.models(sdk, kind)
                if r["backend"] == backend and r["provider"] == want]

    @capability("models", kind="page")
    def save(self, sdk, kind: str, name: str, backend: str, provider: str, model: str, base_url: str = "",
             params: dict | None = None, was: str = "", default: bool = False) -> dict:
        """Add a profile, or change one (was: its name before; a new name renames it); default makes it the
        default. The overview after."""
        name = name.strip() if isinstance(name, str) else name
        renamed = bool(was) and was != name
        if renamed and name in self._of(sdk, kind):
            raise sdk.Failed(f"there is already a profile called {name!r}", "invalid_argument")
        was_default = bool(was) and self._default(sdk, kind) == was
        self.add(sdk, kind, name, backend, provider, model, base_url, params, replace=bool(was) and not renamed)
        if default or (renamed and was_default):
            self.use(sdk, kind, name)
        if renamed:
            self._write(sdk, kind, {n: p for n, p in self._of(sdk, kind).items() if n != was})
        return self.overview(sdk, kind)

    @capability("models", kind="page")
    def drop(self, sdk, kind: str, name: str) -> dict:
        """Remove a profile (not the default one, while there are others). The overview after."""
        self.remove(sdk, kind, name)
        return self.overview(sdk, kind)

    @capability("models", kind="page")
    def choose(self, sdk, kind: str, name: str) -> dict:
        """Make a profile its kind's default. The overview after."""
        self.use(sdk, kind, name)
        return self.overview(sdk, kind)

    @capability("models", kind="page")
    def key(self, sdk, kind: str, backend: str, provider: str, key: str) -> dict:
        """Store a provider's key through its backend. The person typed it on this page, so the backends' set_key
        policy, seeing the chain person, http, models, lets it through unasked. The overview after."""
        member = f"{backend}.set_key"
        if member not in {m["name"] for m in self._backends(sdk, kind, "set_key")}:
            raise sdk.Failed(f"the backend {backend!r} takes no keys", "not_found")
        sdk.kinds.call("model_backend", member, {"provider": provider, "key": key})
        return self.overview(sdk, kind)

    @capability("models", kind="page")
    def sign_in(self, sdk, kind: str, backend: str, provider: str) -> dict:
        """Sign in to a provider that is signed in to instead of keyed (providers' signs_in), through its backend:
        it asks the person what it needs (a code to type, say) and waits for them. The overview after, with
        "said": the backend's words about who is signed in."""
        member = f"{backend}.sign_in"
        if member not in {m["name"] for m in self._backends(sdk, kind, "sign_in")}:
            raise sdk.Failed(f"the backend {backend!r} has no sign-in", "not_found")
        said = sdk.kinds.call("model_backend", member, {"provider": provider})
        return {**self.overview(sdk, kind), "said": str(said or "")}

    @capability("models", kind="page")
    def try_it(self, sdk, kind: str, name: str) -> dict:
        """Send a profile one small request, as the person: {model, said, ms}. Reaching its server the first time
        asks them, here, where they can answer "Always allow": a caller that may not ask them (an approval mode)
        can then reach it too."""
        self._kind(sdk, kind)
        began = time.monotonic()
        got = sdk.kinds.call("model_kind", f"{kind}.sample", {"profile": name})
        got = got if isinstance(got, dict) else {}
        return {"model": str(got.get("model") or ""), "said": str(got.get("said") or ""),
                "ms": round((time.monotonic() - began) * 1000)}

    # --- helpers ------------------------------------------------------------------------------------

    def _of(self, sdk, kind) -> dict:
        """One kind's stored profiles, {name: entry}; {} when it has none."""
        if not isinstance(kind, str) or not kind:
            raise sdk.Failed("say which kind of model: llm, decision (models.model_kinds lists them)", "invalid_argument")
        return {n: p for n, p in _dict(_dict(sdk.config.read("profiles")).get(kind)).items() if isinstance(p, dict)}

    def _write(self, sdk, kind, profiles):
        sdk.config.write("profiles", {**_dict(sdk.config.read("profiles")), kind: profiles})

    def _default(self, sdk, kind) -> str:
        """A kind's default profile: the one the defaults setting names, or while it names none (nothing is set up
        yet, or that one was removed elsewhere) the first; "" when there is none."""
        profiles = self._of(sdk, kind)
        chosen = _dict(sdk.config.read("defaults")).get(kind) or ""
        return chosen if chosen in profiles else next(iter(profiles), "")

    def _kind(self, sdk, kind) -> dict:
        """A running kind's model_kind member, or not_found."""
        found = {m["capability"]: m for m in sdk.kinds.list("model_kind") if m["method"] == "sample"}
        if kind not in found:
            raise sdk.Failed(f"no kind of model {kind!r} is running; the kinds are: {', '.join(sorted(found)) or 'none'}",
                             "not_found")
        return found[kind]

    def _title(self, sdk, kind) -> str:
        """A kind's name in a sentence: "language model" for llm's "Language models"."""
        meta = next((m["meta"] for m in sdk.kinds.list("model_kind")
                     if m["method"] == "sample" and m["capability"] == kind), {})
        title = str(meta.get("title") or "").strip()
        return (title[0].lower() + title[1:]).removesuffix("s") if title else kind

    def _check(self, sdk, kind, params) -> dict:
        """A profile's parameters as its kind keeps them: through its check member when it has one (it may raise),
        else as given, with None values left out."""
        name = f"{kind}.check"
        if any(m["name"] == name for m in sdk.kinds.list("model_kind")):
            got = sdk.kinds.call("model_kind", name, {"params": params})
            return _dict(got)
        return {k: v for k, v in params.items() if v is not None}

    def _backends(self, sdk, kind, method) -> list:
        """The running model_backend members that serve a kind, for one method."""
        return [m for m in sdk.kinds.list("model_backend")
                if m["method"] == method and m["meta"].get("model_kind") == kind]


def _dict(value) -> dict:
    return dict(value) if isinstance(value, dict) else {}


def _entry(p) -> dict:
    """A stored profile with every field there: provider and base_url "" when it gives none, params {}."""
    return {"backend": str(p.get("backend") or ""), "provider": str(p.get("provider") or ""),
            "model": str(p.get("model") or ""), "base_url": str(p.get("base_url") or ""),
            "params": _dict(p.get("params"))}
