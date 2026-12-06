"""The bundled system_one plugin: one door to every System One model.

A System One model (TypeSafe's name for them) reads a *state*, a JSON object or text, and answers typed
questions about it, all at once and in about a tenth of a second: a noul is a probability of yes, a choice
picks one of the options given, a score places it on levels given. It never writes text, so it is for fast
judgments, not conversation.

As the llm plugin does for language models, this one owns the *profiles* (a name -> which backend, which
server preset, which model) and the kind `system_one_backend`; a backend plugin (the bundled
typesafe_compat) is a member of it and talks to one kind of server. Callers write
`sdk.system_one.answer(state, questions)`; which model answers is the person's settings.

The page (pages/models, at /system_one/models) sets up profiles and keys. Its "Try it" sends a sample
question through a profile as the person's own request, so the "Reach a site" question for the model's
server comes to them there, to be answered "Always allow": a caller that may not ask the person (an
approval mode) can then reach it too.
"""

import time

from kernel import Plugin, capability

TYPES = ("noul", "choice", "score", "box")


class SystemOne(Plugin):
    name = "system_one"
    description = "Routes questions to the System One model a profile names (TypeSafe's Jev, or Kev)."
    settings = {
        "profiles": {"type": "object", "default": {},
                     "description": ("Profiles by name: {backend: the backend plugin's capability (typesafe_compat), "
                                     "provider: a preset of that backend (typesafe, kev, custom), model: its model id "
                                     "(jev-latest, kev-latest), base_url: a different server address (optional)}.")},
        "default_profile": {"type": "string", "default": "",
                            "description": "The profile answer() uses when the caller names none; while it names none, the first one."},
    }
    kinds = {
        "system_one_backend": {
            "description": (
                "Talks to one kind of System One server. answer(request): request is {model, state, questions, "
                "provider, base_url}, questions as TypeSafe's API takes them ({id: {type: noul|choice|score, "
                "instructions, criteria?}}); it returns {answers, usage, model}, answers keyed by question id as "
                "TypeSafe gives them (noul: {type, noul}; choice: {type, choice, confidence, probabilities}; score: "
                "{type, score, confidence, probabilities, legend}). Errors are sdk.Failed with code auth, "
                "rate_limited, bad_request, unreachable, timeout or unavailable. models() lists [{id, provider?, "
                "label?}]. providers() lists the servers it reaches [{provider, label, base_url, needs_key, key}] "
                "(key: whether one is stored, never the key); set_key(provider, key) stores one."
            ),
            "methods": {"answer": ["request"], "models": [], "providers": [], "set_key": ["provider", "key"]},
            "required": ["answer"],
            "meta": {"display_name": ""},
        },
    }

    # --- the capability ---------------------------------------------------------------------

    @capability("system_one", label="ask a System One model")
    def answer(self, sdk, state, questions: dict, profile: str = "") -> dict:
        """Ask a System One model questions about a state, all at once.

        Args:
            state: What the questions are about: a JSON object (named parts, which questions can point at with
                backticks, as `ticket.subject`), a list, or text.
            questions: {id: {"type": "noul" | "choice" | "score", "instructions": the question in full (the id is
                never shown to the model), "criteria": for choice {option: description}, for score [level, ...],
                for noul optionally {"true": ..., "false": ...}}}.
            profile: The profile to use; "" for the default.

        Returns:
            {"answers": {id: answer}, "usage", "model", "profile"}: a noul answer is {"type": "noul", "noul": the
            probability of yes}; a choice {"choice", "confidence", "probabilities"}; a score {"score",
            "confidence", "probabilities", "legend"}. Every question is answered, or the call fails.
        """
        if not isinstance(questions, dict) or not questions:
            raise sdk.Failed("questions must be {id: {type, instructions, ...}}, at least one", "invalid_argument")
        for qid, q in questions.items():
            if not isinstance(q, dict) or q.get("type") not in TYPES or not q.get("instructions"):
                raise sdk.Failed(f"question {qid!r} needs a type ({', '.join(TYPES)}) and its instructions", "invalid_argument")
        name, prof = self._pick(sdk, profile)
        member = f"{prof['backend']}.answer"
        if member not in {m["name"] for m in sdk.kinds.list("system_one_backend")}:
            raise sdk.Failed(f"profile {name!r} uses the backend {prof['backend']!r}, which is not running", "unavailable",
                             retryable=True)
        request = {"model": prof["model"], "state": state, "questions": questions, "provider": prof["provider"],
                   "base_url": prof["base_url"]}
        got = sdk.kinds.call("system_one_backend", member, {"request": request})
        answers = got.get("answers") if isinstance(got, dict) else None
        if not isinstance(answers, dict):
            raise sdk.Failed(f"{prof['backend']} answered without answers", "unavailable")
        for qid, q in questions.items():
            problem = _wrong(answers.get(qid), q["type"])
            if problem:
                raise sdk.Failed(f"{prof['backend']}'s answer to {qid!r} {problem}", "unavailable")
        return {"answers": {qid: answers[qid] for qid in questions}, "usage": got.get("usage") or {},
                "model": str(got.get("model") or prof["model"]), "profile": name}

    @capability("system_one", label="list the System One profiles")
    def profiles(self, sdk) -> dict:
        """The profiles the person has set up, and which one is the default.

        Returns:
            {name: {"backend", "provider", "model", "base_url", "default": bool}}.
        """
        chosen = self._default(sdk)
        return {name: {"backend": str(p.get("backend") or ""), "provider": str(p.get("provider") or ""),
                       "model": str(p.get("model") or ""), "base_url": str(p.get("base_url") or ""),
                       "default": name == chosen}
                for name, p in (sdk.config.read("profiles") or {}).items() if isinstance(p, dict)}

    @capability("system_one", label="list the System One models on offer")
    def models(self, sdk) -> list:
        """Every model every running backend can reach: [{"backend", "provider", "id", "label"}]; a backend whose
        listing fails is logged and skipped."""
        out = []
        for member in sdk.kinds.list("system_one_backend"):
            if member["method"] != "models":
                continue
            try:
                rows = sdk.kinds.call("system_one_backend", member["name"])
            except sdk.Failed as exc:
                sdk.log.warning(f"system_one: {member['name']} failed: {exc}")
                continue
            out += [{"backend": member["capability"], "provider": str(r.get("provider") or member["capability"]),
                     "id": str(r.get("id") or ""), "label": str(r.get("label") or "")}
                    for r in rows or [] if isinstance(r, dict)]
        return out

    def _default(self, sdk) -> str:
        profiles = sdk.config.read("profiles") or {}
        if not isinstance(profiles, dict):
            return ""
        chosen = sdk.config.read("default_profile") or ""
        return chosen if chosen in profiles else next(iter(profiles), "")

    def _pick(self, sdk, name):
        """(name, profile) for a profile's name, or the default's when it is ""."""
        profiles = sdk.config.read("profiles") or {}
        name = name or self._default(sdk)
        if not name:
            raise sdk.Failed("no System One model is set up yet: add one on the System One models page "
                             "(/system_one/models)", "invalid_argument")
        p = profiles.get(name) if isinstance(profiles, dict) else None
        if not isinstance(p, dict) or not p.get("backend"):
            known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) and profiles else "none"
            raise sdk.Failed(f"no profile {name!r}; the profiles are: {known}", "invalid_argument")
        return name, {"backend": str(p["backend"]), "provider": str(p.get("provider") or ""),
                      "model": str(p.get("model") or ""), "base_url": str(p.get("base_url") or "")}

    # --- the page (pages/models, at /system_one/models) ------------------------------------------

    @capability("system_one", kind="page")
    def overview(self, sdk) -> dict:
        """What the page shows: {profiles: [{name, backend, provider, label, model, base_url, default}], providers:
        [{backend, provider, label, base_url, needs_key, key}]}; key says whether one is stored, never what it is."""
        providers = []
        for member in sdk.kinds.list("system_one_backend"):
            if member["method"] != "providers":
                continue
            try:
                rows = sdk.kinds.call("system_one_backend", member["name"]) or []
            except sdk.Failed as exc:
                sdk.log.warning(f"system_one: {member['name']} failed: {exc}")
                continue
            providers += [{"backend": member["capability"], "provider": str(r.get("provider") or ""),
                           "label": str(r.get("label") or r.get("provider") or ""), "base_url": str(r.get("base_url") or ""),
                           "needs_key": bool(r.get("needs_key")), "key": bool(r.get("key"))}
                          for r in rows if isinstance(r, dict)]
        labels = {(p["backend"], p["provider"]): p["label"] for p in providers}
        profiles = [{"name": name, **p, "label": labels.get((p["backend"], p["provider"])) or p["provider"] or p["backend"]}
                    for name, p in self.profiles(sdk).items()]
        return {"profiles": profiles, "providers": providers}

    @capability("system_one", kind="page")
    def catalog(self, sdk, backend: str, provider: str = "") -> list:
        """The models one server offers, for the page's model field: [{id, label}]; [] when it cannot say."""
        return [{"id": r["id"], "label": r["label"]} for r in self.models(sdk)
                if r["backend"] == backend and r["provider"] == (provider or backend)]

    @capability("system_one", kind="page")
    def save(self, sdk, name: str, backend: str, provider: str, model: str, base_url: str = "", was: str = "",
             default: bool = False) -> dict:
        """Add a profile, or change one (was: its name before; a new name renames it); default makes it the
        default. The overview after."""
        name = name.strip() if isinstance(name, str) else ""
        if not name or len(name) > 64 or not name.isprintable():
            raise sdk.Failed("a profile name is 1 to 64 printable characters", "invalid_argument")
        if not isinstance(backend, str) or not backend.strip() or not isinstance(model, str) or not model.strip():
            raise sdk.Failed("the profile needs a server and a model", "invalid_argument")
        base_url = (base_url or "").strip().rstrip("/")
        if base_url and not base_url.startswith(("http://", "https://")):
            raise sdk.Failed("the server address must start with http:// or https://", "invalid_argument")
        profiles = dict(sdk.config.read("profiles") or {})
        if name in profiles and name != was:
            raise sdk.Failed(f"there is already a profile called {name!r}", "invalid_argument")
        was_default = bool(was) and self._default(sdk) == was
        entry = {"backend": backend.strip(), "model": model.strip()}
        if (provider or "").strip():
            entry["provider"] = provider.strip()
        if base_url:
            entry["base_url"] = base_url
        if was and was != name:
            profiles.pop(was, None)
        profiles[name] = entry
        sdk.config.write("profiles", profiles)
        if default or was_default:
            sdk.config.write("default_profile", name)
        return self.overview(sdk)

    @capability("system_one", kind="page")
    def drop(self, sdk, name: str) -> dict:
        """Remove a profile (not the default one). The overview after."""
        profiles = dict(sdk.config.read("profiles") or {})
        if name not in profiles:
            raise sdk.Failed(f"no profile {name!r}", "not_found")
        if name == self._default(sdk) and len(profiles) > 1:
            raise sdk.Failed(f"{name!r} is the default profile; make another one the default first", "illegal")
        del profiles[name]
        sdk.config.write("profiles", profiles)
        return self.overview(sdk)

    @capability("system_one", kind="page")
    def choose(self, sdk, name: str) -> dict:
        """Make a profile the default. The overview after."""
        if name not in (sdk.config.read("profiles") or {}):
            raise sdk.Failed(f"no profile {name!r}", "not_found")
        sdk.config.write("default_profile", name)
        return self.overview(sdk)

    @capability("system_one", kind="page")
    def key(self, sdk, backend: str, provider: str, key: str) -> dict:
        """Store a server's key through its backend. The person typed it on this page, so the call goes as their
        own front end's (the backends' set_key policy lets that through unasked). The overview after."""
        member = f"{backend}.set_key"
        if member not in {m["name"] for m in sdk.kinds.list("system_one_backend")}:
            raise sdk.Failed(f"the backend {backend!r} takes no keys", "not_found")
        with sdk.scope(by="user", frontend="system_one"):
            sdk.kinds.call("system_one_backend", member, {"provider": provider, "key": key})
        return self.overview(sdk)

    @capability("system_one", kind="page")
    def try_profile(self, sdk, name: str) -> dict:
        """Ask a profile's model one sample question, as the person: {model, noul, ms}. Reaching its server
        the first time asks them, here, where they can answer "Always allow"."""
        began = time.monotonic()
        got = self.answer(sdk, {"message": "Please delete the old drafts folder."},
                          {"deletes": {"type": "noul", "instructions": "Does `message` ask for something to be deleted?"}},
                          name)
        return {"model": got["model"], "noul": got["answers"]["deletes"].get("noul"),
                "ms": round((time.monotonic() - began) * 1000)}


def _wrong(answer, kind):
    """What is wrong with one answer, in a few words; "" when nothing is."""
    if not isinstance(answer, dict):
        return "is missing"
    if kind == "noul":
        p = answer.get("noul")
        ok = isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 1
        return "" if ok else "has no probability (noul) from 0 to 1"
    if kind in ("choice", "score") and not isinstance(answer.get("probabilities"), dict):
        return "has no probabilities"
    return ""
