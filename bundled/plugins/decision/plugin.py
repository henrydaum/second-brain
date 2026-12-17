"""The bundled decision plugin: one door to every decision model.

A decision model (TypeSafe calls them decision models) reads a *state*, a JSON object or text, and answers typed
questions about it, all at once and in about a tenth of a second: a noul is a probability of yes, a choice
picks one of the options given, a score places it on levels given. It never writes text, so it is for fast
judgments, not conversation.

As the llm plugin does for language models, this one owns the *profiles* (a name -> which backend, which
server preset, which model) and the kind `decision_backend`; a backend plugin (the bundled
typesafe_compat) is a member of it and talks to one kind of server. Callers write
`sdk.decision.answer(state, questions)`; which model answers is the person's settings. Its profile code and its
page are a twin of llm's (overview, catalog, save, drop, choose, key): a change to one belongs in the other.
llm's sign_in (a provider signed in to instead of keyed, the codex backend's) has no twin here: no decision
backend signs in. Add one when one does.

The page (pages/models, at /decision/models) sets up profiles and keys. Its "Try it" sends a sample
question through a profile as the person's own request, so the "Reach a site" question for the model's
server comes to them there, to be answered "Always allow": a caller that may not ask the person (an
approval mode) can then reach it too.
"""

import time

from kernel import Plugin, capability

TYPES = ("noul", "choice", "score", "box")


class Decision(Plugin):
    name = "decision"
    description = "Routes questions to the decision model a profile names (TypeSafe's Jev, or Kev)."
    settings = {
        "profiles": {"type": "object", "default": {},
                     "description": ("Profiles by name: {backend: the backend plugin's capability (typesafe_compat), "
                                     "provider: a preset of that backend (typesafe, kev, custom), model: its model id "
                                     "(jev-latest, kev-latest), base_url: a different server address (optional)}.")},
        "default_profile": {"type": "string", "default": "",
                            "description": "The profile answer() uses when the caller names none; while it names none, the first one."},
    }
    kinds = {
        "decision_backend": {
            "description": (
                "Talks to one kind of decision model server. answer(request): request is {model, state, questions, "
                "provider, base_url}, questions as TypeSafe's API takes them ({id: {type: noul|choice|score, "
                "instructions, criteria?}}); it returns {answers, usage, model}, answers keyed by question id as "
                "TypeSafe gives them (noul: {type, noul}; choice: {type, choice, confidence, probabilities}; score: "
                "{type, score, confidence, probabilities, legend}). Errors are sdk.Failed with code auth, "
                "rate_limited, bad_request, unreachable, timeout or unavailable. models(servers) lists [{id, provider?, "
                "label?}]; servers is [{provider, base_url}], the profiles' of this backend. providers() lists the servers it reaches [{provider, label, base_url, needs_key, key}] "
                "(key: whether one is stored, never the key); set_key(provider, key) stores one."
            ),
            "methods": {"answer": ["request"], "models": ["servers"], "providers": [], "set_key": ["provider", "key"]},
            "required": ["answer"],
            "meta": {"display_name": ""},
        },
    }

    # --- the capability ---------------------------------------------------------------------

    @capability("decision", label="ask a decision model")
    def answer(self, sdk, state, questions: dict, profile: str = "") -> dict:
        """Ask a decision model questions about a state, all at once.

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
        if member not in {m["name"] for m in sdk.kinds.list("decision_backend")}:
            raise sdk.Failed(f"profile {name!r} uses the backend {prof['backend']!r}, which is not running", "unavailable",
                             retryable=True)
        state, questions = sdk.config.hide(state), sdk.config.hide(questions)   # no stored secret leaves for the model
        request = {"model": prof["model"], "state": state, "questions": questions, "provider": prof["provider"],
                   "base_url": prof["base_url"]}
        got = sdk.kinds.call("decision_backend", member, {"request": request})
        answers = got.get("answers") if isinstance(got, dict) else None
        if not isinstance(answers, dict):
            raise sdk.Failed(f"{prof['backend']} answered without answers", "unavailable")
        for qid, q in questions.items():
            problem = _wrong(answers.get(qid), q["type"])
            if problem:
                raise sdk.Failed(f"{prof['backend']}'s answer to {qid!r} {problem}", "unavailable")
        return {"answers": {qid: answers[qid] for qid in questions}, "usage": got.get("usage") or {},
                "model": str(got.get("model") or prof["model"]), "profile": name}

    # --- one question at a time: for scripts and plugins (the skill use-decision-models says how) -------------

    @capability("decision", label="ask a decision model yes or no")
    def noul(self, sdk, state, question: str, yes: str = "", no: str = "", profile: str = "") -> float:
        """The probability, from 0 to 1, that the answer to one yes-or-no question about a state is yes.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full, naming the state's parts in backticks ("Is `message` a complaint?").
            yes: What a yes means, when the question alone leaves it open (optional; give no too).
            no: What a no means.
            profile: The profile to use; "" for the default.
        """
        q = {"type": "noul", "instructions": question}
        if yes or no:
            q["criteria"] = {"true": yes or "yes", "false": no or "no"}
        return float(self.answer(sdk, state, {"q": q}, profile)["answers"]["q"]["noul"])

    @capability("decision", label="ask a decision model to choose")
    def choice(self, sdk, state, question: str, options, profile: str = "") -> dict:
        """Pick one of the options for a state.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full.
            options: {option: what it means} or [option, ...]; 2 to 255 of them.
            profile: The profile to use; "" for the default.

        Returns:
            {"choice": the option picked, "confidence": its probability, "probabilities": {option: p}}.
        """
        if isinstance(options, list):
            options = {str(o): str(o) for o in options}
        if not isinstance(options, dict) or not 2 <= len(options) <= 255:
            raise sdk.Failed("options are {option: what it means} or a list: 2 to 255 of them", "invalid_argument")
        got = self.answer(sdk, state, {"q": {"type": "choice", "instructions": question, "criteria": options}},
                          profile)["answers"]["q"]
        return {k: got.get(k) for k in ("choice", "confidence", "probabilities")}

    @capability("decision", label="ask a decision model to score")
    def score(self, sdk, state, question: str, levels: list, profile: str = "") -> dict:
        """Place a state on levels given, lowest first.

        Args:
            state: What the question is about, as answer() takes it.
            question: The question in full.
            levels: The levels, lowest first, each said in words (["not urgent", "today", "right now"]).
            profile: The profile to use; "" for the default.

        Returns:
            {"score", "confidence", "probabilities", "legend"} as the model gives them.
        """
        if not isinstance(levels, list) or len(levels) < 2:
            raise sdk.Failed("levels are a list of at least two, lowest first", "invalid_argument")
        got = self.answer(sdk, state, {"q": {"type": "score", "instructions": question,
                                             "criteria": [str(x) for x in levels]}}, profile)["answers"]["q"]
        return {k: got.get(k) for k in ("score", "confidence", "probabilities", "legend")}

    @capability("decision", label="list the decision model profiles")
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

    @capability("decision", label="list the decision models on offer")
    def models(self, sdk) -> list:
        """Every model every running backend can reach: [{"backend", "provider", "id", "label"}]; a backend whose
        listing fails is logged and skipped."""
        out, profiles = [], sdk.config.read("profiles")
        profiles = profiles if isinstance(profiles, dict) else {}
        for member in sdk.kinds.list("decision_backend"):
            if member["method"] != "models":
                continue
            servers = [{"provider": str(p.get("provider") or ""), "base_url": str(p.get("base_url") or "")}
                       for p in profiles.values() if isinstance(p, dict) and p.get("backend") == member["capability"]]
            try:
                rows = sdk.kinds.call("decision_backend", member["name"], {"servers": servers})
            except sdk.Failed as exc:
                sdk.log.warning(f"decision: {member['name']} failed: {exc}")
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
            raise sdk.Failed("no decision model is set up yet: add one on the Decision models page "
                             "(/decision/models)", "invalid_argument")
        p = profiles.get(name) if isinstance(profiles, dict) else None
        if not isinstance(p, dict) or not p.get("backend"):
            known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) and profiles else "none"
            raise sdk.Failed(f"no profile {name!r}; the profiles are: {known}", "invalid_argument")
        return name, {"backend": str(p["backend"]), "provider": str(p.get("provider") or ""),
                      "model": str(p.get("model") or ""), "base_url": str(p.get("base_url") or "")}

    # --- the page (pages/models, at /decision/models) ------------------------------------------

    @capability("decision", kind="page")
    def overview(self, sdk) -> dict:
        """What the page shows: {profiles: [{name, backend, provider, label, model, base_url, default}], providers:
        [{backend, provider, label, base_url, needs_key, key}]}; key says whether one is stored, never what it is."""
        providers = []
        for member in sdk.kinds.list("decision_backend"):
            if member["method"] != "providers":
                continue
            try:
                rows = sdk.kinds.call("decision_backend", member["name"]) or []
            except sdk.Failed as exc:
                sdk.log.warning(f"decision: {member['name']} failed: {exc}")
                continue
            providers += [{"backend": member["capability"], "provider": str(r.get("provider") or ""),
                           "label": str(r.get("label") or r.get("provider") or ""), "base_url": str(r.get("base_url") or ""),
                           "needs_key": bool(r.get("needs_key")), "key": bool(r.get("key"))}
                          for r in rows if isinstance(r, dict)]
        labels = {(p["backend"], p["provider"]): p["label"] for p in providers}
        profiles = [{"name": name, **p, "label": labels.get((p["backend"], p["provider"])) or p["provider"] or p["backend"]}
                    for name, p in self.profiles(sdk).items()]
        return {"profiles": profiles, "providers": providers}

    @capability("decision", kind="page")
    def catalog(self, sdk, backend: str, provider: str = "") -> list:
        """The models one server offers, for the page's model field: [{id, label}]; [] when it cannot say."""
        return [{"id": r["id"], "label": r["label"]} for r in self.models(sdk)
                if r["backend"] == backend and r["provider"] == (provider or backend)]

    @capability("decision", kind="page")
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

    @capability("decision", kind="page")
    def drop(self, sdk, name: str) -> dict:
        """Remove a profile (not the default one). The overview after."""
        profiles = dict(sdk.config.read("profiles") or {})
        if name not in profiles:
            raise sdk.Failed(f"no profile {name!r}", "not_found")
        if name == self._default(sdk):
            raise sdk.Failed(f"{name!r} is the default profile; make another one the default first", "illegal")
        del profiles[name]
        sdk.config.write("profiles", profiles)
        return self.overview(sdk)

    @capability("decision", kind="page")
    def choose(self, sdk, name: str) -> dict:
        """Make a profile the default. The overview after."""
        if name not in (sdk.config.read("profiles") or {}):
            raise sdk.Failed(f"no profile {name!r}", "not_found")
        sdk.config.write("default_profile", name)
        return self.overview(sdk)

    @capability("decision", kind="page")
    def key(self, sdk, backend: str, provider: str, key: str) -> dict:
        """Store a server's key through its backend. The person typed it on this page, so the backends'
        set_key policy, seeing the chain person, http, decision, lets it through unasked. The overview after."""
        member = f"{backend}.set_key"
        if member not in {m["name"] for m in sdk.kinds.list("decision_backend")}:
            raise sdk.Failed(f"the backend {backend!r} takes no keys", "not_found")
        sdk.kinds.call("decision_backend", member, {"provider": provider, "key": key})
        return self.overview(sdk)

    @capability("decision", kind="page")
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
