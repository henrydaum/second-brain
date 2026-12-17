"""The bundled llm plugin: one door to every language model.

The router owns the *profiles* (a name -> which backend, which model, which
parameters) and the kind `llm_backend`; a backend plugin (the bundled
openai_compat, anthropic or codex) is a member of that kind and talks to one
provider. Callers write `sdk.llm.chat(messages, tools)` and read a stream of
events; which provider answers is the person's settings, not the caller's code.

Every call that ends is counted in the database (ledger.py): llm.usage(conversation)
gives a conversation's tokens, llm.usage_report(days) every model's, and the Token
usage page (pages/usage, at /llm/usage) shows them. A call the provider refuses as
too long teaches how much its model reads (llm.context), kept there too.

The decision plugin's profiles and Models page are a twin of these (overview, catalog, save, drop, choose,
key): a change to one belongs in the other. sign_in has no twin there yet: no decision backend signs in.
"""

import re
import time

from kernel import Plugin, capability

from . import ledger
from .router import BadRequest, Relay, check_messages, check_tools, inline, pick_profile, wait_for

RETRIES = 2                                    # tries again after a retryable failure, this many times
LIMIT_SAID = (r"maximum context length is (\d+)", r">\s*(\d+)\s*maximum",           # how providers say their limit
              r"context (?:window|length|size|limit) (?:of|is) (\d+)")


PARAMS = ("temperature", "top_p", "max_output_tokens", "reasoning_effort", "stop", "context")   # kept in params itself
RESERVED = ("model", "messages", "tools", "stream", "api_key", "api_base", "base_url")  # set elsewhere, never in extra
EFFORTS = ("low", "medium", "high")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_param(sdk, name, value):
    """(name, value) after checking one parameter; sdk.Failed (invalid_argument) when it is wrong."""
    if not isinstance(name, str) or not name or not name.replace("_", "").replace("-", "").replace(".", "").isalnum():
        raise sdk.Failed(f"{name!r} is not a parameter name (letters, digits, _ - .)", "invalid_argument")
    if name in RESERVED:
        raise sdk.Failed(f"{name} is not a parameter: the profile and the backend set it", "invalid_argument")
    if name == "temperature" and not (_number(value) and 0 <= value <= 2):
        raise sdk.Failed("temperature is a number from 0 to 2", "invalid_argument")
    if name == "top_p" and not (_number(value) and 0 <= value <= 1):
        raise sdk.Failed("top_p is a number from 0 to 1", "invalid_argument")
    if name == "max_output_tokens" and not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
        raise sdk.Failed("max_output_tokens is a whole number above 0", "invalid_argument")
    if name == "context" and not (isinstance(value, int) and not isinstance(value, bool) and value >= 1000):
        raise sdk.Failed("context is a whole number of tokens, 1000 or more (200K is 200000)", "invalid_argument")
    if name == "reasoning_effort" and value not in EFFORTS:
        raise sdk.Failed("reasoning_effort is low, medium or high", "invalid_argument")
    if name == "stop" and not (isinstance(value, str) or (isinstance(value, list)
                                                          and all(isinstance(s, str) for s in value))):
        raise sdk.Failed("stop is a text or a list of texts", "invalid_argument")
    return name, value


def _put_param(params, name, value):
    """Put a checked parameter where it belongs: params itself, or params["extra"]."""
    if name in PARAMS:
        params[name] = value
    else:
        params.setdefault("extra", {})[name] = value


class Llm(Plugin):
    name = "llm"
    description = "Routes chat requests to the language-model backend a profile names, and counts their tokens."
    requires = ["db"]
    settings = {
        "profiles": {"type": "object", 
            "default": {},
            "description": ("Profiles by name: {backend: the backend plugin's capability (openai_compat, anthropic, codex), "
                            "provider: a preset of that backend (openai, deepseek, ollama...; optional), model: its model id, "
                            "base_url: a different server address (optional), params: {temperature, max_output_tokens, "
                            "reasoning_effort, top_p, stop, context (the most tokens the model reads: set it when the "
                            "model's own figure is unknown or too much), extra}}."),
        },
        "default_profile": {"type": "string",
            "default": "",
            "description": "The profile llm.chat uses when the caller names none; while it names no profile, the first one.",
        },
    }
    kinds = {
        "llm_backend": {
            "description": (
                "Talks to one model provider. chat(request) is a generator: request is "
                "{model, messages, tools, params, provider, base_url}; it yields {type: 'text', delta}, "
                "{type: 'reasoning', delta}, {type: 'tool_call', id, name, args} and finally "
                "{type: 'done', text, reasoning, tool_calls, usage, model, stop}; usage holds what the provider "
                "counted of input_tokens (all of it, cached included), cached_tokens, output_tokens (reasoning "
                "included) and cache_write_tokens, and llm counts them (a done with none is guessed at). A message may carry "
                "attachments: [{name, media_type, data (base64)}], files to show the model (images, PDFs, audio): put "
                "each where the provider takes it, or say in the text that it is not shown. Errors are sdk.Failed with code "
                "auth, rate_limited, context_limit, bad_request, unreachable, timeout or unavailable. "
                "models(servers) lists [{id, context, provider?}]; servers is [{provider, base_url}], the profiles' "
                "of this backend, so a local server is asked only when one uses it. providers() lists the providers it reaches "
                "[{provider, label, base_url, needs_key, takes_key?, signs_in?, key}] (takes_key: it can use a key it does "
                "not need; signs_in: it is reached by signing in to an account instead, and key says whether someone is; "
                "key: whether one is stored, never the key); set_key(provider, key) stores one, and sign_in(provider) "
                "signs in, asking the person what it needs, and answers who is signed in."
            ),
            "methods": {"chat": ["request"], "models": ["servers"], "providers": [], "set_key": ["provider", "key"],
                        "sign_in": ["provider"]},
            "required": ["chat"],
            "meta": {"display_name": ""},
        },
    }

    def on_load(self, sdk):
        self.blind = set()        # (backend, provider, model) that refused files: sent their paths only, until a restart
        self.uncounted = False    # a call's row could not be written: said once in the log, until one is again
        sdk.db.define(ledger.SCHEMA)

    def on_uninstall(self, sdk):
        sdk.db.define(ledger.DROP)

    # --- the capability ---------------------------------------------------------------------

    @capability("llm", label="ask a language model")
    def chat(self, sdk, messages: list, tools: list = [], profile: str = ""):
        """Send a conversation to the model a profile names; a stream of events.

        The stream yields {"type": "text", "delta": str} as text arrives,
        {"type": "reasoning", "delta": str} as the model's visible thinking arrives (if any),
        {"type": "tool_call", "id", "name", "args"} for each call the model
        makes, and last {"type": "done", "text", "reasoning", "tool_calls", "usage", "model", "stop"}
        with the whole reply. A failure the backend marks retryable is tried
        again twice, as long as nothing has been relayed yet.

        Args:
            messages: OpenAI-style messages, [{"role": "system"|"user"|"assistant"|"tool",
                "content": str, "tool_calls"?: [...], "tool_call_id"?: str, "attachments"?: [path]}].
                A user or tool message's attachments are shown to the model when they are images
                (png, jpg, gif, webp), PDFs or audio (wav, mp3), and the backend and model take them:
                read here, the newest 20 (10 MB in all; past 20 the oldest drop out ten at a time), and sent as files. One the model is not shown
                gets a note in the text saying so. A model that refuses a request with files is sent
                the request again without them, and gets none from then on, until a restart.
            tools: Tools the model may call, [{"name", "description", "parameters": JSON schema}].
            profile: Which profile to use; "" means the default one (_default).

        Returns:
            A stream of event dicts, ending with the "done" event.
        """
        try:
            messages = check_messages(messages)
            tools = check_tools(tools)
            name, prof = pick_profile(sdk.config.read("profiles"), profile, self._default(sdk))
        except BadRequest as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        backend, member = prof["backend"], f"{prof['backend']}.chat"
        if member not in {m["name"] for m in sdk.kinds.list("llm_backend")}:
            raise sdk.Failed(f"profile {name!r} needs the backend {backend!r}, and no running plugin offers "
                             f"{member} as an llm_backend", "unavailable", retryable=True)
        model = (backend, prof["provider"], prof["model"])
        counted = {"profile": name, "backend": backend, "provider": prof["provider"] or backend,
                   "conversation": str(sdk.context.get("conversation") or "")}
        sent = self._inline(sdk, messages, model not in self.blind)
        request = {"model": prof["model"], "messages": sent, "tools": tools, "params": prof["params"],
                   "provider": prof["provider"], "base_url": prof["base_url"]}
        attempt, trying_blind = 0, False
        while True:
            relay = Relay(prof["model"])
            try:
                for event in sdk.kinds.call("llm_backend", member, {"request": request}):
                    for out in relay.take(event):
                        if out["type"] == "done":            # counted first: a reader may stop at the done event
                            self._count(sdk, counted, out, messages, tools)
                        yield out
                for out in relay.finish():
                    self._count(sdk, counted, out, messages, tools)
                    yield out
                if trying_blind:
                    self.blind.add(model)
                return
            except BadRequest as exc:
                raise sdk.Failed(f"backend {backend!r} sent a bad event: {exc}", "failed") from None
            except sdk.Failed as exc:
                if exc.code == "bad_request" and not relay.count and not trying_blind \
                        and any(m.get("attachments") for m in sent):     # the model may take no files: once without
                    sdk.log.warning(f"llm: {prof['model']} refused a request with files ({exc}); trying it without")
                    trying_blind, request["messages"] = True, self._inline(sdk, messages, False)
                    continue
                if exc.code == "context_limit" and not relay.count:
                    self._learn(sdk, model, exc, messages, tools)
                if not exc.retryable or relay.count or attempt >= RETRIES:
                    raise
                attempt += 1
                pause = wait_for(str(exc)) if exc.code == "rate_limited" else 0
                sdk.log.warning(f"llm: {member} failed ({exc.code}: {exc}); retry {attempt} of {RETRIES}"
                                + (f" in {pause:g} s" if pause else ""))
                if pause:
                    time.sleep(pause)

    @capability("llm", label="ask a language model")
    def ask(self, sdk, prompt: str, system: str = "", profile: str = "") -> str:
        """One question, one answer: chat() without the stream, for a script or a plugin that wants text back.

        Args:
            prompt: What to ask, in full (the model sees nothing else but system).
            system: Instructions for how to answer (optional).
            profile: Which profile to use; "" means the default one.

        Returns:
            The reply's text.
        """
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        for event in self.chat(sdk, messages, [], profile):
            if event["type"] == "done":
                return event.get("text") or ""
        raise sdk.Failed("the model's reply ended without its last event", "failed")

    def _count(self, sdk, counted, done, messages, tools):
        """Write one finished call's tokens down; a database that fails is logged once, and the call goes on."""
        try:
            ledger.record(sdk, {**counted, "model": done.get("model") or "", **ledger.counts(done, messages, tools)})
            self.uncounted = False
        except sdk.Failed as exc:
            if not self.uncounted:
                sdk.log.warning(f"llm: could not count a call's tokens: {exc}")
            self.uncounted = True

    def _learn(self, sdk, model, exc, messages, tools):
        """The provider said the request is too long: its model reads at most the number its error gives, else a
        tenth less than what was sent. Kept in the database (the least figure wins), for llm.context."""
        said = next((int(m.group(1)) for pattern in LIMIT_SAID for m in [re.search(pattern, str(exc), re.I)] if m), 0)
        if said <= 1000 and any(m.get("attachments") for m in messages):
            return                                 # the guess leaves files out: it would teach far too little
        tokens = said if said > 1000 else int(ledger.guess(messages, tools) * 0.9)
        try:
            ledger.learned(sdk, model[0], model[1] or model[0], model[2], tokens)
            sdk.log.info(f"llm: {model[2]} reads at most about {ledger.limit(sdk, model[0], model[1] or model[0], model[2])} tokens")
        except sdk.Failed as exc2:
            sdk.log.warning(f"llm: could not keep what {model[2]} reads: {exc2}")

    # --- token use ----------------------------------------------------------------------------

    @capability("llm", label="read a conversation's token use")
    def usage(self, sdk, conversation: str = "") -> dict:
        """The tokens a conversation's model calls used, and how full its model was at the latest.

        Each call sends the conversation again, so the sums grow faster than the conversation does; context, the
        latest call's input and output, is about what the next call sends. Counts are the provider's own, or a
        guess (estimated) where it gave none; a call cut off before its end is not counted.

        Args:
            conversation: The conversation's id; "" for the one this call is tagged with.

        Returns:
            {"conversation", "calls", "input" (all of it, cached included), "cached" (the part read from the provider's cache),
            "output" (reasoning included), "cache_write" (input written to the cache, where the provider counts it),
            "estimated": True when a count in the sums was guessed, "context": the latest call's input and
            output, "limit": the most its model reads (0 when not known), "model" and "profile": the latest
            call's ("" when there was none)}.
        """
        conversation = conversation or str(sdk.context.get("conversation") or "")
        if not conversation:
            raise sdk.Failed("name a conversation: this call is tagged with none", "invalid_argument")
        out = ledger.conversation(sdk, conversation)
        limit = 0
        if out["profile"]:
            try:
                limit = self.context(sdk, out["profile"])["context"]
            except sdk.Failed:                                       # the profile is gone, or its backend
                pass
        return {**out, "limit": limit}

    @capability("llm", label="read every model's token use")
    def usage_report(self, sdk, days: int = 30) -> dict:
        """Every model call's tokens over the last days: in all, by model, and by day.

        Args:
            days: How many days back, counted from now; 0 for all of them.

        Returns:
            {"days", "total": {calls, input, cached, output, cache_write, estimated}, "models": [{model, backend,
            provider, last (its latest call, seconds since 1970), and the same sums}], most tokens first,
            "by_day": [{day ("2026-12-05", local), and the same sums}], newest first}. The counts mean what
            llm.usage's do.
        """
        if not isinstance(days, int) or isinstance(days, bool) or days < 0:
            raise sdk.Failed("days is a whole number, 0 or more", "invalid_argument")
        return ledger.report(sdk, days)

    def _inline(self, sdk, messages, shown):
        """The messages with their attachments read in (router.inline), or noted as not shown."""
        def size_of(path):
            try:
                st = sdk.fs.stat(path)
            except sdk.Failed:
                return None
            return st["size"] if st["is_file"] else None

        def read(path):
            try:
                return sdk.fs.read_bytes(path)
            except sdk.Failed:
                return None
        return inline(messages, size_of, read, shown)

    @capability("llm", label="list the models on offer")
    def models(self, sdk) -> list:
        """Every model every running backend can reach.

        Returns:
            A list of {"backend", "provider", "id", "context", ...}: each backend's own entries
            (a label too, when it gives one), tagged with the backend's name; provider is the
            backend's preset, or the backend's name when it has none. A backend whose listing
            fails is logged and skipped.
        """
        out, profiles = [], sdk.config.read("profiles")
        profiles = profiles if isinstance(profiles, dict) else {}
        for member in sdk.kinds.list("llm_backend"):
            if member["method"] != "models":
                continue
            servers = [{"provider": str(p.get("provider") or ""), "base_url": str(p.get("base_url") or "")}
                       for p in profiles.values() if isinstance(p, dict) and p.get("backend") == member["capability"]]
            try:
                rows = sdk.kinds.call("llm_backend", member["name"], {"servers": servers})
            except sdk.Failed as exc:
                sdk.log.warning(f"llm: {member['name']} failed: {exc}")
                continue
            for row in rows or []:
                if isinstance(row, dict):
                    out.append(dict(row, backend=member["capability"],
                                    provider=str(row.get("provider") or member["capability"]),
                                    id=str(row.get("id", "")), context=row.get("context") or 0))
        return out

    @capability("llm", label="find how much a model reads")
    def context(self, sdk, profile: str = "") -> dict:
        """The most tokens a profile's model reads at once: the profile's own "context" parameter when the
        person set one (it always wins), else what its backend lists for the model; and less, when a call the
        provider refused as too long taught less (kept from then on).

        Args:
            profile: The profile's name; "" for the default.

        Returns:
            {"profile": its name, "model": its model, "context": the tokens, 0 when not known, "source": "profile",
            "model", "learned" or ""}.
        """
        try:
            name, prof = pick_profile(sdk.config.read("profiles"), profile, self._default(sdk))
        except BadRequest as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        want = prof["provider"] or prof["backend"]
        found = {"profile": name, "model": prof["model"], "context": 0, "source": ""}
        if isinstance(prof["params"].get("context"), int) and prof["params"]["context"] > 0:
            found.update(context=prof["params"]["context"], source="profile")
        else:
            rows = [r for r in self.models(sdk) if r["backend"] == prof["backend"] and r["id"] == prof["model"]]
            for r in sorted(rows, key=lambda r: r["provider"] != want):     # the profile's own provider first
                try:
                    if int(r.get("context") or 0) > 0:
                        found.update(context=int(r["context"]), source="model")
                        break
                except (TypeError, ValueError):
                    continue
        try:
            taught = ledger.limit(sdk, prof["backend"], want, prof["model"])
        except sdk.Failed:
            taught = 0
        if taught and found["source"] != "profile" and (not found["context"] or taught < found["context"]):
            found.update(context=taught, source="learned")
        return found

    @capability("llm", label="list the model profiles")
    def profiles(self, sdk) -> dict:
        """The profiles the person has set up, and which one is the default.

        Returns:
            {name: {"backend", "provider", "model", "base_url", "params", "default": bool}} — provider
            and base_url are "" when the profile gives none; "default" is True on the profile llm.chat
            uses when none is named.
        """
        chosen = self._default(sdk)
        out = {}
        for name, p in (sdk.config.read("profiles") or {}).items():
            if isinstance(p, dict):
                out[name] = {"backend": p.get("backend", ""), "provider": str(p.get("provider") or ""),
                             "model": p.get("model", ""), "base_url": str(p.get("base_url") or ""),
                             "params": dict(p.get("params") or {}), "default": name == chosen}
        return out

    @staticmethod
    def _default(sdk) -> str:
        """The default profile's name: the one the default_profile setting names, or while it names none (nothing
        is set up yet, or that one was removed elsewhere) the first profile; "" when there is none."""
        profiles = sdk.config.read("profiles") or {}
        if not isinstance(profiles, dict):
            return ""
        chosen = sdk.config.read("default_profile") or ""
        return chosen if chosen in profiles else next(iter(profiles), "")

    @capability("llm", label="choose the default model profile")
    def use(self, sdk, profile: str) -> dict:
        """Make a profile the default one llm.chat uses.

        Args:
            profile: The name of a profile in the profiles setting.

        Returns:
            The profiles, as profiles() gives them, with this one marked default.
        """
        profiles = sdk.config.read("profiles") or {}
        if not isinstance(profile, str) or profile not in profiles:
            known = ", ".join(sorted(profiles)) or "none"
            raise sdk.Failed(f"no profile {profile!r}; the profiles are: {known}", "invalid_argument")
        sdk.config.write("default_profile", profile)
        return self.profiles(sdk)


    # --- changing the profiles (the llm plugin's own settings: free) ----------------------------

    @capability("llm", label="add a model profile")
    def add_profile(self, sdk, name: str, backend: str, provider: str = "", model: str = "", base_url: str = "",
                    params: dict = None, replace: bool = False) -> dict:
        """Add a profile (or replace one, when replace is True).

        Args:
            name: The profile's name: up to 64 printable characters.
            backend: The backend plugin's capability: openai_compat, anthropic...
            provider: A preset of that backend (openai, deepseek, ollama...); "" when it has none.
            model: The model id the provider knows it by.
            base_url: A different server address; "" for the provider's own.
            params: {temperature, max_output_tokens, reasoning_effort, top_p, stop, context, extra}; None for none.
            replace: Overwrite a profile of the same name instead of failing.

        Returns:
            The profiles, as profiles() gives them.
        """
        name = name.strip() if isinstance(name, str) else name
        if not isinstance(name, str) or not name or len(name) > 64 or not name.isprintable():
            raise sdk.Failed("a profile name is 1 to 64 printable characters", "invalid_argument")
        for field, value in (("backend", backend), ("model", model)):
            if not isinstance(value, str) or not value.strip():
                raise sdk.Failed(f"the profile needs a {field}", "invalid_argument")
        for field, value in (("provider", provider), ("base_url", base_url)):
            if not isinstance(value, str):
                raise sdk.Failed(f"{field} must be text", "invalid_argument")
        if base_url and not base_url.startswith(("http://", "https://")):
            raise sdk.Failed("base_url must start with http:// or https://", "invalid_argument")
        if params is not None and not isinstance(params, dict):
            raise sdk.Failed("params must be a dict", "invalid_argument")
        clean = {}
        for key, value in (params or {}).items():
            if key == "extra":
                if not isinstance(value, dict):
                    raise sdk.Failed("params.extra must be a dict", "invalid_argument")
                for k, v in value.items():
                    _put_param(clean, *_check_param(sdk, k, v))
            else:
                _put_param(clean, *_check_param(sdk, key, value))
        profiles = dict(sdk.config.read("profiles") or {})
        if name in profiles and not replace:
            raise sdk.Failed(f"there is already a profile called {name!r}", "invalid_argument")
        entry = {"backend": backend.strip(), "model": model.strip(), "params": clean}
        if provider.strip():
            entry["provider"] = provider.strip()
        if base_url.strip():
            entry["base_url"] = base_url.strip().rstrip("/")
        profiles[name] = entry
        sdk.config.write("profiles", profiles)
        return self.profiles(sdk)

    @capability("llm", label="remove a model profile")
    def remove_profile(self, sdk, name: str) -> dict:
        """Remove a profile. The default one can't be removed: choose another default first.

        Args:
            name: The profile's name.

        Returns:
            The profiles left, as profiles() gives them.
        """
        profiles = dict(sdk.config.read("profiles") or {})
        if not isinstance(name, str) or name not in profiles:
            known = ", ".join(profiles) or "none"
            raise sdk.Failed(f"no profile {name!r}; the profiles are: {known}", "not_found")
        if name == self._default(sdk):
            raise sdk.Failed(f"{name!r} is the default profile; make another one the default first", "illegal")
        del profiles[name]
        sdk.config.write("profiles", profiles)
        return self.profiles(sdk)

    @capability("llm", label="change a model profile's parameter")
    def set_param(self, sdk, profile: str, name: str, value=None) -> dict:
        """Set one parameter of a profile, or remove it.

        temperature, top_p, max_output_tokens, reasoning_effort, stop and context are checked and kept
        in params; any other name goes to params.extra, which is sent to the provider as is. context
        is never sent: it is the most tokens the model reads, for whoever must keep under it.

        Args:
            profile: The profile's name; "" for the default profile.
            name: The parameter: temperature, top_p, max_output_tokens, reasoning_effort, stop, context, or
                another name the provider takes.
            value: Its value; None removes the parameter.

        Returns:
            The profile after the change: {"backend", "provider", "model", "base_url", "params", "default"}.
        """
        profiles = dict(sdk.config.read("profiles") or {})
        profile = profile or self._default(sdk)
        if not isinstance(profile, str) or not isinstance(profiles.get(profile), dict):
            known = ", ".join(profiles) or "none"
            raise sdk.Failed(f"no profile {profile!r}; the profiles are: {known}", "not_found")
        entry = dict(profiles[profile])
        params = dict(entry.get("params") or {})
        params["extra"] = dict(params.get("extra") or {})
        if value is None:
            if not isinstance(name, str) or not name:
                raise sdk.Failed("say which parameter", "invalid_argument")
            if name in PARAMS:
                params.pop(name, None)
            else:
                params["extra"].pop(name, None)
        else:
            _put_param(params, *_check_param(sdk, name, value))
        if not params["extra"]:
            del params["extra"]
        entry["params"] = params
        profiles[profile] = entry
        sdk.config.write("profiles", profiles)
        return self.profiles(sdk)[profile]

    # --- the Models page (pages/models, at /llm/models) ------------------------------------------

    @capability("llm", kind="page")
    def overview(self, sdk) -> dict:
        """What the Models page shows: {profiles: [{name, backend, provider, label, model, base_url, params, default}],
        providers: [{backend, provider, label, base_url, needs_key, takes_key, signs_in, key}]}: label is the provider's
        name as people read it; takes_key says a key can be stored (always, when one is needed); signs_in that the
        provider is signed in to instead; key says whether a key is stored, or someone signed in (never the key)."""
        providers = []
        for member in sdk.kinds.list("llm_backend"):
            if member["method"] != "providers":
                continue
            try:
                rows = sdk.kinds.call("llm_backend", member["name"]) or []
            except sdk.Failed as exc:
                sdk.log.warning(f"llm: {member['name']} failed: {exc}")
                continue
            providers += [{"backend": member["capability"], "provider": str(r.get("provider") or ""),
                           "label": str(r.get("label") or r.get("provider") or ""), "base_url": str(r.get("base_url") or ""),
                           "needs_key": bool(r.get("needs_key")),
                           "takes_key": bool(r.get("needs_key") or r.get("takes_key")), "signs_in": bool(r.get("signs_in")),
                           "key": bool(r.get("key"))}
                          for r in rows if isinstance(r, dict)]
        labels = {(p["backend"], p["provider"]): p["label"] for p in providers}
        profiles = [{"name": name, **p, "label": labels.get((p["backend"], p["provider"] or p["backend"]))
                     or labels.get((p["backend"], p["provider"])) or p["provider"] or p["backend"]}
                    for name, p in self.profiles(sdk).items()]
        return {"profiles": profiles, "providers": providers}

    @capability("llm", kind="page")
    def catalog(self, sdk, backend: str, provider: str = "") -> list:
        """The models one provider offers, for the page's model field: [{id, label}]; [] when it cannot say."""
        try:
            rows = self.models(sdk)
        except sdk.Failed:
            return []
        want = provider or backend
        return [{"id": r["id"], "label": str(r.get("label") or "")} for r in rows
                if r["backend"] == backend and r["provider"] == want]

    @capability("llm", kind="page")
    def save(self, sdk, name: str, backend: str, provider: str, model: str, base_url: str = "",
             params: dict | None = None, was: str = "", default: bool = False) -> dict:
        """Add a profile, or change one (was: its name before; a new name renames it); default makes it the
        default. The overview after."""
        name = name.strip() if isinstance(name, str) else name
        renamed = bool(was) and was != name
        if renamed and name in self.profiles(sdk):
            raise sdk.Failed(f"there is already a profile called {name!r}", "invalid_argument")
        was_default = bool(was) and self._default(sdk) == was
        self.add_profile(sdk, name, backend, provider, model, base_url, params, replace=bool(was) and not renamed)
        if default or (renamed and was_default):
            self.use(sdk, name)
        if renamed:
            self.remove_profile(sdk, was)
        return self.overview(sdk)

    @capability("llm", kind="page")
    def drop(self, sdk, name: str) -> dict:
        """Remove a profile (not the default one). The overview after."""
        self.remove_profile(sdk, name)
        return self.overview(sdk)

    @capability("llm", kind="page")
    def choose(self, sdk, name: str) -> dict:
        """Make a profile the default. The overview after."""
        self.use(sdk, name)
        return self.overview(sdk)

    @capability("llm", kind="page")
    def tokens(self, sdk, days: int = 30) -> dict:
        """What the Token usage page (pages/usage, at /llm/usage) shows: llm.usage_report."""
        return self.usage_report(sdk, days)

    @capability("llm", kind="page")
    def key(self, sdk, backend: str, provider: str, key: str) -> dict:
        """Store a provider's API key through its backend. The person typed it on this page, so the backends'
        set_key policy, seeing the chain person, http, llm, lets it through unasked. The overview after."""
        member = f"{backend}.set_key"
        if member not in {m["name"] for m in sdk.kinds.list("llm_backend")}:
            raise sdk.Failed(f"the backend {backend!r} takes no keys", "not_found")
        sdk.kinds.call("llm_backend", member, {"provider": provider, "key": key})
        return self.overview(sdk)

    @capability("llm", kind="page")
    def sign_in(self, sdk, backend: str, provider: str) -> dict:
        """Sign in to a provider that is signed in to instead of keyed (providers' signs_in), through its backend:
        it asks the person what it needs (a code to type, say) and waits for them. The overview after, with
        "said": the backend's words about who is signed in."""
        member = f"{backend}.sign_in"
        if member not in {m["name"] for m in sdk.kinds.list("llm_backend")}:
            raise sdk.Failed(f"the backend {backend!r} has no sign-in", "not_found")
        said = sdk.kinds.call("llm_backend", member, {"provider": provider})
        return {**self.overview(sdk), "said": str(said or "")}
