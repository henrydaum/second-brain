"""The bundled llm plugin: one door to every language model.

The router owns the kind `llm_backend`; a backend plugin (the bundled openai_compat, anthropic or codex) is a member
of it and talks to one provider. Callers write `sdk.llm.chat(messages, tools)` and read a stream of events; which
provider answers is the person's settings, not the caller's code. The profiles (a name -> which backend, which
model, which parameters) are the models plugin's, as every kind of model's are: llm is its kind "llm" (a member of
model_kind: its Try it, its parameters' checks, how the Models page shows it, at /models?kind=llm), and a backend's
providers, models, keys and sign-in are members of models' kind model_backend.

Every call that ends is counted in the database (ledger.py): llm.usage(conversation)
gives a conversation's tokens, llm.usage_report(days) every model's, and the Token
usage page (pages/usage, at /llm/usage) shows them. A call the provider refuses as
too long teaches how much its model reads (llm.context), kept there too.
"""

import re
import time

from kernel import Plugin, capability

from . import ledger
from .router import BadRequest, Relay, check_messages, check_tools, inline, wait_for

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
    requires = ["db", "models"]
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
                "auth, rate_limited, context_limit, bad_request, unreachable, timeout or unavailable. Its providers, "
                "models, keys and sign-in are members of the kind model_backend (the models plugin's), with "
                "model_kind=\"llm\"."
            ),
            "methods": {"chat": ["request"]},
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
            profile: Which profile to use; "" means the default one.

        Returns:
            A stream of event dicts, ending with the "done" event.
        """
        try:
            messages = check_messages(messages)
            tools = check_tools(tools)
        except BadRequest as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        prof = sdk.models.pick("llm", profile)
        name = prof["name"]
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
        prof = sdk.models.pick("llm", profile)
        name, want = prof["name"], prof["provider"] or prof["backend"]
        found = {"profile": name, "model": prof["model"], "context": 0, "source": ""}
        if isinstance(prof["params"].get("context"), int) and prof["params"]["context"] > 0:
            found.update(context=prof["params"]["context"], source="profile")
        else:
            rows = [r for r in sdk.models.models("llm") if r["backend"] == prof["backend"] and r["id"] == prof["model"]]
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

    # --- the kind of model "llm", on the Models page (the models plugin's, at /models?kind=llm) ---------------

    @capability("llm", kind="model_kind", label="try a language model", title="Language models",
                about="The models the agent can use, and the keys that reach them. Each chat picks one; new chats start on the default.",
                empty="Add one to start chatting.", order=10,
                params=[{"name": "temperature", "label": "Temperature", "type": "number", "min": 0, "max": 2, "step": 0.1,
                         "hint": "0 to 2; empty for the model's own"},
                        {"name": "reasoning_effort", "label": "Reasoning effort", "type": "choice",
                         "options": [{"value": "low", "label": "Low"}, {"value": "medium", "label": "Medium"},
                                     {"value": "high", "label": "High"}]},
                        {"name": "context", "label": "Maximum context size", "type": "integer", "min": 1000, "step": 1000,
                         "hint": ("In tokens. Empty: the model's own, up to 200,000. Chats are summarized as they near "
                                  "it, so less costs less.")}])
    def sample(self, sdk, profile: str) -> dict:
        """Ask a profile's model to say hello, for the page's Try it: {model, said}."""
        for event in self.chat(sdk, [{"role": "user", "content": "Say hello in five words or fewer."}], [], profile):
            if event["type"] == "done":
                return {"model": event.get("model") or "", "said": f"\"{(event.get('text') or '').strip()}\""}
        raise sdk.Failed("the model's reply ended without its last event", "failed")

    @capability("llm", kind="model_kind")
    def check(self, sdk, params: dict) -> dict:
        """A profile's parameters as they are kept: temperature, top_p, max_output_tokens, reasoning_effort, stop and
        context checked in params, any other name (or one in extra) in params.extra; a value None removes it."""
        clean = {}
        for key, value in params.items():
            if key == "extra":
                if not isinstance(value, dict):
                    raise sdk.Failed("params.extra must be a dict", "invalid_argument")
                for k, v in value.items():
                    if v is not None:
                        _put_param(clean, *_check_param(sdk, k, v))
            elif value is not None:
                _put_param(clean, *_check_param(sdk, key, value))
        for key, value in params.items():                 # then the ones set to None go
            if value is None:
                clean.pop(key, None)
                clean.get("extra", {}).pop(key, None)
        if clean.get("extra") == {}:
            del clean["extra"]
        return clean

    # --- the Token usage page (pages/usage, at /llm/usage) ---------------------------------------

    @capability("llm", kind="page")
    def tokens(self, sdk, days: int = 30) -> dict:
        """What the Token usage page (pages/usage, at /llm/usage) shows: llm.usage_report."""
        return self.usage_report(sdk, days)
