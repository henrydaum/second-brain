"""The bundled llm plugin: one door to every language model.

The router owns the *profiles* (a name -> which backend, which model, which
parameters) and the kind `llm_backend`; a backend plugin (the bundled `mock`,
an OpenAI or Anthropic plugin) is a member of that kind and talks to one
provider. Callers write `sdk.llm.chat(messages, tools)` and read a stream of
events; which provider answers is the person's settings, not the caller's code.
"""

from secondbrain import Plugin, capability

from .router import BadRequest, Relay, check_messages, check_tools, pick_profile

RETRIES = 2                                    # tries again after a retryable failure, this many times


class Llm(Plugin):
    name = "llm"
    description = "Routes chat requests to the language-model backend a profile names."
    settings = {
        "profiles": {
            "default": {"default": {"backend": "mock", "model": "mock-1", "params": {}}},
            "description": "Profiles by name: {backend: the backend plugin's capability, model: its model id, params: extra request parameters}.",
        },
        "default_profile": {
            "default": "default",
            "description": "The profile llm.chat uses when the caller names none.",
        },
    }
    kinds = {
        "llm_backend": {
            "description": (
                "Talks to one model provider. chat(request) is a generator: request is "
                "{model, messages, tools, params}; it yields {type: 'text', delta}, "
                "{type: 'tool_call', id, name, args} and finally {type: 'done', text, tool_calls, usage, model}. "
                "models() lists [{id, context}]."
            ),
            "methods": {"chat": ["request"], "models": []},
            "required": ["chat"],
            "meta": {"display_name": ""},
        },
    }

    # --- the capability ---------------------------------------------------------------------

    @capability("llm", label="ask a language model")
    def chat(self, sdk, messages: list, tools: list = [], profile: str = ""):
        """Send a conversation to the model a profile names; a stream of events.

        The stream yields {"type": "text", "delta": str} as text arrives,
        {"type": "tool_call", "id", "name", "args"} for each call the model
        makes, and last {"type": "done", "text", "tool_calls", "usage", "model"}
        with the whole reply. A failure the backend marks retryable is tried
        again twice, as long as nothing has been relayed yet.

        Args:
            messages: OpenAI-style messages, [{"role": "system"|"user"|"assistant"|"tool",
                "content": str, "tool_calls"?: [...], "tool_call_id"?: str}].
            tools: Tools the model may call, [{"name", "description", "parameters": JSON schema}].
            profile: Which profile to use; "" means the default_profile setting.

        Returns:
            A stream of event dicts, ending with the "done" event.
        """
        try:
            messages = check_messages(messages)
            tools = check_tools(tools)
            name, prof = pick_profile(self.settings.get("profiles"), profile, self.settings.get("default_profile", ""))
        except BadRequest as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        backend, member = prof["backend"], f"{prof['backend']}.chat"
        if member not in {m["name"] for m in sdk.kinds.list("llm_backend")}:
            raise sdk.Failed(f"profile {name!r} needs the backend {backend!r}, and no running plugin offers "
                             f"{member} as an llm_backend", "unavailable", retryable=True)
        request = {"model": prof["model"], "messages": messages, "tools": tools, "params": prof["params"]}
        attempt = 0
        while True:
            relay = Relay(prof["model"])
            try:
                for event in sdk.kinds.call("llm_backend", member, {"request": request}):
                    for out in relay.take(event):
                        yield out
                for out in relay.finish():
                    yield out
                return
            except BadRequest as exc:
                raise sdk.Failed(f"backend {backend!r} sent a bad event: {exc}", "failed") from None
            except sdk.Failed as exc:
                if not exc.retryable or relay.count or attempt >= RETRIES:
                    raise
                attempt += 1
                sdk.log.warning(f"llm: {member} failed ({exc.code}: {exc}); retry {attempt} of {RETRIES}")

    @capability("llm", label="list the models on offer")
    def models(self, sdk) -> list:
        """Every model every running backend can reach.

        Returns:
            A list of {"id", "context", ..., "backend"}: each backend's own entries,
            tagged with the backend's name. A backend whose listing fails is logged and skipped.
        """
        out = []
        for member in sdk.kinds.list("llm_backend"):
            if member["method"] != "models":
                continue
            try:
                rows = sdk.kinds.call("llm_backend", member["name"])
            except sdk.Failed as exc:
                sdk.log.warning(f"llm: {member['name']} failed: {exc}")
                continue
            for row in rows or []:
                if isinstance(row, dict):
                    out.append(dict(row, backend=member["capability"]))
        return out

    @capability("llm", label="list the model profiles")
    def profiles(self, sdk) -> dict:
        """The profiles the person has set up, and which one is the default.

        Returns:
            {name: {"backend", "model", "params", "default": bool}} — "default" is True
            on the profile llm.chat uses when none is named.
        """
        chosen = self.settings.get("default_profile", "")
        out = {}
        for name, p in (self.settings.get("profiles") or {}).items():
            if isinstance(p, dict):
                out[name] = {"backend": p.get("backend", ""), "model": p.get("model", ""),
                             "params": dict(p.get("params") or {}), "default": name == chosen}
        return out
