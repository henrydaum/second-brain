"""The bundled mock backend: a pretend language model that behaves a little like a real one.

It is a member of the kind `llm_backend` (defined by the llm plugin). What it answers is read from
the person's last message (see script.py for the full list):

    "say <text>"                 the text, streamed word by word
    "use <tool> [args {json}]"   a call to that tool
    "list the files in 'docs'"   a call to the offered tool that "list" names, with path "docs"
    "read 'a.txt' then search for 'x'"    a plan: one call, then after its result another, then an answer
    "list 'a' and read 'b.txt'"  two calls in one batch
    "fail rate_limit" / "fail auth" / "fail context"   that error, once
    anything else                "mock: <the text>"

A summary request (a system message that starts "Summarize") gets at most 160 characters.

Models: mock-small (8000 tokens), mock-large (200000) and mock-thinker (32000; it streams a few
reasoning lines first). Usage is characters / 4; cached_tokens is the longest prefix this request
shares with an earlier one, so a prompt whose start stays the same shows up as cached.
Nothing here reaches the network.
"""

from threading import Lock

from kernel import Plugin, capability

from .script import MODELS, MockFailure, reply

REMEMBERED = 64                                # earlier requests kept for cached_tokens


class Mock(Plugin):
    name = "mock"
    description = "A pretend model for tests: scripted replies, tool calls and errors, no network."

    def on_load(self, sdk):
        self._lock = Lock()
        self._seen = []                        # earlier requests' prompt texts, newest last
        self._failed = set()                   # requests whose asked-for error was already raised

    @capability("mock", kind="llm_backend", display_name="Mock", label="answer with a scripted reply")
    def chat(self, sdk, request: dict):
        """Answer one chat request the way the person's last message asks; a stream of events.

        Args:
            request: {"model", "messages", "tools", "params"} as the llm router sends it.

        Returns:
            A stream of {"type": "reasoning"|"text"|"tool_call"|"done", ...} events.

        Raises:
            Failed: "rate_limited" (retryable), "auth" or "context_limit" when the message asks
                for it (once per request), and "context_limit" when the messages are longer than
                the model's context.
        """
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise sdk.Failed("request must be {model, messages, tools, params}", "invalid_argument")
        with self._lock:
            seen = list(self._seen)            # reply() appends this request's prompt to the copy
        events = reply(request, seen=seen, failed=self._failed)
        try:
            first = next(events)               # errors are raised before anything is streamed
        except MockFailure as exc:
            raise sdk.Failed(str(exc), exc.code, retryable=exc.retryable) from None
        with self._lock:
            self._seen = (self._seen + seen[-1:])[-REMEMBERED:]
        yield first
        yield from events

    @capability("mock", kind="llm_backend", label="list the mock's models")
    def models(self, sdk) -> list:
        """The models this backend pretends to reach.

        Returns:
            [{"id", "context"}] for mock-small, mock-large and mock-thinker.
        """
        return [{"id": m["id"], "context": m["context"]} for m in MODELS]
