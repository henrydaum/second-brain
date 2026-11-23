"""The bundled mock backend: a pretend language model with scripted replies.

It is a member of the kind `llm_backend` (defined by the llm plugin). What it
answers is read from the last user message:

    "use <tool>"               a tool call for that tool, its args from "args {json}" if present
    "say <text>"               the text, streamed word by word with a short pause
    anything else              "mock: <the last user text>"

The agent's tests run on it; nothing here reaches the network.
"""

from secondbrain import Plugin, capability

from .script import reply

MODELS = [{"id": "mock-1", "context": 8000}]


class Mock(Plugin):
    name = "mock"
    description = "A pretend model for tests: scripted replies, no network."

    @capability("mock", kind="llm_backend", display_name="Mock", label="answer with a scripted reply")
    def chat(self, sdk, request: dict):
        """Answer one chat request with a scripted reply; a stream of events.

        Args:
            request: {"model", "messages", "tools", "params"} as the llm router sends it.

        Returns:
            A stream of {"type": "text"|"tool_call"|"done", ...} events.
        """
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise sdk.Failed("request must be {model, messages, tools, params}", "invalid_argument")
        yield from reply(request)

    @capability("mock", kind="llm_backend", label="list the mock's models")
    def models(self, sdk) -> list:
        """The models this backend pretends to reach.

        Returns:
            [{"id": "mock-1", "context": 8000}].
        """
        return [dict(m) for m in MODELS]
