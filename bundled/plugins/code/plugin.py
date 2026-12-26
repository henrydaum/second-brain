"""Run Python against the SDK: the model's most general tool.

The model writes a few lines of Python; they run as a script in a fresh process, with `sdk` in
scope, so the code can read files, call any capability, loop, count and compare. What it prints
comes back, and so does the value of its last line. A dict called `state` survives from one run
to the next within a conversation (JSON values only), which is how work carries over.

Everything the code does through the SDK is judged call by call, as part of the turn that ran it;
a library the kernel can't see into asks the person first. The code itself never runs inside
Second Brain: scripts always get their own process.
"""

from threading import Lock

from kernel import Plugin, capability

import re

from .wrap import HEADER_LINES, script_for

STATE_FOLDER = ".secondbrain/code"       # in the workspace: one JSON file of state per conversation
MAX_PRINTED = 20_000                     # characters of printed output handed back


class Code(Plugin):
    name = "code"
    description = "Runs Python written by the model against the SDK, with print captured and state kept."
    settings = {
        "timeout": {"type": "integer", "default": 120, "description": "Seconds one run may take (the longest the kernel allows is 3600)."},
    }

    def on_load(self, sdk):
        self.lock = Lock()
        self.states = {}                 # conversation -> the state dict, as the last run left it

    @capability("code", kind="tool", label="run Python code")
    def run_python(self, sdk, code: str, timeout: int = 0) -> str:
        """Run Python code with the Second Brain SDK and return what it printed and its last value.

        The code runs as a script in its own process. `sdk` is in scope (for example
        sdk.fs.read("notes.md"), sdk.kinds.call("tool", "tools.search_files", {"pattern": "TODO"})).
        Files, folders and commands are reached through sdk only: sdk.fs.read(path) for text,
        sdk.fs.read_bytes(path), sdk.fs.write(path, text), sdk.proc.run([...]). open(), os, pathlib and
        subprocess are refused; for ordinary Python that needs them, run python3 with run_command.
        `print` output comes back as it is. The value of the last line, if it is an expression, comes
        back after it as "[result: ...]". Each run starts afresh: variables, functions and classes are gone, and only
        a dict called `state` holds JSON values from one run to the next in this conversation. Imports outside the standard library ask the person first. A saved script
        in the workspace's scripts folder runs with sdk.scripts.run("count.py", path="notes.md").

        Args:
            code: The Python to run. Top-level statements; no need to define a function.
            timeout: Seconds it may take; 0 uses the plugin's setting. A run stopped for taking longer gives
                back only the end of what it printed, so try slow work on a small part first.
        """
        conversation = sdk.context.get("conversation", "")
        state = self._state(sdk, conversation)
        limit = int(timeout) if timeout else int(sdk.config.read("timeout"))
        try:
            text = script_for(code, limit)
        except SyntaxError as e:
            raise sdk.Failed(f"the code does not parse: line {e.lineno}: {e.msg}", "invalid_argument") from None
        try:
            ran = sdk.scripts.run_code(text, state=state)
        except sdk.Failed as e:                  # point at the model's own line numbers, not the script's
            text = re.sub(r"\S*code\.py:(\d+)", lambda m: f"line {max(1, int(m.group(1)) - HEADER_LINES)}", str(e))
            text = re.sub(r"'script:code\w*' was refused by the validator: ", "refused: ", text)
            raise sdk.Failed(text, e.code, e.retryable) from None
        printed, out = ran["printed"], ran["value"]
        if not isinstance(out, dict) or "state" not in out:        # the code said 'return x' itself: that is its result
            out = {"result": out, "state": state}
        if len(printed) > MAX_PRINTED:
            printed = printed[:MAX_PRINTED // 2] + "\n... (cut) ...\n" + printed[-MAX_PRINTED // 2:]
        self._keep(sdk, conversation, out.get("state") or {})
        lines = [printed.rstrip("\n")] if printed.strip() else []        # plain text: a model reads JSON's escaped
        if out.get("result") is not None:                                # newlines and quotes badly
            lines.append(f"[result: {out['result']!r}]")
        if out.get("state"):
            lines.append(f"[state keys: {', '.join(sorted(out['state']))}]")
        return "\n".join(lines) or "[no output]"

    def _state(self, sdk, conversation):
        with self.lock:
            if conversation in self.states:
                return dict(self.states[conversation])
        path = self._state_path(sdk, conversation)
        try:
            import json
            loaded = json.loads(sdk.fs.read(path))
        except (sdk.Failed, ValueError):
            loaded = {}
        with self.lock:
            self.states[conversation] = loaded
        return dict(loaded)

    def _keep(self, sdk, conversation, state):
        import json
        with self.lock:
            self.states[conversation] = state
        if conversation:
            sdk.fs.write(self._state_path(sdk, conversation), json.dumps(state))

    @staticmethod
    def _state_path(sdk, conversation):
        return f"{sdk.paths.get('workspace')}/{STATE_FOLDER}/{conversation or 'none'}.json"
