"""The prompt: what the agent tells the model before the transcript, in two parts.

build(conversation) answers {"system", "context"}:

  system   The stable part, sent as the system message at every step. The static text
           (system.md, or the system_text setting when it is not empty), the workspace and the
           platform, every tool member's prompt keyword, and every prompt member with
           where="system". The same inputs give byte-identical text - no dates, no counters -
           so a provider's prompt cache keeps hitting.
  context  The facts that change: prompt members with where="context", then today's date,
           the approval mode and the conversation's title. The agent appends it to the
           conversation as a ContextNoted node only when it differs from the last one, so the
           history before it never changes.

Kind defined here:
  prompt   def p(self, sdk, conversation) -> str: a piece of the prompt, or "" / None for
           nothing. meta: where ("system", the default, or "context"), order (default 500;
           lower comes first, then by name). A member that raises is logged and skipped.
"""

import datetime
import posixpath

from kernel import Plugin, capability

WHERE = ("system", "context")
PLATFORMS = {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}
SHELLS = {"win32": "cmd.exe"}        # what a run_command shell line runs in; /bin/sh everywhere else
FALLBACK = "You are Second Brain, a careful assistant working in the person's workspace."


class Prompt(Plugin):
    name = "prompt"
    description = "Builds the agent's prompt: a stable system text and a short note of the facts that change."
    requires = ["conversations"]
    settings = {
        "system_text": {"type": "string", "default": "",
                        "description": "Text to use instead of the bundled system.md at the top of the system "
                                       "prompt. Empty: use system.md."},
    }
    kinds = {
        "prompt": {
            "description": "Adds to the agent's prompt: def p(self, sdk, conversation) returns a string, or "
                           "'' / None for nothing. meta where='system' (stable text: keep it byte-identical "
                           "from call to call, or the model's prompt cache misses) or where='context' (facts "
                           "that change, sent as a short note only when they change); order (lower first, "
                           "then by name). A member that raises is logged and skipped.",
            "params": ["conversation"],
            "meta": {"where": "system", "order": 500},
        },
    }

    @capability("prompt", label="build the prompt for a conversation")
    def build(self, sdk, conversation: str) -> dict:
        """The system text and the context note for a conversation's next model call.

        Args:
            conversation: The conversation the model is about to answer in.

        Returns:
            {"system": the stable text, the same for the same inputs; "context": the facts that
            change, as short lines ("" when there are none)}.
        """
        members = self._members(sdk)
        system = [self._static(sdk), self._place(sdk)]
        system += tool_prompts(sdk.kinds.list("tool"))
        system += self._texts(sdk, members["system"], conversation)
        context = self._texts(sdk, members["context"], conversation)
        context += self._facts(sdk, conversation)
        return {"system": "\n\n".join(t for t in system if t),
                "context": "\n".join(t for t in context if t)}

    # --- the parts ---------------------------------------------------------------------------

    def _static(self, sdk):
        """The system_text setting when it is set, else system.md (a fallback line if it cannot be read)."""
        text = str(self.settings.get("system_text") or "").strip()
        if text:
            return text
        try:
            return sdk.fs.read(posixpath.join(sdk.paths.get("bundled"), "plugins", "prompt", "system.md")).strip()
        except sdk.Failed as exc:
            sdk.log.warning(f"prompt: could not read system.md: {exc}")
            return FALLBACK

    def _place(self, sdk):
        """Where the agent works: the workspace, its plugins and scripts folders, the guides, the platform."""
        workspace = sdk.paths.get("workspace")
        platform = sdk.paths.get("platform")
        docs = posixpath.join(posixpath.dirname(sdk.paths.get("bundled").replace("\\", "/")), "docs")   # Windows: "\" paths
        return "\n".join([
            f"Workspace: {workspace}",
            f"Plugins you write go in {sdk.paths.get('plugins')}; scripts in {sdk.paths.get('scripts')}.",
            f"Guides: {posixpath.join(docs, 'AGENT_GUIDE.md')} (start here) and {posixpath.join(docs, 'SDK.md')} "
            "(every sdk call).",
            f"Platform: {PLATFORMS.get(platform, platform)}; a run_command string runs in "
            f"{SHELLS.get(platform, '/bin/sh')}, so write its commands for that shell.",
        ])

    def _members(self, sdk):
        """The prompt members, split by where and sorted by order, then name."""
        out = {"system": [], "context": []}
        for m in sdk.kinds.list("prompt"):
            meta = m.get("meta") or {}
            where = meta.get("where") or "system"
            if where not in WHERE:
                sdk.log.warning(f"prompt: {m['name']} has where={where!r}; it should be 'system' or 'context'; "
                                "it is skipped")
                continue
            out[where].append(m)
        for group in out.values():
            group.sort(key=lambda m: (_order((m.get("meta") or {}).get("order")), m["name"]))
        return out

    def _texts(self, sdk, members, conversation):
        """Each member's text, stripped, in order; empty answers and failures leave nothing."""
        out = []
        for m in members:
            try:
                text = sdk.kinds.call("prompt", m["name"], {"conversation": conversation})
            except Exception as exc:  # noqa: BLE001 - one member never breaks the prompt
                sdk.log.warning(f"prompt: {m['name']} failed: {exc}")
                continue
            if text is None:
                continue
            if not isinstance(text, str):
                sdk.log.warning(f"prompt: {m['name']} returned {type(text).__name__}, not a string; it is skipped")
                continue
            if text.strip():
                out.append(text.strip())
        return out

    def _facts(self, sdk, conversation):
        """The prompt plugin's own context lines: the date, the approval mode, the title."""
        lines = [f"Today: {day(datetime.date.today())}"]
        lines.append(f"Approval mode: {self._mode(sdk)}")
        title = self._title(sdk, conversation)
        if title:
            lines.append(f"Conversation title: {title}")
        return lines

    def _mode(self, sdk):
        """The approval mode's name and what it means, in one line."""
        try:
            name = sdk.approvals.mode()
        except sdk.Failed:
            return "unknown"
        try:
            for m in sdk.approvals.modes():
                if m.get("name") == name and m.get("description"):
                    return f"{name} - {' '.join(str(m['description']).split())}"
        except sdk.Failed:
            pass
        return str(name)

    def _title(self, sdk, conversation):
        try:
            for row in sdk.conversations.list():
                if row.get("conversation") == conversation:
                    return " ".join(str(row.get("title") or "").split())
        except sdk.Failed:
            pass
        return ""


def tool_prompts(members):
    """The tool members' prompt keywords: non-empty, stripped, de-duplicated, by tool name.

    Args:
        members: What sdk.kinds.list("tool") answered.
    """
    out = []
    for m in sorted(members, key=lambda m: m["name"]):
        text = str((m.get("meta") or {}).get("prompt") or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def day(date):
    """A date at day precision, in words: "Monday 23 November 2026".

    Args:
        date: A datetime.date.
    """
    return f"{date:%A} {date.day} {date:%B} {date.year}"


def _order(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 500.0
