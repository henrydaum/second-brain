"""Subagents: the tool that hands a task to an agent working in a fork of the conversation.

Its own plugin so that one rule holds for everything a subagent does: min_approval_mode is
lockdown, and this plugin is in the chain of every call the child's turn makes, so whatever
would need the person's approval there is refused instead of asked. Nobody is watching a
subagent; its parent's tool is waiting for its report.
"""

from secondbrain import Plugin, capability


class Subagents(Plugin):
    name = "subagents"
    description = "Hands a task to a subagent that works in a fork of the conversation, and returns its report."
    requires = ["agent", "conversations"]
    min_approval_mode = "lockdown"

    @capability("subagents", kind="tool", label="spawn a subagent")
    def spawn_subagent(self, sdk, prompt: str, title: str = "") -> str:
        """Hand a task to a subagent that shares this conversation's transcript so far, and wait for its report.

        The subagent works in a fork of the current conversation (it sees everything up to
        this turn, not this turn's own steps), runs one full turn on the prompt, and its final
        text comes back as the result. It cannot ask the person questions: anything it tries
        that needs approval is refused.

        Args:
            prompt: The task for the subagent, complete in itself.
            title: A short name for the subagent's conversation; "" names it "Subagent: " and the prompt's first words.
        """
        parent = sdk.context.get("conversation")
        if not parent:
            raise sdk.Failed("spawn_subagent runs inside a conversation's turn; none is in scope", "invalid_argument")
        if not isinstance(prompt, str) or not prompt.strip():
            raise sdk.Failed("the prompt must be a non-empty text", "invalid_argument")
        child = self._fork_before_turn(sdk, parent)
        sdk.conversations.title(child, title.strip() or ("Subagent: " + _first_words(prompt)))
        sdk.conversations.act(parent, "SubagentSpawned", {"child": child, "prompt": prompt})
        report = self._run_child(sdk, child, prompt)
        sdk.conversations.act(parent, "SubagentReturned", {"child": child, "report": report})
        return report

    def _fork_before_turn(self, sdk, parent):
        """Fork the parent at the last node before its open turn, so the child starts between turns."""
        phase = sdk.conversations.phase(parent)
        at = None
        if phase["turn_open"]:
            ids = phase["path"]
            i = ids.index(phase["turn"])
            at = ids[i - 1] if i > 0 else None
            if at is None:
                raise sdk.Failed("cannot fork a conversation whose only node is the open turn", "illegal")
        return sdk.conversations.fork(parent, at)

    def _run_child(self, sdk, child, prompt):
        """The child's turn, to completion; its final text (or what went wrong)."""
        with sdk.scope(by="agent", conversation=child, turn=None, subagent=True):
            sdk.conversations.act(child, "UserSaid", {"text": prompt})
            text, reason, detail = [], "error", "no done event"
            for event in sdk.agent.turn(child):
                if event.get("type") == "text":
                    text.append(str(event.get("delta") or ""))
                elif event.get("type") == "node" and event["node"].get("kind") == "ModelSaid":
                    text = [event["node"]["body"]["text"]]
                elif event.get("type") == "done":
                    reason, detail = event.get("reason"), event.get("detail") or ""
        report = "".join(text).strip()
        if reason != "completed":
            report = (report + "\n" if report else "") + f"[the subagent's turn ended: {reason}" + (f" - {detail}" if detail else "") + "]"
        return report or "[the subagent answered nothing]"


def _first_words(text, limit=30):
    """The first words of a text, at most 'limit' characters, cut between words ("..." when cut)."""
    words = str(text or "").split()
    whole = " ".join(words)
    if len(whole) <= limit:
        return whole
    out = ""
    for w in words:
        if len(out) + len(w) + (1 if out else 0) > limit - 3:
            break
        out += (" " if out else "") + w
    return (out or words[0][:limit - 3]) + "..."
