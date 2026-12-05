"""The agent: the loop that turns a conversation's transcript into a model call, its tool calls into
actions, and its answer into a reply — one step at a time, through conversations.act.

The loop keeps nothing in memory but the step it is in: every message it sends the model is
read back from the conversation, and every outcome is a node. Cancel (stop) is a flag checked
between steps and between tools; a turn is never left open (TurnEnded always lands).

The prompt comes from the prompt plugin: its system text is the system message at every step,
and its context text (the date, the approval mode...) lands as a ContextNoted node when it changes.

Who runs the turns: turn() is a stream its reader drives, and stops when the reader lets go. say()
and wake() drive turns on a thread of the agent's instead, which outlives the call: say() appends
the person's words and wakes the conversation; wake() runs turns there until nothing in it is left
unanswered (the person's words, or a task's report that is not quiet, after the last answer). Words
that arrive while a turn runs are taken in by that turn at its next step. A woken turn runs on the
chain of whoever woke it: the person's may ask them; one woken through a plugin that declares lockdown
(unattended, timekeeper) is in lockdown. stop() cuts a turn short, or keeps a woken one from starting;
nothing restarts it but something new to answer (a message), and the model then reads that it was
stopped (compose: a TurnEnded that did not complete becomes a note).

Hooks the loop fires and the replies it reads: before_tool {deny, args}, after_tool {result, note},
turn_ending {send_back}. A hook changes what happens next and never rewrites what was sent before, so
the provider's prompt cache keeps its prefix.

Compaction is a step of the loop, not a hook. Before each model call the transcript's size (the last
model call's input tokens, plus a guess for what came after) is held against what the model can read
(llm.context: the profile's own "context" parameter, else the model's listed size, else what an "out
of context" error taught this run); past COMPACT_AT of it, the oldest part is summarized into a
Compacted node. A model that says the transcript is too long is believed: the limit is learned, the
transcript compacted and the call made again. Nothing is deleted: Compacted only says which span its
summary stands for (conversations.read folds it; read(folded=False) shows every node), and it lands
only once the summary is written. compact() does the same when the person asks. The summary is asked for
as one more message at the end of the chat's own request (FORK, naming where the older part ends), so the
provider's prompt cache reads the transcript again rather than a fresh copy of it; after an "out of context"
error, or when that request would not fit, it is asked for the old way: the older part alone, as text.

The main chat is the conversation whose meta kind is "main" (main() makes it); a conversation's
meta "profile" is the llm profile its turns use.

Kind defined here:
  tool   Any capability method the model may call. Its docstring and Args: become the schema;
         meta: exclusive (run alone, never alongside another tool), prompt (static text added to
         the system prompt), schema (a JSON schema of its own, when the annotations cannot say).
  toolbox  Tools known only at run time (an MCP server's). A member called with no arguments answers
           [{name, description, parameters}]; called with {name, args} it runs that tool. Its tools
           join the list each step under their own names; a fixed tool keeps a name both offer.
"""

import re
import time
from threading import Lock

from kernel import Plugin, capability, when_closed

from . import compose

SEND_BACKS = 3                                 # how often turn_ending may send the model back in one turn
COMPACT_AT = 0.8                               # compact when the transcript fills this share of what the model reads
COMPACT_TO = 0.4                               # ...folding the oldest part, until about this share is left
TOO_LONG_TRIES = 2                             # model calls made again after "out of context", each after compacting
LIMIT_SAID = (r"maximum context length is (\d+)", r">\s*(\d+)\s*maximum",           # how providers say their limit
              r"context (?:window|length|size|limit) (?:of|is) (\d+)")
CUT_OFF = ("[Your reply was cut off: it reached the most it may write at once. Its tool calls were not run. "
           "Carry on from where it stopped, in shorter pieces.]")
SUMMARY = ("You are writing the memory of a conversation that is too long to keep whole. Whoever continues it "
           "will read your summary in place of everything below, so leave out nothing they need. Write, in "
           "short plain sections: what the person asked for and still wants; their preferences and decisions; "
           "what was done, with the exact file paths, names, numbers, commands and results that matter; what "
           "was found; what is still open or was in progress, and the next step. Quote anything exact that "
           "cannot be paraphrased safely. If the conversation opens with an earlier summary, carry what still "
           "matters from it into yours.")
# The same, as the last message of the chat's own request (_fold): the request before it is the one the chat's turns
# send, so the provider's cache reads it again. {part} says where the older part ends.
FORK = ("[From Second Brain, not the person.] Stop here: call no tool, and answer in text only. This conversation is "
        "too long to keep whole, so its older part is being replaced by a summary that you write now. {part} Whoever "
        "continues the conversation will read your summary in place of that part, so leave out nothing they need. "
        "Write, in short plain sections: what the person asked for and still wants; their preferences and decisions; "
        "what was done, with the exact file paths, names, numbers, commands and results that matter; what was found; "
        "what is still open or was in progress, and the next step. Quote anything exact that cannot be paraphrased "
        "safely. If that part opens with an earlier summary, carry what still matters from it into yours. Write only "
        "the summary.")
FORK_PART = ("Summarize the conversation from its start up to, and not including, the message quoted here; that message "
             "and everything after it stay as they are, so leave them out of the summary. Counting back from the last "
             "message above (tool results count), it is message number {back}, a {role} message that begins:\n> {quote}\n")
QUOTE = 300                                    # characters of the first kept message the FORK request quotes


class Agent(Plugin):
    name = "agent"
    description = "Runs a conversation's turns: model call, tool calls, hooks, until the model answers in text."
    requires = ["conversations", "llm", "prompt"]
    settings = {
        "max_steps": {"type": "integer", "minimum": 0, "default": 0,
                      "description": "Model calls a turn may make before it ends as 'blocked'; 0 for no limit."},
    }
    kinds = {
        "tool": {
            "description": "A function the model may call. Any parameters; describe each under Args:. "
                           "Return a JSON value, or {text, attachments}: attachments are paths, and the "
                           "images, PDFs and audio among them are shown to the model. Raise Failed to fail.",
            "meta": {"exclusive": False, "prompt": "", "schema": None},
        },
        "toolbox": {
            "description": "Tools known only at run time (an MCP server's): def x(self, sdk, name='', args=None). "
                           "Called with no arguments it answers [{name, description, parameters}]; called with "
                           "{name, args} it runs that tool and returns its result. Raise Failed to fail.",
        },
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._turns = {}                         # conversation -> {"stop", "step", "turn": node id, "profile"}
        self._driving = set()                    # conversations a thread of ours is running turns on (wake)
        self._wanted = set()                     # woken while a turn ran there: look again when it ends
        self._halted = set()                     # stopped before a woken turn began: it does not begin
        self._main = Lock()                      # one maker of the main chat at a time
        self._learned = {}                       # profile -> tokens: what "out of context" errors taught this run
        self._compacting = {}                    # conversation -> Lock: one compaction at a time on each

    # --- the turn ---------------------------------------------------------------------------

    @capability("agent", label="run one turn of a conversation")
    def turn(self, sdk, conversation: str, profile: str = ""):
        """Run one turn: call the model, run what it calls, until it answers in text; a stream of events.

        The stream yields {"type": "node", "node"} for every node the turn appends,
        {"type": "text", "delta"}, {"type": "reasoning", "delta"} (the model's visible thinking, when
        it shows any) and {"type": "tool_call", ...} as the model streams,
        {"type": "tool_result", "call_id", "tool", "result" | "error"} per tool, and last
        {"type": "done", "reason", "detail"} with reason completed, cancelled, error or blocked.
        The same events go to conversations.publish for followers.

        Args:
            conversation: The conversation to take a turn on; the person's latest words are already in it.
            profile: The llm profile to use; "" means the default.

        Returns:
            A stream of event dicts. Raises Failed "busy" at its first read when a turn is already open.
        """
        yield from self._turn(sdk, conversation, profile)

    def _turn(self, sdk, conversation, profile):
        """The turn itself: open, loop, close — whatever happens."""
        if not profile:                                  # the conversation's own model, else the default
            try:
                profile = str(sdk.conversations.info(conversation)["meta"].get("profile") or "")
            except sdk.Failed:
                profile = ""
        state = self._open(sdk, conversation, profile)
        when_closed(lambda: self.stop(sdk, conversation))     # the reader let go mid-step: what has not started does not
        try:
            with sdk.scope(conversation=conversation):
                began = self._begin(sdk, conversation)
            state["turn"] = began["id"]
            with sdk.scope(conversation=conversation, turn=began["id"]):
                yield {"type": "node", "node": began}
                try:
                    reason, detail = yield from self._loop(sdk, conversation, profile, state)
                except GeneratorExit:                     # the reader let go: close the turn, quietly
                    self._end(sdk, conversation, "cancelled", "the reader stopped listening")
                    raise
                except Exception as exc:  # noqa: BLE001 — whatever went wrong, the turn must end
                    reason, detail = "error", f"{type(exc).__name__}: {exc}"
                ended = self._end(sdk, conversation, reason, detail,
                                  state.get("stopped_at") if reason == "cancelled" else None)
                yield {"type": "node", "node": ended}
                yield self._publish(sdk, conversation, {"type": "done", "reason": reason, "detail": detail,
                                                        "usage": self._usage(sdk, conversation, began["id"])})
        finally:
            self._close(sdk, conversation)

    # --- driving turns --------------------------------------------------------------------------

    @capability("agent", label="say something in a conversation and have it answered")
    def say(self, sdk, conversation: str, text: str, attachments: list | None = None) -> dict:
        """Append the person's words to a conversation and have the agent answer them.

        The answer is worked out on a thread of the agent's (see wake), so this returns at once; follow
        the conversation (conversations.follow) to see it come. Said while a turn runs, the words are
        answered by that turn.

        Args:
            conversation: The conversation's id.
            text: What the person says.
            attachments: Paths of files that go with it.

        Returns:
            The UserSaid node appended.
        """
        attachments = [str(a) for a in attachments or [] if isinstance(a, str) and a]
        if not isinstance(text, str) or not (text.strip() or attachments):
            raise sdk.Failed("say something: the text is empty", "invalid_argument")
        node = sdk.conversations.act(conversation, "UserSaid", {"text": text, "attachments": attachments})
        self.wake(sdk, conversation)
        return node

    @capability("agent", label="answer what is waiting in a conversation")
    def wake(self, sdk, conversation: str) -> bool:
        """Run turns on a conversation, on a thread of the agent's, until nothing in it is left unanswered:
        the person's words or a task's report after the last answer.

        The turns run on the chain of the call that woke them: one the person woke may ask them; one a
        plugin's unattended work woke (a task reporting back) is unattended too.

        Args:
            conversation: The conversation's id.

        Returns:
            True if turns were started; False if a turn runs there already (it will look again when it ends).
        """
        with self._lock:
            if conversation in self._turns or conversation in self._driving:
                self._wanted.add(conversation)
                self._halted.discard(conversation)       # woken again after a stop: that wins
                return False
            self._driving.add(conversation)
        try:
            sdk.threading.start("_drive", {"conversation": conversation})
        except sdk.Failed:
            with self._lock:
                self._driving.discard(conversation)
            raise
        return True

    def _drive(self, sdk, conversation):
        """Turns, one after another, while something is left unanswered or a wake came meanwhile."""
        done = False
        try:
            while True:
                with self._lock:
                    halted = conversation in self._halted
                    self._halted.discard(conversation)
                if not halted and self._unanswered(sdk, conversation):
                    try:
                        for _ in sdk.agent.turn(conversation):
                            pass
                    except sdk.Failed as exc:            # it could not start (a turn of another plugin's runs there)
                        if exc.code != "halted":         # (or stop() came just before it began: so be it)
                            sdk.log.warning(f"agent: no turn on {conversation}: {exc}")
                        with self._lock:
                            self._wanted.discard(conversation)
                with self._lock:                         # decided and let go as one step, so no wake falls between
                    if conversation not in self._wanted:
                        self._driving.discard(conversation)
                        self._halted.discard(conversation)   # a stop that came too late to halt anything
                        done = True
                        return
                    self._wanted.discard(conversation)
        finally:
            if not done:                                 # something unexpected: let the next wake try
                with self._lock:
                    self._driving.discard(conversation)
                    self._halted.discard(conversation)

    def _unanswered(self, sdk, conversation):
        """Does the conversation end with something not yet answered (compose.unanswered)? A stopped or
        failed turn counts as an answer, so a wake after a stop does not start again."""
        try:
            nodes = sdk.conversations.tail(conversation, 200)["nodes"]
        except sdk.Failed as exc:
            sdk.log.warning(f"agent: could not read {conversation} to answer it: {exc}")
            return False
        return compose.unanswered(nodes)

    @capability("agent", label="take a conversation back to an earlier point")
    def undo(self, sdk, conversation: str, to: str) -> dict:
        """Move a conversation back to an earlier node (to go back to before a message of the person's, the
        node before it). Redo brings it back until the person says something new there.

        In the main chat the files are put back too: those its undone turns changed (the file_tracker plugin
        knows which), as they were at that point (the vcs plugin's checkpoints). Elsewhere the files
        stay as they are: a side chat's or a task's work lands in the main chat's history.

        Args:
            conversation: The conversation's id.
            to: The node to go back to; it must be on the conversation's path.

        Returns:
            {conversation, head, files}: files is None when no files were put back (not the main chat, or
            nothing changed), else {restored, removed, left, problem}: the paths put back, removed (made
            since) and left in place, and "" or why the files could not be put back.
        """
        main = self._is_main(sdk, conversation)
        touched = self._touched(sdk, conversation, to) if main else []
        sdk.conversations.undo(conversation, to)
        return {"conversation": conversation, "head": to, "files": self._files_back(sdk, conversation, to, touched)}

    @capability("agent", label="bring back what an undo took back")
    def redo(self, sdk, conversation: str) -> dict:
        """Undo the newest undo in a conversation (and, in the main chat, put the files forward again).

        Args:
            conversation: The conversation's id.

        Returns:
            {conversation, head, files}, as undo gives them.
        """
        phase = sdk.conversations.redo(conversation)
        touched = self._touched(sdk, conversation, phase["undone_to"]) if self._is_main(sdk, conversation) else []
        return {"conversation": conversation, "head": phase["head"],
                "files": self._files_back(sdk, conversation, phase["head"], touched)}

    def _is_main(self, sdk, conversation):
        return sdk.conversations.info(conversation)["meta"].get("kind") == "main"

    def _touched(self, sdk, conversation, after):
        """The files the turns after a node changed (not those only shown or named); None without the file_tracker plugin."""
        try:
            return [f["path"] for f in sdk.file_tracker.list(conversation, after=after) if f["change"] in ("changed", "deleted")]
        except sdk.Failed:
            return None

    def _files_back(self, sdk, conversation, node, touched):
        """Put the files as they were at 'node' (only 'touched'; the whole workspace when None)."""
        if touched == []:
            return None
        try:
            done = sdk.vcs.revert(node, conversation, paths=touched)
        except sdk.Failed as exc:
            if exc.code in ("not_found", "unavailable"):        # no vcs, or no checkpoint yet: nothing to put back
                return None
            return {"restored": [], "removed": [], "left": [], "problem": str(exc)}
        return {"restored": done.get("restored") or [], "removed": done.get("removed") or [],
                "left": done.get("left") or [], "problem": ""}

    @capability("agent", label="find the main chat")
    def main(self, sdk) -> str:
        """The main chat: the one conversation whose meta kind is "main", made the first time it is asked for.

        Returns:
            Its conversation id.
        """
        with self._main:
            found = sdk.conversations.list(kind="main")
            if found:
                return found[0]["conversation"]
            return sdk.conversations.create("Main chat", meta={"kind": "main"})

    @capability("agent", label="stop a running turn")
    def stop(self, sdk, conversation: str) -> bool:
        """Stop the turn running on a conversation, now.

        The model call in flight is cut short (ModelSaid is marked interrupted), even while the
        model is quiet; a tool in flight has what it waits in cancelled (a command is killed, a
        question withdrawn) and is answered with that error; tools not yet started are answered
        "cancelled"; and the turn ends with reason "cancelled".

        Args:
            conversation: The conversation whose turn should stop.

        Returns:
            True if a turn was running there, False if none was.
        """
        with self._lock:
            state = self._turns.get(conversation)
            if state is not None:
                state["stop"] = True
                state.setdefault("stopped_at", time.time())
                model, threads = state["model"], list(state["threads"])
        if state is not None:                            # cut what it waits in now: the model's reply, the tools' commands
            if model is not None:
                model.close()
            self._cancel(sdk, threads)
            return True
        with self._lock:
            queued = conversation in self._driving       # woken, its turn not begun yet: it does not begin
            if queued:
                self._halted.add(conversation)
                self._wanted.discard(conversation)
        try:
            return self._end_orphan(sdk, conversation) or queued   # one a dead run left open is closed
        except sdk.Failed:
            return queued

    @capability("agent", label="ask whether a turn is running")
    def status(self, sdk, conversation: str) -> dict:
        """Whether a turn is running on a conversation, and at which step.

        Args:
            conversation: The conversation to ask about.

        Returns:
            {"running": bool, "queued": bool, "step": the model calls made so far in this turn (0 when none
            runs), "turn": the TurnBegan node's id or None, "stopping": whether stop() was asked}: queued says
            no turn runs, but one is about to (it was woken, and has not begun).
        """
        with self._lock:
            state = self._turns.get(conversation)
            queued = state is None and conversation in self._driving and conversation not in self._halted
            if state is None:
                return {"running": False, "queued": queued, "step": 0, "turn": None, "stopping": False}
            return {"running": True, "queued": queued, "step": state["step"], "turn": state["turn"],
                    "stopping": state["stop"]}

    @capability("agent", label="list the conversations being worked on")
    def active(self, sdk) -> list:
        """The conversations a turn runs on now, or is about to (woken, not begun).

        Returns:
            Their ids.
        """
        with self._lock:
            return sorted(set(self._turns) | (self._driving - self._halted))

    # --- the steps, one function each ------------------------------------------------------------

    def _begin(self, sdk, conversation):
        """Step 1: open the turn. This agent runs no turn here (_open saw to that), so a turn found open
        was left by a run that died mid-turn (a quit, a crash, a closed window): it is ended first."""
        try:
            return sdk.conversations.act(conversation, "TurnBegan", {})
        except sdk.Failed as exc:
            if exc.code != "illegal":
                raise
        try:
            self._end_orphan(sdk, conversation)
            return sdk.conversations.act(conversation, "TurnBegan", {})
        except sdk.Failed as exc:
            if exc.code == "illegal":                    # open, and not ours to end: another plugin's turn
                raise sdk.Failed("a turn is already running in this conversation", "busy", retryable=True) from None
            raise

    def _end_orphan(self, sdk, conversation):
        """End a turn that is open on disk though nothing runs it, its unanswered tool calls first. True if one was."""
        phase = sdk.conversations.phase(conversation)
        if not phase["turn_open"]:
            return False
        for call_id in phase["pending_calls"]:
            sdk.conversations.act(conversation, "ToolAnswered", {"call_id": call_id, "result": None, "error":
                                  "cancelled: Second Brain stopped before this tool finished"})
        sdk.conversations.act(conversation, "TurnEnded", {"reason": "cancelled",
                                                          "detail": "Second Brain stopped during this turn"})
        return True

    def _loop(self, sdk, conversation, profile, state):
        """Steps 2-5 until the model answers in text, the step budget (if there is one) runs out, or stop() is seen."""
        max_steps = self.settings["max_steps"]
        send_backs = 0
        step = 0
        while not max_steps or step < max_steps:
            step += 1
            with self._lock:
                state["step"] = step
            if state["stop"]:
                return "cancelled", "stopped before step %d" % step
            said, names, seen = yield from self._ask(sdk, conversation, profile, state)
            if said is None:
                return "cancelled", "stopped while the transcript was being summarized"
            if said["body"]["interrupted"]:
                return "cancelled", "stopped while the model was answering"
            if said["body"]["stop"] == "max_tokens":     # cut off mid-reply: its calls were not run; it carries on
                node = sdk.conversations.act(conversation, "UserSaid", {"text": CUT_OFF, "hook": True})
                yield self._publish(sdk, conversation, {"type": "node", "node": node})
                continue
            calls = said["body"]["tool_calls"]
            if calls:
                yield from self._tools(sdk, conversation, calls, names, state)
                if state["stop"]:
                    return "cancelled", "stopped after the tools"
                continue
            if self._new_input(sdk, conversation, seen):
                continue                                 # the person spoke while the model answered: answer that too
            note = self._turn_ending(sdk, conversation, said)
            if note is not None and send_backs < SEND_BACKS:
                send_backs += 1
                node = sdk.conversations.act(conversation, "UserSaid", {"text": note, "hook": True})
                yield self._publish(sdk, conversation, {"type": "node", "node": node})
                continue
            return "completed", ""
        return "blocked", f"{max_steps} model calls without a final answer"

    def _ask(self, sdk, conversation, profile, state):
        """Steps 2-3: assemble the call and make it, compacting first when the transcript nears what the
        model can read, and again (then asking once more) when the model says it is too long.

        Returns:
            (said, names, seen): the ModelSaid node (None when stop() came while summarizing); the tool names
            offered; the last node read.
        """
        checked, tries = False, 0
        while True:
            messages, tools, names, seen, nodes, noted = self._assemble(sdk, conversation)
            if noted is not None:
                yield {"type": "node", "node": noted}
            if not checked:                              # once a step: a compaction that could not help is not retried
                checked = True
                limit = self._limit(sdk, state)
                if limit and self._near(nodes, messages, tools, limit):
                    if (yield from self._compact_step(sdk, conversation, state, nodes, messages, tools, limit, True)):
                        continue
                    if state["stop"]:
                        return None, names, seen
            try:
                said = yield from self._model(sdk, conversation, messages, tools, profile, state)
                return said, names, seen
            except sdk.Failed as exc:
                if exc.code != "context_limit" or tries >= TOO_LONG_TRIES:
                    raise
                tries += 1
                limit = self._learn(sdk, state, exc, compose.size(nodes, messages, tools))
                if not (yield from self._compact_step(sdk, conversation, state, nodes, messages, tools, limit, False)):
                    if state["stop"]:
                        return None, names, seen
                    raise sdk.Failed("the conversation is too long for the model, and nothing more of it can be "
                                     f"summarized ({exc})", "context_limit") from None

    def _assemble(self, sdk, conversation):
        """Step 2: the prompt, the transcript as messages, the tool list.

        The system message is prompt.build's system text, the same every step (so the provider's
        cache hits). Its context text is appended as a ContextNoted node only when it differs
        from the last ContextNoted on the path, so what came before never changes.

        Returns:
            (messages, tools, names, seen, nodes, noted): seen is the id of the last node read, so the
            loop can tell what landed after it; nodes are the conversation's (folded) the messages were
            made from; noted is the ContextNoted node appended, or None.
        """
        tools, names = self._offer(sdk)
        built = sdk.prompt.build(conversation)
        nodes = sdk.conversations.read(conversation)
        seen = nodes[-1]["id"] if nodes else None        # what was read: words landing before the note is added are
        noted = None                                     # after it, so _new_input finds them
        context = str(built.get("context") or "")
        if context != compose.last_context(nodes):
            noted = sdk.conversations.act(conversation, "ContextNoted", {"text": context})
            nodes = nodes + [noted]
        messages = [{"role": "system", "content": str(built.get("system") or "")}] + compose.messages(nodes)
        return messages, tools, names, seen, nodes, noted

    def _offer(self, sdk):
        """(tools, names): the tools the model is offered, the members of the kind 'tool' (compose.tool_list) and what
        each toolbox lists now, and the map from each model-facing name to its address ("tools.read_file", or
        "<toolbox>#<name>")."""
        tools, names = compose.tool_list(sdk.kinds.list("tool"))
        for box in sdk.kinds.list("toolbox"):
            try:
                offered = sdk.kinds.call("toolbox", box["name"])
            except sdk.Failed as exc:                    # a toolbox that cannot list offers nothing this step
                sdk.log.warning(f"agent: {box['name']} listed no tools: {exc}")
                continue
            for tool in offered if isinstance(offered, list) else []:
                if tool["name"] not in names:            # a fixed tool keeps its name
                    names[tool["name"]] = f"{box['name']}#{tool['name']}"
                    tools.append(tool)
        return tools, names

    @capability("agent", kind="page")
    def offered(self, sdk) -> list:
        """The tools the agent is offered now, as the model sees them, for the page /agent/tools: [{name, plugin,
        label, description, parameters}] by plugin, then name; plugin is the plugin a tool comes from (for a
        toolbox's, an MCP server's say, the toolbox's), label its few words for people ("" for a toolbox's)."""
        tools, names = self._offer(sdk)
        labels = {m["name"]: m.get("label") or "" for m in sdk.kinds.list("tool")}
        out = []
        for t in tools:
            address = names.get(t["name"], "")
            out.append({"name": t["name"], "plugin": address.replace("#", ".").partition(".")[0],
                        "label": labels.get(address, ""), "description": str(t.get("description") or ""),
                        "parameters": t.get("parameters") or {}})
        return sorted(out, key=lambda t: (t["plugin"], t["name"]))

    def _new_input(self, sdk, conversation, seen):
        """Did something that wants an answer (compose.wants_answer), or a command shown to the model,
        land after the node the model's messages were read up to? Checked before a text-only reply ends
        the turn, so words typed while the last answer streamed are not left unanswered."""
        nodes = sdk.conversations.read(conversation)
        ids = [n["id"] for n in nodes]
        if seen not in ids:
            return False
        for n in nodes[ids.index(seen) + 1:]:
            if compose.wants_answer(n):
                return True
            if n["kind"] == "CommandRun" and (n.get("body") or {}).get("show_to_model", True):
                return True                              # news to the model, though alone it asks for nothing
        return False

    def _model(self, sdk, conversation, messages, tools, profile, state):
        """Step 3: stream the model's reply, publish it, and append ModelSaid.

        ModelSaid keeps the model's reasoning (body "reasoning") for the person to see; it is never
        sent back to the model. A backend's opaque "replay" (e.g. signed thinking blocks) is kept as
        body "replay" and goes back on that assistant message. Its "model" and "stop" are what the backend said
        ("" when it said nothing). A reply cut off at the most it may write (stop "max_tokens") keeps its
        text but not its tool calls, which may be half written."""
        text, thought, calls, usage, done, interrupted = [], [], [], {}, None, False
        stream = state["model"] = sdk.llm.chat(messages, tools, profile)    # stop() closes it: a quiet model is cut too
        for event in stream:
            if state["stop"]:
                interrupted = True
                break
            kind = event.get("type")
            if kind == "text":
                text.append(str(event.get("delta") or ""))
                yield self._publish(sdk, conversation, {"type": "text", "delta": event["delta"]})
            elif kind == "reasoning":
                thought.append(str(event.get("delta") or ""))
                yield self._publish(sdk, conversation, {"type": "reasoning", "delta": str(event.get("delta") or "")})
            elif kind == "tool_call":
                call = {"id": str(event["id"]), "name": str(event["name"]), "args": event.get("args") or {}}
                calls.append(call)
                yield self._publish(sdk, conversation, dict(call, type="tool_call"))
            elif kind == "done":
                done = event
        state["model"] = None
        if interrupted:
            stream.close()
        interrupted = interrupted or done is None      # no last word: the stream was closed under us, with the turn
        full, reasoning, model, stop = "".join(text), "".join(thought), "", ""
        if done is not None and not interrupted:
            full, calls, usage = done.get("text") or full, done.get("tool_calls") or calls, done.get("usage") or {}
            reasoning = done.get("reasoning") or reasoning
            model, stop = str(done.get("model") or ""), str(done.get("stop") or "")
        cut = stop == "max_tokens"                       # cut off mid-reply: a call may be half written; none is run
        body = {"text": full, "tool_calls": calls if not (interrupted or cut) else [], "usage": usage,
                "interrupted": interrupted, "reasoning": reasoning, "model": model, "stop": stop}
        if done is not None and not interrupted and not cut and done.get("replay") is not None:
            body["replay"] = done["replay"]              # the backend's opaque data for this turn (signed thinking)
        node = sdk.conversations.act(conversation, "ModelSaid", body)
        yield self._publish(sdk, conversation, {"type": "node", "node": node})
        return node

    def _tools(self, sdk, conversation, calls, names, state):
        """Step 4: append ToolCalled for each call, veto through before_tool, run the batch, let after_tool
        see each answer, append ToolAnswered."""
        planned = []                                   # (call, address or None, args, error or None)
        called, answers, answered = 0, [], 0
        try:
            for call in calls:
                node = sdk.conversations.act(conversation, "ToolCalled",
                                             {"call_id": call["id"], "tool": call["name"], "args": call["args"]})
                called += 1
                yield {"type": "node", "node": node}
                call = {**call, "node": node["id"]}      # the ToolCalled node: what the call's work is tagged with
                planned.append(self._vet(sdk, conversation, call, names))
            exclusive = self._exclusive(sdk)
            answers = self._run_batch(sdk, conversation, planned, exclusive, state)
            for plan, answer in zip(planned, answers):
                answers[answered] = answer = self._after(sdk, conversation, plan, answer)
                node, event = self._answer(sdk, conversation, plan[0], answer)
                answered += 1
                yield {"type": "node", "node": node}
                yield event
        finally:                                       # ending early (the reader left, or something failed):
            for i in range(answered, called):          # no call is left in the log without its answer
                self._answer(sdk, conversation, calls[i], answers[i] if i < len(answers) else
                             {"error": "cancelled: the turn ended before this tool ran"})

    def _vet(self, sdk, conversation, call, names):
        """Resolve a call's tool and let before_tool hooks change its args or deny it."""
        address = names.get(call["name"]) or compose.resolve(call["name"], names)
        if address is None:
            return call, None, call["args"], f"no tool named {call['name']!r}; the tools are: " + ", ".join(sorted(names))
        args = call["args"] if isinstance(call["args"], dict) else {}
        if not isinstance(call["args"], dict):
            return call, address, {}, "the arguments must be a JSON object"
        verdicts = sdk.conversations.fire("before_tool", {"conversation": conversation, "call_id": call["id"],
                                                           "tool": call["name"], "address": address, "args": args})
        for verdict in verdicts:
            if not isinstance(verdict, dict):
                continue
            if verdict.get("deny"):
                return call, address, args, f"refused by a hook: {verdict['deny']}"
            if isinstance(verdict.get("args"), dict):
                args = verdict["args"]
        return call, address, args, None

    def _after(self, sdk, conversation, plan, answer):
        """after_tool: each hook sees a call's answer, the error too. A reply {"result": x} puts x in its
        place (the last one wins); {"note": text} adds text after it, for the model to read."""
        call, address, args, _ = plan
        event = {"conversation": conversation, "call_id": call["id"], "tool": call["name"], "address": address,
                 "args": args}
        event.update({"error": answer["error"]} if answer.get("error") is not None else {"result": answer.get("result")})
        notes = []
        for reply in sdk.conversations.fire("after_tool", event):
            if not isinstance(reply, dict):
                continue
            if "result" in reply:
                answer = {"result": reply["result"]}
            if isinstance(reply.get("note"), str) and reply["note"].strip():
                notes.append(reply["note"].strip())
        return dict(answer, notes=notes) if notes else answer

    def _run_batch(self, sdk, conversation, planned, exclusive, state):
        """Run the vetted calls: non-exclusive ones together on threads, exclusive ones alone, in order.

        Returns one answer per call, in the model's order: {"result": ...} or {"error": str}.
        """
        answers = [None] * len(planned)
        turn = sdk.context.get("turn")

        def run(i):
            call, address, args, error = planned[i]
            if error is not None:
                answers[i] = {"error": error}
            elif state["stop"]:
                answers[i] = {"error": "cancelled: the turn was stopped before this tool ran"}
            else:
                answers[i] = self._call_tool(sdk, conversation, turn, address, args, call["node"])

        def on_threads(indices):                     # each on a thread of its own, so stop() can cancel what it waits in
            ids = {}
            for i in indices:
                if planned[i][3] is None and not state["stop"]:
                    try:
                        ids[i] = sdk.threading.start("_call_tool", {"conversation": conversation, "turn": turn,
                                                                    "address": planned[i][1], "args": planned[i][2],
                                                                    "call_node": planned[i][0]["node"]})
                    except sdk.Failed:               # no thread to be had (too many at once): it runs here, below
                        continue
                    with self._lock:
                        state["threads"].add(ids[i])
                        stopping = state["stop"]
                    if stopping:                     # stop() came between the start and the line above
                        self._cancel(sdk, [ids[i]])
            for i, thread in ids.items():
                try:
                    answers[i] = sdk.threading.join([thread])[0]
                except sdk.Failed as exc:            # the answer could not be carried back: that tool's error, not the turn's
                    answers[i] = {"error": f"failed ({exc.code}): {exc}"}
                with self._lock:
                    state["threads"].discard(thread)
            for i in indices:
                if answers[i] is None:
                    run(i)

        on_threads([i for i, p in enumerate(planned) if p[1] not in exclusive])
        for i in [i for i, p in enumerate(planned) if p[1] in exclusive]:
            on_threads([i])
        return answers

    @staticmethod
    def _cancel(sdk, threads):
        for thread in threads:
            try:
                sdk.threading.cancel(thread)
            except sdk.Failed:                           # already joined and forgotten
                pass

    def _call_tool(self, sdk, conversation, turn, address, args, call_node=""):
        """One tool call under the turn's scope, tagged with its ToolCalled node too; a failure becomes an error text."""
        try:
            with sdk.scope(conversation=conversation, turn=turn, call=call_node):
                box, sep, name = address.partition("#")   # "mcp.tools#mcp_call": a toolbox's tool
                result = sdk.kinds.call("toolbox", box, {"name": name, "args": args}) if sep else \
                    sdk.kinds.call("tool", address, args)
                if hasattr(result, "handle") and hasattr(result, "__iter__"):
                    result = list(result)                # a tool that yields: its items (reading to the end closes it)
                return {"result": result}
        except sdk.Denied as exc:
            return {"error": f"refused: {exc}"}
        except sdk.Failed as exc:
            return {"error": f"failed ({exc.code}): {exc}"}
        except Exception as exc:  # noqa: BLE001 — a tool's crash is its answer, not the turn's end
            return {"error": f"failed: {type(exc).__name__}: {exc}"}

    def _answer(self, sdk, conversation, call, answer):
        """Append ToolAnswered for one call, spilling a large result to a temp file; the node and the published event."""
        body = {"call_id": call["id"], "result": None, "error": None, "attachments": []}
        if answer.get("notes"):
            body["notes"] = list(answer["notes"])
        if answer.get("error") is not None:
            body["error"] = answer["error"]
        else:
            result = answer.get("result")
            text = compose.render(result)
            body["attachments"] = compose.attachments_of(result)
            if compose.too_large(text):
                path = sdk.fs.temp(suffix=".txt")
                sdk.fs.write(path, text)
                body["result"] = compose.preview(text, path)
                body["attachments"].append(path)
            else:
                body["result"] = result if isinstance(result, (str, int, float, bool, list, dict)) or result is None else text
        node = sdk.conversations.act(conversation, "ToolAnswered", body)
        event = {"type": "tool_result", "call_id": call["id"], "tool": call["name"]}
        event["error" if body["error"] is not None else "result"] = body["error"] if body["error"] is not None else body["result"]
        return node, self._publish(sdk, conversation, event)

    def _turn_ending(self, sdk, conversation, said):
        """Step 5: fire turn_ending; the first {"send_back": note} wins, or None."""
        replies = sdk.conversations.fire("turn_ending", {"conversation": conversation, "node": said,
                                                          "text": said["body"]["text"]})
        for reply in replies:
            if isinstance(reply, dict) and isinstance(reply.get("send_back"), str) and reply["send_back"].strip():
                return reply["send_back"]
        return None

    def _end(self, sdk, conversation, reason, detail, stopped_at=None):
        """Append TurnEnded; the one thing that must happen however the turn went. A turn stop() cut short
        says when it was asked ("stopped_at"): what was said after that still wants an answer."""
        body = {"reason": reason}
        if detail:
            body["detail"] = detail
        if stopped_at:
            body["stopped_at"] = stopped_at
        try:
            return sdk.conversations.act(conversation, "TurnEnded", body)
        except sdk.Failed as exc:
            sdk.log.error(f"agent: could not end the turn on {conversation}: {exc}")
            return {"kind": "TurnEnded", "body": body, "id": None, "conversation": conversation}

    # --- bookkeeping -------------------------------------------------------------------------------

    @staticmethod
    def _usage(sdk, conversation, began):
        """The tokens this turn used, summed over its model calls: {input, output, cached, calls}."""
        total, seen = {"input": 0, "output": 0, "cached": 0, "calls": 0}, False
        try:
            nodes = sdk.conversations.read(conversation, folded=False)   # a compaction may have folded the turn's start
        except sdk.Failed:
            return total
        for node in nodes:
            seen = seen or node["id"] == began
            if seen and node["kind"] == "ModelSaid":
                u = node["body"].get("usage") or {}
                total["input"] += int(u.get("input_tokens") or 0)
                total["output"] += int(u.get("output_tokens") or 0)
                total["cached"] += int(u.get("cached_tokens") or 0)
                total["calls"] += 1
        return total

    def _open(self, sdk, conversation, profile):
        """Take the conversation for one turn; Failed "busy" when this agent already runs one on it, "halted"
        when stop() came for a woken turn that had not begun."""
        state = {"stop": False, "step": 0, "turn": None, "profile": profile, "model": None, "threads": set()}
        with self._lock:
            if conversation in self._turns:
                raise sdk.Failed("a turn is already running in this conversation", "busy", retryable=True)
            if conversation in self._halted:
                self._halted.discard(conversation)
                raise sdk.Failed("stopped before it began", "halted")
            self._turns[conversation] = state
        return state

    def _close(self, sdk, conversation):
        """The turn is over: free the conversation, and look again if it was woken meanwhile and no
        thread of ours drives it (a turn someone else read, a task's first)."""
        with self._lock:
            self._turns.pop(conversation, None)
            again = conversation in self._wanted and conversation not in self._driving
            if again:
                self._wanted.discard(conversation)
        if again:
            try:
                self.wake(sdk, conversation)
            except sdk.Failed as exc:
                sdk.log.warning(f"agent: could not look again at {conversation}: {exc}")

    def _exclusive(self, sdk):
        """The addresses of the tool members marked exclusive."""
        return {m["name"] for m in sdk.kinds.list("tool") if (m.get("meta") or {}).get("exclusive")}

    def _publish(self, sdk, conversation, event):
        try:
            sdk.conversations.publish(conversation, event)
        except sdk.Failed as exc:
            sdk.log.warning(f"agent: could not publish {event.get('type')}: {exc}")
        return event

    # --- compaction --------------------------------------------------------------------------------

    @capability("agent", label="summarize the older part of a conversation")
    def compact(self, sdk, conversation: str) -> dict:
        """Summarize the older half of a conversation now, so the model reads less of it from here on.

        Nothing is deleted: a Compacted node says which span its summary stands for, and the nodes it
        covers stay (conversations.read(folded=False) shows them; undo takes the summary back). Its
        turns do this on their own when the transcript nears what the model can read.

        Args:
            conversation: The conversation's id. No turn may be running there.

        Returns:
            {"compacted": bool, "summary": the summary, or "" when there was too little to fold}.
        """
        if self.status(sdk, conversation)["running"]:
            raise sdk.Failed("a turn is running in this conversation; compact it when the turn is over", "busy",
                             retryable=True)
        try:
            profile = str(sdk.conversations.info(conversation)["meta"].get("profile") or "")
        except sdk.Failed:
            profile = ""
        node = self._fold(sdk, conversation, None, None, profile, fork=True)
        if node is None:
            return {"compacted": False, "summary": ""}
        self._publish(sdk, conversation, {"type": "node", "node": node})
        return {"compacted": True, "summary": node["body"]["summary"]}

    def _limit(self, sdk, state):
        """How many tokens the turn's model reads: the least of llm.context and what an "out of context"
        error taught this run; 0 when neither is known. llm.context is asked once a turn (a backend may
        go to its provider for it)."""
        if "context" not in state:                       # what it learned holds for this profile as it is now: another
            try:                                         # model, or the person's own figure changed, and it is forgotten
                found = sdk.llm.context(state["profile"])
                state["context"] = int(found["context"] or 0)
                state["limit_of"] = (str(found["profile"]), str(found.get("model") or ""), found.get("source"),
                                     state["context"])
            except (sdk.Failed, KeyError, TypeError, ValueError):
                state["limit_of"], state["context"] = (state["profile"],), 0
        known = [n for n in (state["context"], self._learned.get(state["limit_of"])) if n]
        return min(known) if known else 0

    def _learn(self, sdk, state, exc, size):
        """The model said the transcript is too long: what it can read is the number its error gives,
        else a tenth less than what was sent. Kept for this run, for the profile. The new limit."""
        self._limit(sdk, state)
        said = next((int(m.group(1)) for pattern in LIMIT_SAID for m in [re.search(pattern, str(exc), re.I)] if m), 0)
        learned = said if said > 1000 else int(size * 0.9)
        with self._lock:
            before = self._learned.get(state["limit_of"])
            self._learned[state["limit_of"]] = min(before, learned) if before else learned
        sdk.log.info(f"agent: the model of profile {state['limit_of'][0] or 'default'!r} reads at most about "
                     f"{self._learned[state['limit_of']]} tokens")
        return self._limit(sdk, state)

    @staticmethod
    def _fixed(nodes, messages, tools):
        """(fixed, ratio): the guessed tokens of the system text and the tools, which no compaction makes
        smaller, and how much more the provider counted than the guess (at least 1)."""
        fixed = compose.tokens(messages[:1]) + compose.size([], [], tools)
        ratio = max(1.0, compose.size(nodes, messages, tools) / max(1, compose.size([], messages, tools)))
        return fixed, ratio

    def _near(self, nodes, messages, tools, limit):
        """Is the transcript past COMPACT_AT of the room the system text and tools leave it? (False when they
        leave none: summarizing would not help.)"""
        fixed, ratio = self._fixed(nodes, messages, tools)
        room = limit - fixed * ratio
        return room > 0 and compose.size(nodes, messages, tools) - fixed * ratio > room * COMPACT_AT

    def _compact_step(self, sdk, conversation, state, nodes, messages, tools, limit, ahead):
        """Fold the oldest part of a turn's transcript, leaving about COMPACT_TO of the room the system text
        and tools leave; publish the Compacted node. Ahead of a call (not after an "out of context" error),
        what the turn answers stays whole. Whether anything was folded."""
        keep, upto = None, None
        if limit:
            fixed, ratio = self._fixed(nodes, messages, tools)
            room = max(0.0, limit / ratio - fixed)                  # in the guess's units, as fold_point counts
            keep = max(0, int(room * COMPACT_TO - min(compose.SUMMARY_ROOM, room * 0.15)))
        if ahead:
            upto = max((i for i, n in enumerate(nodes) if compose.wants_answer(n)), default=None)
        try:
            fits = ahead and compose.size(nodes, messages, tools) + compose.SUMMARY_ROOM < limit   # with the summary
            node = self._fold(sdk, conversation, nodes, keep, state["profile"], state, upto,
                              fork=(messages, tools) if fits else False)
        except sdk.Failed as exc:                        # the summary failed: go on without; the call may still fit
            sdk.log.warning(f"agent: could not compact {conversation}: {exc}")
            return False
        if node is None:
            return False
        yield self._publish(sdk, conversation, {"type": "node", "node": node})
        return True

    def _fold(self, sdk, conversation, nodes, keep, profile, state=None, upto=None, fork=False):
        """Summarize nodes[:p] (compose.fold_point; p at most upto) and append the Compacted node; None when
        nothing can be folded, or stop() came meanwhile. Only a whole summary is appended, so a failure or a
        stop changes nothing.

        fork: (messages, tools), the request the chat's turns send now, or True to make it here: the summary is
        asked for at its end (_forked), so the provider's cache reads the transcript again instead of a fresh
        copy. Too long for the model, or answered with a tool call, it is asked for the old way: the older
        part alone, as plain text (_summarize). False: the old way at once (the transcript does not fit)."""
        with self._lock:
            lock = self._compacting.setdefault(conversation, Lock())
        with lock:
            nodes = nodes if nodes is not None else sdk.conversations.read(conversation)
            p = compose.fold_point(nodes, keep, upto)
            if p is None:
                return None
            summary = None
            if fork:
                asked = fork if isinstance(fork, tuple) else self._request(sdk, conversation, nodes)
                summary = self._forked(sdk, asked, nodes, p, profile, state)
            if summary is None:
                summary = self._summarize(sdk, compose.transcript(nodes[:p]), profile, "", state)
            summary = summary.strip()
            if state is not None and state["stop"]:
                return None
            if not summary:
                raise sdk.Failed("the model wrote an empty summary", "failed")
            return sdk.conversations.act(conversation, "Compacted", {"summary": summary,
                                                                     "covers": compose.covers(nodes, p)})

    def _request(self, sdk, conversation, nodes):
        """(messages, tools): what a turn would send now, made without appending anything (a context note that
        changed is not added), so it is what the chat's last call sent, and the provider's cache holds."""
        tools, _ = self._offer(sdk)
        built = sdk.prompt.build(conversation)
        return [{"role": "system", "content": str(built.get("system") or "")}] + compose.messages(nodes), tools

    def _forked(self, sdk, asked, nodes, p, profile, state=None):
        """The summary of nodes[:p], asked for as one more message at the end of the chat's own request (FORK):
        nothing is appended to the conversation. "" when stop() came; None when it must be asked for the old way
        (too long for the model, a tool called instead, or no text)."""
        messages, tools = asked
        kept = compose.messages(nodes[p:])
        first = next((m for m in kept if str(m.get("content") or "").strip()), kept[0] if kept else None)
        if first is None:
            return None
        quote = " ".join(str(first.get("content") or "").split())
        quote = quote[:QUOTE] + ("..." if len(quote) > QUOTE else "")
        part = FORK_PART.format(back=len(kept) - kept.index(first), role=first["role"], quote=quote)
        ask = messages + [{"role": "user", "content": FORK.format(part=part)}]
        try:
            said, done = self._read(sdk, ask, tools, profile, state)
        except sdk.Failed as exc:
            if state is not None and state["stop"]:
                return ""
            if exc.code != "context_limit":
                raise
            return None
        if state is not None and state["stop"]:
            return ""
        if done is None or done.get("tool_calls") or not str(done.get("text") or said).strip():
            sdk.log.info("agent: a forked summary came back without text; summarizing the old way")
            return None
        return self._finished(str(done.get("text") or said), done)

    def _read(self, sdk, ask, tools, profile, state=None):
        """(text, done): one model call read to its end, for a summary; a turn's stop() cuts it short (its state's
        "model" is the stream while it is read), and the text so far comes back with done None."""
        said, done = [], None
        try:
            stream = sdk.llm.chat(ask, tools, profile)
            if state is not None:
                state["model"] = stream
            for ev in stream:
                if state is not None and state["stop"]:
                    break
                if ev.get("type") == "done":
                    done = ev
                    break
                if ev.get("type") == "text":
                    said.append(str(ev.get("delta") or ""))
        finally:
            if state is not None:
                state["model"] = None
        return "".join(said), done

    @staticmethod
    def _finished(summary, done):
        """A summary, marked when it was cut off at the most the model may write."""
        if (done or {}).get("stop") == "max_tokens":
            summary += "\n[This summary was cut off: it reached the most the model may write at once.]"
        return summary

    def _summarize(self, sdk, lines, profile, earlier, state=None):
        """A summary of the transcript's lines, by the conversation's own model; a turn's stop() cuts it short
        (its state's "model" is the stream while it is read). Too long for the model: the first half is
        summarized, then that summary and the second half. Cut off at the most the model may write: kept,
        and marked so."""
        text = ("[A summary of what came before]\n" + earlier + "\n\n" if earlier else "") + "\n\n".join(lines)
        ask = [{"role": "system", "content": SUMMARY}, {"role": "user", "content": text}]
        try:
            said, done = self._read(sdk, ask, [], profile, state)
        except sdk.Failed as exc:
            if state is not None and state["stop"]:
                return ""
            if exc.code != "context_limit" or len(lines) < 2:
                raise
            half = len(lines) // 2
            first = self._summarize(sdk, lines[:half], profile, earlier, state)
            return self._summarize(sdk, lines[half:], profile, first, state) if first else ""
        if state is not None and state["stop"]:
            return ""
        return self._finished(str((done or {}).get("text") or said), done)
