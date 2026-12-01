"""The agent: the loop that turns a conversation's transcript into a model call, its tool calls into
actions, and its answer into a reply — one step at a time, through conversations.act.

The loop keeps nothing in memory but the step it is in: every message it sends the model is
read back from the conversation, and every outcome is a node. Cancel (stop) is a flag checked
between steps and between tools; a turn is never left open (TurnEnded always lands).

The prompt comes from the prompt plugin: its system text is the system message at every step,
and its context text (the date, the approval mode...) lands as a ContextNoted node when it changes.

Kind defined here:
  tool   Any capability method the model may call. Its docstring and Args: become the schema;
         meta: exclusive (run alone, never alongside another tool), prompt (static text added to
         the system prompt), schema (a JSON schema of its own, when the annotations cannot say).
  toolbox  Tools known only at run time (an MCP server's). A member called with no arguments answers
           [{name, description, parameters}]; called with {name, args} it runs that tool. Its tools
           join the list each step under their own names; a fixed tool keeps a name both offer.
"""

from threading import Lock

from kernel import Plugin, capability, when_closed

from . import compose

SEND_BACKS = 3                                 # how often turn_ending may send the model back in one turn


class Agent(Plugin):
    name = "agent"
    description = "Runs a conversation's turns: model call, tool calls, hooks, until the model answers in text."
    requires = ["conversations", "llm", "prompt"]
    settings = {
        "max_steps": {"type": "integer", "default": 25,
                      "description": "Model calls a turn may make before it ends as 'blocked'."},
        "context_limit": {"type": "integer", "default": 60000,
                          "description": "Rough token count (characters / 4) above which the oldest half of the "
                                         "transcript is compacted into a summary before the model is called. "
                                         "A model that reads less is compacted for at three quarters of its size."},
    }
    kinds = {
        "tool": {
            "description": "A function the model may call. Any parameters; describe each under Args:. "
                           "Return a JSON value, or {text, attachments}. Raise Failed to fail.",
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
                ended = self._end(sdk, conversation, reason, detail)
                yield {"type": "node", "node": ended}
                yield self._publish(sdk, conversation, {"type": "done", "reason": reason, "detail": detail,
                                                        "usage": self._usage(sdk, conversation, began["id"])})
        finally:
            self._close(conversation)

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
                model, threads = state["model"], list(state["threads"])
        if state is not None:                            # cut what it waits in now: the model's reply, the tools' commands
            if model is not None:
                model.close()
            self._cancel(sdk, threads)
            return True
        try:
            return self._end_orphan(sdk, conversation)   # no turn runs here; one a dead run left open is closed
        except sdk.Failed:
            return False

    @capability("agent", label="ask whether a turn is running")
    def status(self, sdk, conversation: str) -> dict:
        """Whether a turn is running on a conversation, and at which step.

        Args:
            conversation: The conversation to ask about.

        Returns:
            {"running": bool, "step": the model calls made so far in this turn (0 when none runs),
            "turn": the TurnBegan node's id or None, "stopping": whether stop() was asked}.
        """
        with self._lock:
            state = self._turns.get(conversation)
            if state is None:
                return {"running": False, "step": 0, "turn": None, "stopping": False}
            return {"running": True, "step": state["step"], "turn": state["turn"], "stopping": state["stop"]}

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
        """Steps 2-5 until the model answers in text, the step budget runs out, or stop() is seen."""
        max_steps = self._setting_int("max_steps", 25)
        send_backs = 0
        step = 0
        while step < max_steps:
            step += 1
            with self._lock:
                state["step"] = step
            if state["stop"]:
                return "cancelled", "stopped before step %d" % step
            messages, tools, names, seen, noted = self._assemble(sdk, conversation, step)
            if noted is not None:
                yield {"type": "node", "node": noted}
            try:
                said = yield from self._model(sdk, conversation, messages, tools, profile, state)
            except sdk.Failed as exc:                    # too long for the model after all: fold the older half, ask once more
                shorter = self._compact(sdk, conversation, messages) if exc.code == "context_limit" else None
                if shorter is None:
                    raise
                said = yield from self._model(sdk, conversation, shorter["messages"], tools, profile, state)
            if said["body"]["interrupted"]:
                return "cancelled", "stopped while the model was answering"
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

    def _assemble(self, sdk, conversation, step):
        """Step 2: the prompt, the transcript as messages, the tool list; before_model.

        The system message is prompt.build's system text, the same every step (so the provider's
        cache hits). Its context text is appended as a ContextNoted node only when it differs
        from the last ContextNoted on the path, so what came before never changes.

        Returns:
            (messages, tools, names, seen, noted): seen is the id of the last node read, so the
            loop can tell what landed after it; noted is the ContextNoted node appended, or None.
        """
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
        built = sdk.prompt.build(conversation)
        nodes = sdk.conversations.read(conversation)
        noted = None
        context = str(built.get("context") or "")
        if context != compose.last_context(nodes):
            noted = sdk.conversations.act(conversation, "ContextNoted", {"text": context})
            nodes = nodes + [noted]
        seen = nodes[-1]["id"] if nodes else None
        messages = [{"role": "system", "content": str(built.get("system") or "")}] + compose.messages(nodes)
        replies = sdk.conversations.fire("before_model", {"conversation": conversation, "messages": messages,
                                                           "tools": tools, "step": step})
        for reply in replies:
            if isinstance(reply, dict) and isinstance(reply.get("messages"), list) and reply["messages"]:
                messages = reply["messages"]                     # the last one wins
        return messages, tools, names, seen, noted

    def _new_input(self, sdk, conversation, seen):
        """Did the person say something (a UserSaid not from a hook, or a CommandRun shown to the
        model) after the node the model's messages were read up to? Checked before a text-only
        reply ends the turn, so words typed while the last answer streamed are not left unanswered."""
        nodes = sdk.conversations.read(conversation)
        ids = [n["id"] for n in nodes]
        if seen not in ids:
            return False
        for n in nodes[ids.index(seen) + 1:]:
            body = n.get("body") or {}
            if n["kind"] == "UserSaid" and not body.get("hook"):
                return True
            if n["kind"] == "CommandRun" and body.get("show_to_model", True):
                return True
        return False

    def _model(self, sdk, conversation, messages, tools, profile, state):
        """Step 3: stream the model's reply, publish it, and append ModelSaid.

        ModelSaid keeps the model's reasoning (body "reasoning") for the person to see; it is never
        sent back to the model. A backend's opaque "replay" (e.g. signed thinking blocks) is kept as
        body "replay" and goes back on that assistant message. Its "model" and "stop" are what the backend said ("" when it said nothing)."""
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
        body = {"text": full, "tool_calls": calls if not interrupted else [], "usage": usage, "interrupted": interrupted,
                "reasoning": reasoning, "model": model, "stop": stop}
        if done is not None and not interrupted and done.get("replay") is not None:
            body["replay"] = done["replay"]              # the backend's opaque data for this turn (signed thinking)
        node = sdk.conversations.act(conversation, "ModelSaid", body)
        yield self._publish(sdk, conversation, {"type": "node", "node": node})
        return node

    def _tools(self, sdk, conversation, calls, names, state):
        """Step 4: append ToolCalled for each call, veto through before_tool, run the batch, append ToolAnswered."""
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
            for call, answer in zip(calls, answers):
                node, event = self._answer(sdk, conversation, call, answer)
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
                box, sep, name = address.partition("#")   # "mcp.tools#mcp__docs__search": a toolbox's tool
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

    def _end(self, sdk, conversation, reason, detail):
        """Append TurnEnded; the one thing that must happen however the turn went."""
        body = {"reason": reason}
        if detail:
            body["detail"] = detail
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
            nodes = sdk.conversations.read(conversation)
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
        """Take the conversation for one turn; Failed "busy" when this agent already runs one on it."""
        state = {"stop": False, "step": 0, "turn": None, "profile": profile, "model": None, "threads": set()}
        with self._lock:
            if conversation in self._turns:
                raise sdk.Failed("a turn is already running in this conversation", "busy", retryable=True)
            self._turns[conversation] = state
        return state

    def _close(self, conversation):
        with self._lock:
            self._turns.pop(conversation, None)

    def _exclusive(self, sdk):
        """The addresses of the tool members marked exclusive."""
        return {m["name"] for m in sdk.kinds.list("tool") if (m.get("meta") or {}).get("exclusive")}

    def _publish(self, sdk, conversation, event):
        try:
            sdk.conversations.publish(conversation, event)
        except sdk.Failed as exc:
            sdk.log.warning(f"agent: could not publish {event.get('type')}: {exc}")
        return event

    def _setting_int(self, key, default):
        try:
            value = int(self.settings.get(key, default))
        except (TypeError, ValueError):
            return default
        return value if value > 0 else default

    # --- the compaction hook -----------------------------------------------------------------------

    @capability("agent", kind="hook", points=["before_model"], order=10, label="compact a long transcript")
    def compact(self, sdk, event: dict) -> dict | None:
        """Before the model is called: when the messages exceed context_limit, or three quarters of what the
        turn's model can read when that is less, summarize the oldest half.

        Appends Compacted{summary, covers} to the conversation (the old nodes stay; read() folds
        them) and returns the shortened messages.

        Args:
            event: {"point": "before_model", "conversation", "messages", "tools", "step"}.

        Returns:
            {"messages": the shortened list} when it compacted, else None.
        """
        conversation, messages = event.get("conversation"), event.get("messages") or []
        if not conversation or compose.tokens(messages) <= self._limit(sdk, conversation):
            return None
        return self._compact(sdk, conversation, messages)

    def _limit(self, sdk, conversation):
        """The rough token count to compact above: the setting, or less when the turn's model reads less."""
        limit, state = self._setting_int("context_limit", 60000), self._turns.get(conversation) or {}
        if "context" not in state:                       # asked once a turn: a backend may go to its provider for this
            try:
                profiles = sdk.llm.profiles()
                p = profiles.get(state.get("profile")) or next((v for v in profiles.values() if v["default"]), {})
                state["context"] = next((int(m["context"]) for m in sdk.llm.models()
                                         if (m["backend"], m["id"]) == (p.get("backend"), p.get("model"))), 0)
            except (sdk.Failed, TypeError, ValueError):
                state["context"] = 0                     # not known: the setting alone decides
        return min(limit, state["context"] * 3 // 4) if state["context"] > 0 else limit

    def _compact(self, sdk, conversation, messages):
        """Fold the older half of what came before this turn into a Compacted node; None when there is too little."""
        nodes = sdk.conversations.read(conversation)
        phase = sdk.conversations.phase(conversation)
        if phase["turn_open"]:                           # only what came before this turn
            nodes = [n for n in nodes if n["id"] != phase["turn"] and n["turn"] != phase["turn"]]
        speaking = [n for n in nodes if n["kind"] in compose.SPEAKING]
        if len(speaking) < 2:
            return None                                  # nothing to fold that would leave something behind
        last = speaking[max(1, len(speaking) // 2) - 1]
        if last["kind"] == "Compacted":
            return None                                  # only an earlier summary is old enough: nothing new to fold
        covered = nodes[: nodes.index(last) + 1]
        summary = self._summarize(sdk, covered)          # an earlier summary is in it; the new one starts where that did
        first = covered[0]["body"]["covers"][0] if covered[0]["kind"] == "Compacted" else covered[0]["id"]
        sdk.conversations.act(conversation, "Compacted", {"summary": summary, "covers": [first, last["id"]]})
        system = [m for m in messages[:1] if m.get("role") == "system"]
        return {"messages": system + compose.messages(sdk.conversations.read(conversation))}

    def _summarize(self, sdk, nodes):
        """One llm call: a summary of the nodes' transcript."""
        ask = [{"role": "system", "content": "Summarize the conversation below for someone who will continue it: "
                                             "what was asked, what was done, what was found, what is still open. "
                                             "Be concrete and brief."},
               {"role": "user", "content": compose.transcript(nodes)}]
        text = []
        for ev in sdk.llm.chat(ask, [], ""):
            if ev.get("type") == "done":
                return ev.get("text") or "".join(text)
            if ev.get("type") == "text":
                text.append(str(ev.get("delta") or ""))
        return "".join(text)
