"""The Doer: type a request; a saved command answers it, or a language-model agent writes one that will.

An experiment in another kind of chat, kept apart from the main chat so it is easy to take away. Its page
(pages/index, at /doer) is the Doer's column on the left and, on the right, the scripts, each with the agent that
owns it. Each message goes first to a decision model (the decision plugin's default profile), which reads the
commands' descriptions:

  A. a command fits      its script runs with the message, and what it returns is the answer.
  B. none fits           a new agent (a conversation that starts with nothing but its brief) writes a command - a
                         script in the workspace's scripts folder - and saves it here; then it runs as in A. The
                         next request of that kind is A.

That agent owns the script from then on: one agent, one script. To change a command, the person opens its agent
on the page and talks to it; nothing they say there reaches the main chat. When a command's script changes (an
observer hears the write, and the conversation that made it), the Doer waits for that conversation's turn to end,
then tells the agents whose scripts call it (sdk.scripts.run("<it>", ...) in their text), and the script's own
agent when someone else changed it. Those turns run unattended; their changes go on the same way, at most CASCADE deep and never back to an agent
already told. An agent whose last words wait on the person (a decision model's noul says so) is marked on the
page until the person writes to it.

A command is an ordinary script, `def main(sdk, message)`, so it has the whole SDK: the decision model
(sdk.decision.noul/choice/score), the language model (sdk.llm.ask), the person (sdk.dialog.ask) and the other
commands (sdk.scripts.run). It runs on the person's own chain: what it asks for reaches them. In the plugin's
storage, commands.json lists the commands ({name: {script, description, owner, hash, made, changed, runs}}) and
log.json is the column. The agents' conversations are tasks with no parent (meta doer: True), so neither the main
chat nor its Tasks panel lists them.
"""

import hashlib
import json
import re
import threading
import time

from kernel import Plugin, capability, observe

KEEP = 200                     # entries the column keeps
WAIT = 30 * 60                 # seconds the Doer waits for a new agent's first turn to end
SHOWN = 6000                   # characters of a changed script an agent is shown
OUTPUT_CAP = 100_000           # characters of a command's answer the column keeps
CASCADE = 3                    # how far a change is passed on: agents told, one after another
NEEDS = 0.5                    # the noul "it waits on the person" at or above which an agent is marked
TICK = 1                       # seconds between the ticks that look at the turns that ended
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
CALLS = re.compile(r"""scripts\.run\(\s*["']([^"']+)["']""")
NONE = "none"                  # the choice that no command fits; no command may be called it
SKILL = "use-decision-models"

BRIEF = """[You are an agent of the Doer: a page where the person types requests, and saved commands answer them. A \
command is a script in the workspace's scripts folder whose entry is `def main(sdk, message)`: it gets the person's \
message as they typed it, does the work, and returns what to show them (Markdown text; a dict or a list is shown as \
JSON). A decision model picks the command for each message; when none fits, the request comes to a new agent: you.

You own one command, the one you make now, for as long as it lives. The person may come back here to have it \
changed, and the Doer tells you when a script yours calls has changed. Change only your own script: to use another \
command, call it.

1. Look at the commands there are (listed below). To use one, call it from yours with \
sdk.scripts.run("<its script>", message=...)["value"] rather than copying it.
2. Write scripts/<name>.py: a short lowercase name, and a docstring whose first line says what it does. Inside it, \
sdk is the whole SDK: sdk.net.http for the web, sdk.fs for files, sdk.decision.noul/choice/score for quick \
judgments, sdk.llm.ask(prompt, system="") when it needs words a script cannot compute (a summary, a reply, sense \
made of free text), sdk.dialog.ask to ask the person something (a value to type, a choice), and sdk.scripts.run \
to call another command. Read what you need out of `message` with code or a decision model, so it works for the \
other ways the person may say the same thing. Each run is a fresh process with 60 seconds, unless the file says \
`timeout = <seconds>` at the top. Secrets (a card number, a password) come only through sdk.dialog.ask, straight \
into the code that uses them: never into a model's state or prompt, never printed or returned.
3. Try it with run_python: sdk.scripts.run("<name>.py", message="...")["value"] - but only if it only reads. One \
that sends, buys, posts, deletes or changes anything you do not run: the Doer runs it once you are done, where the \
person sees it.
4. Save it, with run_python: sdk.doer.save(name="<name>", description="...", script="<name>.py"). The description \
is what the decision model matches messages against: say in one line which requests it answers, not how it works. \
Save again whenever what it answers changes.
5. End your turn with a sentence on what the command does. The Doer then runs it with the person's message and \
shows them the answer; your own words are shown only if you saved nothing.

If the request is not one a script should answer (a one-off question, a remark), save nothing: end your turn with \
the answer itself, which the person sees as it is. If you need something from the person first, end your turn with \
the question: the page marks you, and they answer here.]"""

TOLD = ("[From the Doer, not the person: {what} Its text now:\n\n```python\n{text}\n```\n\nCheck that your script "
        "({mine}) still works with it - try it only if yours only reads - and change yours if it must. If nothing "
        "needs doing, say so in a line. Nobody is watching this turn: what would need the person is refused, so if "
        "you need them, end your turn with the question.]")


class Doer(Plugin):
    name = "doer"
    description = "A chat of commands: saved scripts answer requests; language-model agents write and keep them."
    requires = ["agent", "conversations"]
    storage = True
    settings = {
        "threshold": {"type": "integer", "default": 60,
                      "description": "How sure, in percent, the decision model must be that a command fits before the "
                                     "Doer runs it; below that, a new agent writes a command for it."},
    }

    def on_load(self, sdk):
        self.lock = threading.Lock()
        self.waiting = {}          # conversation -> {"event", "reason", "detail"}: a new agent's first turn
        self.ended_turns = []      # the Doer's conversations whose turn ended, for the next tick
        self.dirty = {}            # command -> the conversation that changed its script ("" for none), for the tick
        self.log = self._read(sdk, "log.json", [])
        self.commands = self._read(sdk, "commands.json", {})
        sdk.timers.every(TICK, "_tick")

    def on_unload(self, sdk):
        with self.lock:
            for w in self.waiting.values():
                w["reason"] = "stopped"
                w["event"].set()

    # --- for the agents, the commands and other plugins ----------------------------------------

    @capability("doer", label="save a Doer command")
    def save(self, sdk, name: str, description: str, script: str) -> str:
        """Save your script as a Doer command, or change it: the Doer runs it when a message asks for what the
        description says. Only a Doer agent saves, and only its own one command.

        Args:
            name: The command's name: lowercase letters, digits, - and _ (up to 40).
            description: Which requests it answers, in one line: what the decision model matches messages against.
            script: Its script in the workspace's scripts folder ("news.py", or "news" for a folder script); its
                entry is main(sdk, message).
        """
        me = str(sdk.context.get("conversation") or "")
        if not me or not self._meta(sdk, me).get("doer"):
            raise sdk.Failed("only a Doer agent saves commands: ask on the Doer page (/doer)", "illegal")
        name = str(name or "").strip().lower()
        if not NAME.match(name) or name == NONE:
            raise sdk.Failed("a command's name is lowercase letters, digits, - and _ (up to 40), and not 'none'",
                             "invalid_argument")
        description = " ".join(str(description or "").split())
        if not description or len(description) > 300:
            raise sdk.Failed("the description is one line of up to 300 characters", "invalid_argument")
        wanted = str(script or "").strip().replace("\\", "/").removeprefix("scripts/").rstrip("/")
        found = next((s for s in sdk.scripts.list() if s["name"] in (wanted, wanted + ".py")), None)
        if found is None:
            raise sdk.Failed(f"there is no script {wanted!r} in the scripts folder", "not_found")
        if found["error"]:
            raise sdk.Failed(f"{found['name']} can't be run: {found['error']}", "invalid_argument")
        if "main" not in found["functions"]:
            raise sdk.Failed(f"{found['name']} has no main(sdk, message)", "invalid_argument")
        with self.lock:
            was = self.commands.get(name) or {}
            mine = next((n for n, c in self.commands.items() if c["owner"] == me), None)
        if was and was["owner"] != me:
            raise sdk.Failed(f"the command {name} belongs to another agent: pick another name, or call it from "
                             f"yours with sdk.scripts.run", "illegal")
        if mine and mine != name:
            raise sdk.Failed(f"you own the command {mine} already: one agent, one command. Change that one",
                             "illegal")
        now = time.time()
        with self.lock:
            self.commands[name] = {"script": found["name"], "description": description, "owner": me,
                                   "hash": self._hash(sdk, found["name"]), "made": was.get("made") or now,
                                   "changed": now, "runs": was.get("runs") or 0}
            self._write(sdk, "commands.json", self.commands)
        sdk.conversations.title(me, name)
        return f"Saved the command {name} ({found['name']}){': changed' if was else ''}. The Doer runs it from now on."

    @capability("doer", label="list the Doer's commands")
    def list_commands(self, sdk) -> list:
        """The commands saved: [{name, description, script, runs}]."""
        with self.lock:
            return [{"name": n, "description": c["description"], "script": c["script"], "runs": c.get("runs") or 0}
                    for n, c in sorted(self.commands.items())]

    # --- the page: the column ------------------------------------------------------------------

    @capability("doer", kind="page")
    def history(self, sdk) -> dict:
        """The column, oldest first: {entries: [{id, at, message, state, step, how, command, jev, output, printed,
        error, task}]}. state is working, done or failed; how is ran, made or answered; task is the agent that
        wrote the command or answered."""
        with self.lock:
            return {"entries": [dict(e) for e in self.log]}

    @capability("doer", kind="page")
    def say(self, sdk, message: str) -> int:
        """The person's message: put in the column and answered on a thread of the Doer's. Its entry's id."""
        message = str(message or "").strip()
        if not message:
            raise sdk.Failed("say something first", "invalid_argument")
        with self.lock:
            number = (self.log[-1]["id"] + 1) if self.log else 1
            self.log.append({"id": number, "at": time.time(), "message": message, "state": "working",
                             "step": "Reading it", "how": "", "command": "", "jev": "", "output": "", "printed": "",
                             "error": "", "task": ""})
            del self.log[:-KEEP]
            self._write(sdk, "log.json", self.log)
        sdk.threading.start("_work", {"entry": number})
        return number

    @capability("doer", kind="page")
    def clear(self, sdk) -> None:
        """Empty the column (the commands stay)."""
        with self.lock:
            self.log = [e for e in self.log if e["state"] == "working"]
            self._write(sdk, "log.json", self.log)

    # --- the page: the agents ------------------------------------------------------------------

    @capability("doer", kind="page")
    def agents(self, sdk) -> list:
        """The panel's list, newest first: every command with its agent, then the agents without one that work or
        wait on the person. [{conversation, title, command, description, script, runs, uses, running, needs}]:
        uses are the commands its script calls."""
        with self.lock:
            commands = {c["owner"]: (n, dict(c)) for n, c in self.commands.items()}
        names = {c["script"]: n for _, (n, c) in commands.items()}
        active = set(sdk.agent.active())
        out = []
        for conv in reversed(sdk.conversations.list(kind="task", meta={"doer": True})):
            cid, meta = conv["conversation"], conv["meta"]
            name, command = commands.get(cid, ("", {}))
            running, needs = cid in active, bool(meta.get("needs"))
            if not name and not running and not needs:
                continue
            uses = sorted({names[s] for s in self._calls(sdk, command["script"]) if s in names}) if name else []
            out.append({"conversation": cid, "title": conv["title"], "command": name,
                        "description": command.get("description", ""), "script": command.get("script", ""),
                        "runs": command.get("runs", 0), "uses": uses, "running": running, "needs": needs})
        return out

    @capability("doer", kind="page")
    def transcript(self, sdk, conversation: str) -> dict:
        """One agent's conversation, as the panel draws it: {title, command, running, needs, items}: items are
        {who: you | doer | agent | tool | note, text, brief?}, oldest first (the newest 300 nodes)."""
        meta = self._doer(sdk, conversation)
        items = []
        for node in sdk.conversations.tail(conversation, 300)["nodes"]:
            body, kind = node.get("body") or {}, node["kind"]
            if kind == "UserSaid" and not body.get("hook"):
                item = {"who": "doer" if body.get("from") else "you", "text": str(body.get("text") or "")}
                if len(str(body.get("preface") or "")) > 100:          # the first message's brief, not a note's label
                    item["brief"] = str(body["preface"])
                items.append(item)
            elif kind == "ModelSaid" and (body.get("text") or "").strip():
                items.append({"who": "agent", "text": body["text"].strip()})
            elif kind == "ToolCalled":
                items.append({"who": "tool", "text": str(body.get("tool") or "")})
            elif kind == "TurnEnded" and body.get("reason") not in (None, "completed"):
                items.append({"who": "note", "text": f"The turn ended: {body['reason']}"
                              + (f" - {body['detail']}" if body.get("detail") else "")})
        with self.lock:
            command = next((n for n, c in self.commands.items() if c["owner"] == conversation), "")
        return {"title": sdk.conversations.info(conversation)["title"], "command": command,
                "running": conversation in sdk.agent.active(), "needs": bool(meta.get("needs")), "items": items}

    @capability("doer", kind="page", shared=True)
    def follow(self, sdk, conversation: str):
        """What happens in one agent's conversation: {type: "ready"}, then "changed" (read again), "text" {delta}
        as the model writes, "done" when a turn ends."""
        self._doer(sdk, conversation)
        yield {"type": "ready"}
        for item in sdk.conversations.follow(conversation):
            kind = item.get("type")
            if "kind" in item:
                yield {"type": "changed"}
            elif kind == "text":
                yield {"type": "text", "delta": str(item.get("delta") or "")}
            elif kind == "done":
                yield {"type": "done"}

    @capability("doer", kind="page")
    def send(self, sdk, conversation: str, text: str) -> None:
        """The person's words to an agent: its mark and any change passed on to it are cleared, and it works."""
        self._doer(sdk, conversation)
        text = str(text or "").strip()
        if not text:
            raise sdk.Failed("say something first", "invalid_argument")
        with sdk.scope(conversation=conversation, turn=None, call=None):
            sdk.conversations.set(conversation, "needs", None)
            sdk.conversations.set(conversation, "cascade", None)
            sdk.conversations.act(conversation, "UserSaid", {"text": text})
            sdk.agent.wake(conversation)

    @capability("doer", kind="page")
    def halt(self, sdk, conversation: str) -> None:
        """Stop an agent's turn."""
        self._doer(sdk, conversation)
        sdk.agent.stop(conversation)

    @capability("doer", kind="page")
    def drop(self, sdk, conversation: str) -> None:
        """Delete an agent: its command, its script and its conversation."""
        self._doer(sdk, conversation)
        with self.lock:
            name = next((n for n, c in self.commands.items() if c["owner"] == conversation), "")
            command = self.commands.pop(name, None)
            self._write(sdk, "commands.json", self.commands)
        if command:
            try:
                sdk.fs.delete(f"{sdk.paths.get('scripts')}/{command['script']}")
            except sdk.Failed as exc:
                sdk.log.warning(f"doer: could not delete {command['script']}: {exc}")
        sdk.agent.stop(conversation)
        sdk.conversations.delete(conversation)

    # --- the hook, and the tick after it ---------------------------------------------------------

    @capability("doer", kind="hook", points=["TurnEnded"], label="hear a Doer agent's turn end")
    def ended(self, sdk, event: dict) -> None:
        """A turn ended: when it was a Doer agent's, the thread waiting on its first turn goes on, and the next
        tick looks at what it changed and whether it waits on the person."""
        conversation = event.get("conversation")
        if not self._meta(sdk, conversation).get("doer"):
            return
        body = (event.get("node") or {}).get("body") or {}
        with self.lock:
            self.ended_turns.append(conversation)
            w = self.waiting.get(conversation)
            if w:
                w["reason"] = str(body.get("reason") or "completed")
                w["detail"] = str(body.get("detail") or "")
                w["event"].set()

    @observe("fs.write", "fs.write_bytes", "fs.move", "fs.delete", "proc.run")
    def wrote(self, sdk, event):
        """A file changed: when it is a command's script, remember which conversation changed it, for the tick."""
        result = event.get("result")
        if not event["ok"] or not isinstance(result, dict):
            return
        if event["observed"] == "proc.run":
            changed = [c.get("path") for c in result.get("changed") or [] if isinstance(c, dict)]
        else:
            changed = [result.get("path"), result.get("dst")]
        folder = str(sdk.paths.get("scripts")).replace("\\", "/").rstrip("/").lower() + "/"
        with self.lock:
            scripts = {c["script"]: n for n, c in self.commands.items()}
            for path in changed:
                path = str(path or "").replace("\\", "/")
                top = path[len(folder):].split("/")[0] if path.lower().startswith(folder) else ""
                if top in scripts:
                    self.dirty[scripts[top]] = str(event["context"].get("conversation") or "")

    def _tick(self, sdk):
        """Mark each agent whose turn ended if it waits on the person; pass on each script that changed, once the
        turn that changed it is over. On a tick (a chain of its own) rather than in the hook: a cascade woken from
        the turn's chain would make it longer with every agent told."""
        with self.lock:
            ended, self.ended_turns = list(dict.fromkeys(self.ended_turns)), []
            dirty = dict(self.dirty)
        for conversation in ended:
            try:
                self._mark(sdk, conversation)
            except sdk.Failed as exc:
                sdk.log.warning(f"doer: could not judge the last words of {conversation}: {exc}")
        busy = set(sdk.agent.active()) if dirty else set()
        for name, writer in dirty.items():
            if writer and writer in busy:
                continue                                          # still at work: its turn may change it again
            with self.lock:
                if self.dirty.get(name) == writer:
                    del self.dirty[name]
            try:
                self._pass_on(sdk, name, writer)
            except sdk.Failed as exc:
                sdk.log.warning(f"doer: could not pass on the change to {name}: {exc}")

    def _mark(self, sdk, conversation):
        """Mark an agent whose last words wait on the person (a decision model's judgment; a question mark at the
        end without one)."""
        words = self._last_words(sdk, conversation)
        if not words:
            return
        try:
            waits = sdk.decision.noul({"reply": words[-2000:]}, "Does `reply` ask the person a question, or wait for "
                                      "something from them, before it can go on?") >= NEEDS
        except sdk.Failed:
            waits = words.rstrip().endswith("?")
        sdk.conversations.set(conversation, "needs", True if waits else None)

    def _pass_on(self, sdk, name, writer):
        """A command's script was written by a conversation (writer; "" for none): if its text changed, tell its own
        agent (when another changed it) and the agents whose scripts call it, unattended. Not past CASCADE agents
        one after another, nor back to an agent this change already went through."""
        with self.lock:
            commands = {n: dict(c) for n, c in self.commands.items()}
        c = commands.get(name)
        now = self._hash(sdk, c["script"]) if c else ""
        if not now or now == c["hash"]:
            return
        with self.lock:
            if name in self.commands:
                self.commands[name].update(hash=now, changed=time.time())
                self._write(sdk, "commands.json", self.commands)
        path = list(self._meta(sdk, writer).get("cascade") or []) if writer else []
        here = next((n for n, o in commands.items() if o["owner"] == writer), "") if writer else ""
        seen = set(path) | {here}
        if len(path) >= CASCADE:
            return
        text = self._source(sdk, c["script"])
        if c["owner"] != writer:
            self._tell(sdk, c["owner"], path + [here], TOLD.format(
                what=f"your script {c['script']} was changed outside this conversation.", text=text, mine=c["script"]))
            seen.add(name)
        for other, o in commands.items():
            if other in seen or other == name or c["script"] not in self._calls(sdk, o["script"]):
                continue
            self._tell(sdk, o["owner"], path + [here], TOLD.format(
                what=f"the script {c['script']}, which yours calls, was just changed.", text=text, mine=o["script"]))

    def _tell(self, sdk, conversation, path, text):
        """Say something to an agent as the Doer, and wake it, unattended."""
        with sdk.scope(by="agent", conversation=conversation, turn=None, call=None, unattended=True):
            sdk.conversations.set(conversation, "cascade", [p for p in path if p])
            sdk.conversations.act(conversation, "UserSaid", {"text": text, "from": "agent",
                                                             "preface": "[A note from the Doer.]"})
            sdk.agent.wake(conversation)

    # --- the work, on a thread -------------------------------------------------------------------

    def _work(self, sdk, entry):
        """Answer one entry: route it, then run a command or have one written."""
        try:
            route = self._route(sdk, entry)
            self._update(sdk, entry, jev=route["jev"])
            if route["command"]:
                self._run(sdk, entry, route["command"], "ran")
            else:
                self._make(sdk, entry)
        except sdk.Failed as exc:
            self._update(sdk, entry, state="failed", step="", error=str(exc))

    def _route(self, sdk, entry):
        """{command: the one to run, or "" to have one written; jev: what the decision model said}."""
        message = self._entry(entry)["message"]
        with self.lock:
            commands = {n: c["description"] for n, c in self.commands.items()}
        if not commands:
            return {"command": "", "jev": "No commands yet: an agent writes the first."}
        try:
            pick = sdk.decision.choice({"message": message}, "Which command does `message` ask to be run? Pick none "
                                       "when no command does what it asks.",
                                       {**commands, NONE: "none of these: it asks for something else"})
        except sdk.Failed as exc:
            return {"command": "", "jev": f"The decision model could not answer ({exc}): an agent takes it."}
        chosen = pick.get("choice")
        if chosen not in commands:
            return {"command": "", "jev": f"No command fits (none {_pct(pick.get('confidence'))})."}
        try:
            fits = sdk.decision.noul({"message": message, "command": commands[chosen]},
                                     "Does `command` do what `message` asks for?")
        except sdk.Failed as exc:
            return {"command": "", "jev": f"Picked {chosen}, then could not check it ({exc}): an agent takes it."}
        said = f"{chosen}: picked {_pct(pick.get('confidence'))}, fits {_pct(fits)}"
        if fits * 100 >= int(self.settings.get("threshold") or 60):
            return {"command": chosen, "jev": said + "."}
        return {"command": "", "jev": f"Closest is {said}: not enough."}

    def _run(self, sdk, entry, name, how):
        """Run a command with the entry's message, and put its answer in the entry."""
        with self.lock:
            command = dict(self.commands.get(name) or {})
        if not command:
            raise sdk.Failed(f"there is no command {name!r}", "not_found")
        self._update(sdk, entry, command=name, how=how, task=command["owner"], step=f"Running {name}")
        got = sdk.scripts.run(command["script"], message=self._entry(entry)["message"])
        value, printed = got.get("value"), got.get("printed") or ""
        if isinstance(value, str):
            output = value
        elif value is None:
            output, printed = printed, ""
        else:
            output = "```json\n" + json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n```"
        with self.lock:
            if name in self.commands:
                self.commands[name]["runs"] = (self.commands[name].get("runs") or 0) + 1
                self._write(sdk, "commands.json", self.commands)
        self._update(sdk, entry, state="done", step="", output=_cut(output, OUTPUT_CAP) or "(no answer)",
                     printed=_cut(printed, OUTPUT_CAP))

    def _make(self, sdk, entry):
        """Have a new agent write the command, wait for its first turn to end, and run what it saved."""
        message = self._entry(entry)["message"]
        task = sdk.conversations.create("Doer: " + _cut(message, 40), meta={"kind": "task", "doer": True})
        self._update(sdk, entry, task=task, step="An agent is writing a command")
        wait = {"event": threading.Event(), "reason": "", "detail": ""}
        with self.lock:
            self.waiting[task] = wait
        try:
            with sdk.scope(by="agent", conversation=task, turn=None, call=None):
                sdk.conversations.act(task, "UserSaid", {"text": f"The person's request:\n\n{message}", "from": "agent",
                                                         "preface": self._brief(sdk)})
                sdk.agent.wake(task)
            if not wait["event"].wait(WAIT):
                raise sdk.Failed("the agent took over half an hour; open it to see why", "timeout")
        finally:
            with self.lock:
                self.waiting.pop(task, None)
        with self.lock:
            saved = next((n for n, c in self.commands.items() if c["owner"] == task), "")
        if saved:
            self._run(sdk, entry, saved, "made")
            return
        words = self._last_words(sdk, task)
        if wait["reason"] != "completed":
            why = wait["detail"] or words or wait["reason"]
            raise sdk.Failed(f"the agent's turn ended early: {why}", "failed")
        self._update(sdk, entry, state="done", step="", how="answered", output=words or "(it said nothing)")

    def _brief(self, sdk):
        """The preface: the Doer's rules, the commands there are, and the decision-model skill."""
        with self.lock:
            listed = [f"- {n} (scripts/{c['script']}): {c['description']}" for n, c in sorted(self.commands.items())]
        out = [BRIEF, "", "[The commands there are:", *(listed or ["(none yet)"]), "]"]
        try:
            out += ["", "[The skill " + SKILL + ", for using decision models in a script:", "",
                    sdk.skills.use_skill(name=SKILL), "]"]
        except sdk.Failed:
            out += ["", f"[Read the skill {SKILL} (use_skill) before you use a decision model.]"]
        return "\n".join(out)

    def _last_words(self, sdk, conversation):
        """What an agent said last, after the words it answered."""
        for node in reversed(sdk.conversations.tail(conversation, 200)["nodes"]):
            body = node.get("body") or {}
            if node["kind"] == "UserSaid" and not body.get("hook"):
                return ""
            if node["kind"] == "ModelSaid" and (body.get("text") or "").strip():
                return body["text"].strip()
        return ""

    # --- small things ----------------------------------------------------------------------------

    def _meta(self, sdk, conversation):
        if not conversation:
            return {}
        try:
            return sdk.conversations.info(conversation)["meta"]
        except sdk.Failed:
            return {}

    def _doer(self, sdk, conversation):
        """A Doer agent's meta; sdk.Failed for any other conversation (the page reaches only the Doer's)."""
        meta = self._meta(sdk, conversation)
        if not meta.get("doer"):
            raise sdk.Failed("that is not one of the Doer's agents", "not_found")
        return meta

    def _source(self, sdk, script):
        """A script's text ("" when it can't be read); a folder script's main.py."""
        folder = sdk.paths.get("scripts")
        for path in (f"{folder}/{script}", f"{folder}/{script}/main.py"):
            try:
                return _cut(sdk.fs.read(path), SHOWN)
            except sdk.Failed:
                continue
        return ""

    def _hash(self, sdk, script):
        text = self._source(sdk, script)
        return hashlib.sha256(text.encode()).hexdigest()[:16] if text else ""

    def _calls(self, sdk, script):
        """The scripts a script calls by name: {"news.py", "digest", ...} as written, and with .py added."""
        found = set()
        for name in CALLS.findall(self._source(sdk, script)):
            name = name.removeprefix("scripts/").removesuffix("/main.py").rstrip("/")
            found |= {name, name + ".py"}
        return found

    def _entry(self, entry):
        with self.lock:
            return dict(next(e for e in self.log if e["id"] == entry))

    def _update(self, sdk, entry, **changes):
        with self.lock:
            for e in self.log:
                if e["id"] == entry:
                    e.update(changes)
            self._write(sdk, "log.json", self.log)

    def _read(self, sdk, name, empty):
        try:
            got = json.loads(sdk.fs.read(f"{sdk.paths.get('storage')}/{name}"))
        except (sdk.Failed, ValueError):
            return empty
        if name == "log.json" and isinstance(got, list):     # a restart ended what was working
            for e in got:
                if e.get("state") == "working":
                    e.update(state="failed", step="", error="Second Brain restarted while this was being answered")
        return got if isinstance(got, type(empty)) else empty

    def _write(self, sdk, name, value):
        """Write one of the files (under the lock): the page hears the write and reads again."""
        sdk.fs.write(f"{sdk.paths.get('storage')}/{name}", json.dumps(value, ensure_ascii=False, indent=1))


def _cut(text, most):
    text = str(text or "")
    return text if len(text) <= most else text[:most - 3] + "..."


def _pct(p):
    return f"{round((p or 0) * 100)}%"
