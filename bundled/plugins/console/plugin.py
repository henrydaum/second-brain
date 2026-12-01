"""The console: Second Brain on a terminal - the REPL, the person's answers to dialogs, notices,
and the basic commands.

The kernel lends the terminal to this plugin and calls run() once, on the person's chain. A plain
line is appended to the current conversation as UserSaid and a turn is started on a thread of the
plugin's own, so the person can keep typing: a line typed mid-turn is appended too and the agent
reads it at its next step (and if it landed after the model's last word, another turn follows). What
the turn does is shown by following the current conversation (conversations.follow), so /switch to
a conversation someone else is driving - a subagent's - shows it as it happens. A line starting
with "/" is a command: a member of the kind "command", run at once, recorded as CommandRun.

What the person sees names conversations by their titles (and /list's numbers), never by id, and
every string written passes through render.plain, so it shows on an ASCII-only terminal.

Kind defined here:
  command   def name(self, sdk, conversation, args): the person types "/name args"; returns the text
            to show. meta: usage (shown by /help), show_to_model (whether the agent sees the CommandRun).
"""

import time
from threading import Lock

from kernel import Plugin, capability

from . import commands, model as model_command, render



class Console(Plugin):
    name = "console"
    description = "The terminal front end: the REPL, dialogs on the terminal, and the basic /commands."
    requires = ["conversations"]
    settings = {
        "current": {"type": "string", "default": "", "description": "The conversation the console shows; it returns to it at the next start."},
        "color": {"type": "boolean", "default": True, "description": "Dim tool lines with terminal colour codes (never on Windows: its classic console shows them as text)."},
        "show_usage": {"type": "boolean", "default": True, "description": "After each turn, one dim line with the tokens it used and how many came from the prompt cache."},
    }
    kinds = {
        "command": {
            "description": "A command the person types as /name args: def name(self, sdk, conversation, args) "
                           "returns the text to show (args is the text after the name). Runs at once, mid-turn "
                           "included, and is recorded in the conversation as CommandRun.",
            "params": ["conversation", "args"],
            "meta": {"usage": "", "show_to_model": True},
        },
    }

    def on_load(self, sdk):
        self.current = None                  # the conversation shown
        self._lock = Lock()
        self._turning = set()                # conversations with a turn thread of ours
        self._following = None               # the conversation the follower thread reads
        self._followed = None                # its follow stream; closing it ends that thread's read
        self._reading = False                # the main loop waits at its prompt
        self._prompt = ""
        self._midline = False                # the last thing written did not end a line
        self._quit = False
        self._dialogs = set()                # dialog ids being asked here
        self._context = None                 # set while run() holds the terminal
        # The classic Windows console shows colour codes as "<-[2m" unless a program turns them on: no colour there.
        self._windows = sdk.paths.get("platform") == "win32"

    # --- the REPL ---------------------------------------------------------------------------------

    @capability("console", kind="repl")
    def run(self, sdk):
        """The terminal's main loop: plain lines go to the agent, /lines are commands, until /quit or end of input."""
        self._context = True
        self._quit = False
        self.current = None                            # (run again after a reload: start following afresh)
        self.go_to(sdk, self._start_conversation(sdk))
        self.write(sdk, f"Second Brain - {render.short(self.title_of(sdk, self.current), render.LIST_TITLE)}. "
                        "/help lists the commands.")
        sdk.threading.start("_ask_to_load", {})         # on the person's chain, so a load can ask them
        while not self._quit:
            self._prompt = self._prompt_for(sdk)
            self._reading = True
            try:
                line = sdk.terminal.read("" if self._busy() else render.plain(self._prompt))
            except sdk.Failed as exc:
                if exc.code == "ended":
                    break
                raise
            finally:
                self._reading = False
            self._midline = False
            if line.strip():
                try:
                    self.handle(sdk, line)
                except sdk.Failed as exc:                 # one line going wrong never ends the session
                    self.write(sdk, f"({exc})")
        self._follow(sdk, None)

    def handle(self, sdk, line):
        """One line: a /command, or words for the agent."""
        c = self.current
        with sdk.scope(by="user", frontend="console", conversation=c):
            if line.startswith("/"):
                self._command(sdk, c, line)
            else:
                sdk.conversations.act(c, "UserSaid", {"text": line})
                self._start_turn(sdk, c)

    def _command(self, sdk, c, line):
        name, _, args = line[1:].strip().partition(" ")
        args = args.strip()
        found = sorted((m for m in sdk.kinds.list("command") if m["method"] == name),
                       key=lambda m: m.get("tree") != "bundled")      # a workspace /quit never replaces the console's
        if not found:
            self.write(sdk, f"no command /{name}; /help lists them")
            return
        member = found[0]
        try:
            output = sdk.kinds.call("command", member["name"], {"conversation": c, "args": args})
            output = "" if output is None else str(output)
        except sdk.Failed as exc:
            output = f"/{name}: {exc}"
        if output:
            self.write(sdk, output)
        if name == "config" and " " in args.strip() and commands.secret(sdk, args.split(" ", 1)[0]):   # typed after it: not kept
            args = args.split(" ", 1)[0] + " (not kept)"
        record = {"command": name, "args": args, "output": output,
                  "show_to_model": bool(member["meta"].get("show_to_model", True))}
        try:
            sdk.conversations.act(c, "CommandRun", record)
        except sdk.Failed as exc:
            sdk.log.warning(f"console: could not record /{name} in {c}: {exc}")

    def title_of(self, sdk, conversation):
        """The conversation's title, for showing; "this conversation" when it cannot be read."""
        try:
            for r in sdk.conversations.list():
                if r["conversation"] == conversation:
                    return r.get("title") or "New conversation"
        except sdk.Failed:
            pass
        return "this conversation"

    def _start_conversation(self, sdk):
        """The conversation of the last session, if it is still there; a new one if not."""
        remembered = sdk.config.read("current")
        if remembered and any(r["conversation"] == remembered for r in sdk.conversations.list()):
            return remembered
        return sdk.conversations.create("")

    def go_to(self, sdk, conversation):
        """Show another conversation from now on, and remember it for the next start."""
        old = self.current
        self.current = conversation
        sdk.config.write("current", conversation)
        if conversation != old:
            self._follow(sdk, conversation)

    def _prompt_for(self, sdk):
        return render.prompt(self.title_of(sdk, self.current))

    # --- turns, on threads of our own -------------------------------------------------------------

    def _busy(self):
        with self._lock:
            return self.current in self._turning

    def _start_turn(self, sdk, c):
        """Start a turn thread for c unless one runs; a running one picks the new words up itself."""
        with self._lock:
            if c in self._turning:
                return
            self._turning.add(c)
        try:
            sdk.threading.start("_turns", {"c": c})
        except sdk.Failed:                             # no thread to be had: say so, and let the next line try again
            with self._lock:
                self._turning.discard(c)
            raise

    def _turns(self, sdk, c):
        try:
            while True:
                with sdk.scope(by="user", frontend="console", conversation=c):
                    try:
                        for _event in sdk.agent.turn(c):       # the follower shows it; here we only drive it
                            pass
                    except sdk.Failed as exc:
                        self.write(sdk, f"[{render.short(self.title_of(sdk, c))}] the turn could not run: {exc}")
                        with self._lock:
                            self._turning.discard(c)
                        return
                    with self._lock:                          # decided under the lock handle() checks
                        if not self._unanswered(sdk, c):
                            self._turning.discard(c)
                            return
        except BaseException as exc:  # noqa: BLE001 - a thread of ours must not die loudly (also: the plugin stopped)
            try:
                sdk.log.error(f"console: the turn thread for {c} ended: {exc!r}")
            except BaseException:  # noqa: BLE001
                pass
            with self._lock:
                self._turning.discard(c)

    def _unanswered(self, sdk, c):
        """Whether the person said something after the turn ended (typed just as it closed). Words typed
        while it ran are the agent's to pick up: it reads them before it ends a turn."""
        for node in reversed(sdk.conversations.read(c)):
            if node["kind"] == "TurnEnded":
                return False
            if node["kind"] == "UserSaid" and not node["body"].get("hook"):
                return True
        return False

    # --- showing the current conversation ---------------------------------------------------------

    def _follow(self, sdk, c):
        """Show conversation c from now on (None: none); whoever followed the one before stops at once."""
        with self._lock:
            old, self._followed, self._following = self._followed, None, c
        if old is not None:
            old.close()                               # its follower thread's read ends
        if c is not None:
            sdk.threading.start("_show", {"c": c})

    def _show(self, sdk, c):
        thinking = []                                 # the model's reasoning so far, shown as one line once it ends
        try:
            stream = sdk.conversations.follow(c)
            with self._lock:                          # still the one to show, and nobody shows it yet? then it is ours
                if self._following != c or self._followed is not None:
                    return stream.close()
                self._followed = stream
            for item in stream:
                if self._following != c:
                    break
                kind = item.get("type")
                if kind == "reasoning":
                    thinking.append(str(item.get("delta") or ""))
                    continue
                if thinking:
                    self.write(sdk, ("\n" if self._midline else "") + render.dim(render.reasoning("".join(thinking)),
                                                                               self._color()))
                    thinking = []
                if kind == "text":
                    self.write(sdk, str(item.get("delta") or ""), end="")
                elif kind == "tool_call":
                    self.write(sdk, render.dim(render.tool_call(item), self._color()))
                elif kind == "tool_result":
                    self.write(sdk, render.dim(render.tool_result(item), self._color()))
                elif kind == "hook_failed":
                    self.write(sdk, ("\n" if self._midline else "") + render.dim(render.hook_failed(item), self._color()))
                elif kind == "done":
                    self._done(sdk, item)
        except BaseException as exc:  # noqa: BLE001 - the follower ends; the console goes on (or has stopped)
            if self._following == c:
                try:
                    sdk.log.warning(f"console: stopped following {c}: {exc!r}")
                except BaseException:  # noqa: BLE001
                    pass

    def _done(self, sdk, item):
        if self._midline:
            self.write(sdk, "")
        if item.get("reason") not in (None, "completed"):
            detail = f" - {item['detail']}" if item.get("detail") else ""
            self.write(sdk, render.dim(f"(turn ended: {item['reason']}{detail})", self._color()))
        usage = render.usage(item.get("usage"))
        if usage and self._show_usage(sdk):
            self.write(sdk, render.dim(usage, self._color()))
        if self._reading:                             # the prompt was left off while the turn ran
            self.write(sdk, self._prompt, end="")
            self._midline = True

    @staticmethod
    def _show_usage(sdk):
        try:
            return bool(sdk.config.read("show_usage"))
        except sdk.Failed:
            return False

    def _ask_to_load(self, sdk):
        """While the REPL runs: a plugin the kernel could not load on its own for want of the person's
        yes (code it can't see inside - libraries nobody has allowed yet) is loaded from here, on the
        person's chain, so the approval is put to them. Asked again only after the kernel has tried
        on its own once more (the plugin was edited, or Second Brain restarted)."""
        seen = {}
        while not self._quit and self._context:
            time.sleep(2)
            if not self._reading or self._busy():        # not before the main loop reads (the newest read gets the
                continue                                 # line), nor mid-turn: the agent may be loading it itself
            for p in sdk.plugins.list():
                why = p.get("error") or ""
                fresh = p["state"] == "pending" and why.endswith("nobody was there to give it") and seen.get(p["name"]) != why
                seen[p["name"]] = why
                if fresh:
                    try:
                        sdk.plugins.load(p["name"])
                        self._say(sdk, f"(loaded the plugin '{p['name']}')")
                    except sdk.Failed as exc:
                        self._say(sdk, f"(the plugin '{p['name']}' is not loaded: {exc}; /plugins enable {p['name']} asks again)")

    def _say(self, sdk, text):
        """A line of the console's own between prompts."""
        self.write(sdk, ("\n" if self._midline or self._reading else "") + text)   # a prompt may be showing
        if self._reading and not self._busy():
            self.write(sdk, self._prompt, end="")
            self._midline = True

    # --- the kernel's dialogs, and notices -----------------------------------------------------------

    @capability("console", kind="dialog")
    def ask(self, sdk, dialog):
        """Put a question from the kernel (an approval, a plugin's question) on the terminal."""
        if dialog.get("kind") == "cancel":
            if dialog.get("id") in self._dialogs:
                self._dialogs.discard(dialog.get("id"))           # its read still waits: the next line ends it
                self.write(sdk, "(answered elsewhere - press Enter)")
            return None
        if getattr(self, "_context", None) is None:     # not holding the terminal (headless): leave it to others
            raise sdk.Failed("the console is not holding a terminal", "unavailable")
        self._dialogs.add(dialog.get("id"))
        try:
            lines = render.dialog_text(dialog)
            self.write(sdk, ("\n" if self._midline else "") + render.bold(lines[0], self._color()))
            for line in lines[1:]:
                self.write(sdk, line)
            while True:
                line = sdk.terminal.read(render.plain(render.dialog_prompt(dialog)))
                self._midline = False
                if dialog.get("id") not in self._dialogs:
                    return None
                if not line.strip():                    # an empty line: the person declined
                    return None
                ok, answer = render.parse_answer(dialog, line)
                if ok and sdk.dialog.check(dialog, answer):     # the kernel's own check: what fits, it takes
                    ok, answer = False, sdk.dialog.check(dialog, answer)
                if ok:
                    return answer
                self.write(sdk, answer)
        finally:
            self._dialogs.discard(dialog.get("id"))

    @capability("console", kind="frontend")
    def show(self, sdk, event):
        """A notice for a conversation the console is not showing: one line, [its title] and what happened."""
        c = event.get("conversation")
        if c is None or c == self.current or self.current is None or getattr(self, "_context", None) is None:
            return None
        text = render.notice(event)
        if text:
            title = render.short(event.get("title") or self.title_of(sdk, c))
            self.write(sdk, ("\n" if self._midline else "") + f"[{title}] {text}")
            if self._reading and not self._busy():
                self.write(sdk, self._prompt, end="")
                self._midline = True
        return None

    # --- the commands -------------------------------------------------------------------------------

    @capability("console", kind="command", usage="[title]", show_to_model=False)
    def new(self, sdk, conversation, args):
        """Start a new conversation and switch to it."""
        return commands.new(self, sdk, conversation, args)

    @capability("console", kind="command", show_to_model=False)
    def list(self, sdk, conversation, args):
        """The conversations, newest first; * marks the current one."""
        return commands.list_(self, sdk, conversation, args)

    @capability("console", kind="command", usage="<number or title>", show_to_model=False)
    def switch(self, sdk, conversation, args):
        """Go to another conversation, by its /list number or its title (a subagent's too)."""
        return commands.switch(self, sdk, conversation, args)

    @capability("console", kind="command", show_to_model=False)
    def fork(self, sdk, conversation, args):
        """Copy this conversation as it is now into a new one, and switch to the copy."""
        return commands.fork(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[n]")
    def undo(self, sdk, conversation, args):
        """Go back to before your last message (or your last n); with the vcs plugin, the files too."""
        return commands.undo(self, sdk, conversation, args)

    @capability("console", kind="command")
    def redo(self, sdk, conversation, args):
        """Redo the last /undo: the messages come back, and with the vcs plugin the files too."""
        return commands.redo(self, sdk, conversation, args)

    @capability("console", kind="command", usage="<text>", show_to_model=False)
    def title(self, sdk, conversation, args):
        """Name the conversation."""
        return commands.title(self, sdk, conversation, args)

    @capability("console", kind="command")
    def stop(self, sdk, conversation, args):
        """Stop the turn in progress."""
        return commands.stop(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[name]", show_to_model=False)
    def mode(self, sdk, conversation, args):
        """Show the approval mode, or change it."""
        return commands.mode(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[enable|disable <name>]", show_to_model=False)
    def plugins(self, sdk, conversation, args):
        """What is running, and why anything isn't; 'disable <name>' turns one off, at every start too, and
        'enable <name>' turns it on (or tries one that isn't running again, asking you if it needs to)."""
        return commands.plugins(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[plugin[.name [value]]]", show_to_model=False)
    def config(self, sdk, conversation, args):
        """Show a plugin's settings, or change one: with no value it is asked for the way its type is
        (y/n, numbered options, a path), and a secret is never typed after the command."""
        return commands.settings(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[remove <number>]", show_to_model=False)
    def permissions(self, sdk, conversation, args):
        """What you have always allowed and always denied; 'remove <number>' takes one back."""
        return commands.permissions(self, sdk, conversation, args)

    @capability("console", kind="command", show_to_model=False)
    def help(self, sdk, conversation, args):
        """The commands."""
        return commands.help_(self, sdk, conversation, args)

    @capability("console", kind="command", usage="[list | use | add | key | effort | set | remove]", show_to_model=False)
    def model(self, sdk, conversation, args):
        """Which model answers: the profiles, the API keys, effort and parameters (/model shows how)."""
        return model_command.model(self, sdk, conversation, args)

    @capability("console", kind="command", show_to_model=False)
    def quit(self, sdk, conversation, args):
        """Leave Second Brain."""
        self._quit = True
        return "bye"

    # --- small things ------------------------------------------------------------------------------

    def write(self, sdk, text, end="\n"):
        """Everything the console shows goes through here, made plain ASCII punctuation first."""
        text = render.plain(text)
        if not text and not end:
            return
        sdk.terminal.write(text, end=end)
        self._midline = not (text + end).endswith("\n")

    def _color(self):
        return bool(self.settings.get("color", True)) and not getattr(self, "_windows", False)
