"""The console: Second Brain on a terminal. It has two jobs: put the kernel's questions (approvals included) to the
person, and run commands.

The kernel lends the terminal to this plugin and calls run() once, on the person's chain; when run() returns, the
app stops. Only run() reads the terminal. A line typed goes to the question open here, if there is one, and is
otherwise a command. A command runs on a thread of ours (the person's chain still, so what it asks says "started by
you"), and run() waits for it to end, unless it asks something: then run() reads the answer. A question answered on
another screen (the web) simply lets go of the next line, so no prompt is left waiting for an answer nobody needs.

A plugin that could not load at startup because nobody was there to say yes (the http plugin's "listen for
connections" on its port, a library nobody has allowed) is loaded from here, on the person's chain, so the question
is put to the person: that is how the web front end comes up on a fresh install.

What it writes is plain ASCII punctuation (render.plain), so it shows on any terminal.

Kind defined here (open: any plugin may offer commands, and any front end may list and run them):
  command   def name(self, sdk, args): run as "/name args" (on the terminal the slash may be left out); returns
            the text to show, args being the text after the name. meta: usage (shown by /help). A command about a
            conversation reads it from sdk.context, which the front end that runs it sets with sdk.scope.
"""

from threading import Event, Lock

from kernel import Plugin, capability, observe

from . import commands, render

PROMPT = "> "
PRESS_ENTER = "(press Enter to go on) > "         # the line being read would show a secret, or hide what is no secret
WAITING = "nobody was there to give it"         # how the kernel says a plugin waits for the person's yes


class Console(Plugin):
    name = "console"
    description = "The terminal: answers the kernel's questions and runs commands (/help lists them)."
    requires = []
    kinds = {
        "command": {
            "description": "A command the person runs by name: on the terminal as /name args, and wherever a front "
                           "end offers commands. def name(self, sdk, args) returns the text to show (args is the text "
                           "after the name). One about a conversation reads it from sdk.context.",
            "params": ["args"],
            "meta": {"usage": ""},
        },
    }

    def on_load(self, sdk):
        self._lock = Lock()             # guards everything below, and keeps what is written in order
        self._question = None           # the question open here: {"id", "dialog", "prompt", "answer", "done", "gone"}
        self._running = None            # the command running on our thread, by name
        self._reading = False           # run() waits at the terminal: its prompt is showing
        self._hidden = False            # ...for a line that does not show as it is typed
        self._free = Event()            # run() may read: no command is running, or one asks something
        self._free.set()
        self._holding = False           # run() holds the terminal
        self._quit = False
        self._look = Event()            # plugins changed: look for one waiting for the person's yes

    def on_unload(self, sdk):
        self._holding = False
        self._let_go()
        self._free.set()
        self._look.set()

    # --- the terminal -------------------------------------------------------------------------------

    @capability("console", kind="repl")
    def run(self, sdk):
        """The terminal's main loop: a line answers the question open here, or is a command; until /quit or the end
        of input."""
        self._holding, self._quit = True, False
        self._look.set()                                  # a plugin may be waiting for the person already
        sdk.threading.start("_load_waiting", {})          # on the person's chain, so a load can ask them
        self.write(sdk, "Second Brain. Chat in your browser: /web says where. /help lists the commands here.")
        try:
            while not self._quit:
                while not self._free.wait(0.5):           # a command is running and asks nothing
                    if sdk.threading.cancelled():
                        return
                with self._lock:
                    self._hidden = hidden = self._secret()
                    prompt = self._prompt()
                    self._reading = True
                try:
                    line = sdk.terminal.read(prompt, hidden=hidden)
                except sdk.Failed as exc:
                    if exc.code == "ended":
                        return
                    raise
                finally:
                    with self._lock:
                        self._reading = False
                self._take(sdk, line)
        finally:
            self._holding = False
            self._let_go()
            self._look.set()

    def _take(self, sdk, line):
        """One line typed: the answer to the question open here, or a command."""
        with self._lock:
            question = self._question
            if self._hidden != self._secret():            # typed at PRESS_ENTER: not an answer, nor a command
                return
        if question is not None and line.strip() != "/quit":     # with its slash it is never an answer
            return self._answer(sdk, question, line)
        name, _, args = line.strip().lstrip("/").partition(" ")
        if not name:
            return
        if name == "quit":                                # here and now: the main loop ends, and with it the app
            self._quit = True
            return self.write(sdk, "bye")
        with self._lock:
            self._running = name
            self._settle()
        try:
            sdk.threading.start("_command", {"name": name, "args": args.strip()})
        except sdk.Failed as exc:                         # no thread to be had: say so; the next line may try again
            with self._lock:
                self._running = None
                self._settle()
            self.write(sdk, f"(/{name} could not start: {exc})")

    def _secret(self):
        """Whether the question open here asks for a secret. (Under the lock.)"""
        return self._question is not None and render.secret(self._question["dialog"].get("schema") or {})

    def _prompt(self):
        """The prompt for the line being read. One that began before a secret was asked for would show it. (Under the lock.)"""
        if self._hidden != self._secret():
            return PRESS_ENTER
        return self._question["prompt"] if self._question else PROMPT

    def _command(self, sdk, name, args):
        try:
            output = self.run_command(sdk, name, args)
        except BaseException as exc:  # noqa: BLE001 - one command going wrong never ends the session
            output = f"/{name}: {exc}"
        try:
            if output:
                self._say(sdk, output)
        finally:
            with self._lock:
                self._running = None
                self._settle()

    def run_command(self, sdk, name, args):
        """Run the command 'name' (a member of the kind "command"); the text to show. The console's own come first."""
        found = sorted((m for m in sdk.kinds.list("command") if m["method"] == name),
                       key=lambda m: (m["plugin"] != "console", m.get("tree") != "bundled", m["name"]))
        if not found:
            return f"/{name} is not a command: the terminal runs commands only. To chat, open the web page (/web says where)"
        try:
            with sdk.scope(by_hand=found[0]["name"]):     # an approval mode then knows that the person typed it
                output = sdk.kinds.call("command", found[0]["name"], {"args": args})
        except sdk.Failed as exc:                         # its own words may name it already ("/plugins lists them")
            return str(exc) if str(exc).startswith(f"/{name}") else f"/{name}: {exc}"
        return "" if output is None else str(output)

    def _settle(self):
        """run() may read while no command runs, or while the one running asks something. (Under the lock.)"""
        if self._running is None or self._question is not None:
            self._free.set()
        else:
            self._free.clear()

    # --- the kernel's questions ---------------------------------------------------------------------

    @capability("console", kind="dialog")
    def ask(self, sdk, dialog):
        """Put a question from the kernel (an approval, a plugin's question) on the terminal; the next line answers it."""
        if dialog.get("kind") == "cancel":
            return self._withdraw(sdk, dialog.get("id"))
        about = dialog.get("detail") or {}
        root = about["chain"]["root"] if isinstance(about.get("chain"), dict) else str(about.get("chain"))
        if (about.get("context") or {}).get("from_node") and root.startswith("the computer "):
            raise sdk.Failed("it is asked on the computer where the work started", "unavailable")      # by the network plugin
        if not self._holding:                            # headless, or the console stopped: leave it to the others
            raise sdk.Failed("the console is not holding a terminal", "unavailable")
        question = {"id": dialog.get("id"), "dialog": dialog, "prompt": render.plain(render.dialog_prompt(dialog)),
                    "answer": None, "done": Event(), "gone": False}
        with self._lock:
            if self._question is not None:               # (the kernel asks one at a time)
                raise sdk.Failed("another question is open on the terminal", "busy")
            self._question = question
            self._settle()
            self.write(sdk, ("\n" if self._reading else "") + "\n".join(render.dialog_text(dialog)))
            if self._reading:                            # its prompt is the one showing now
                self.write(sdk, self._prompt(), end="")
        while not question["done"].wait(0.5):
            if not self._holding:
                break
        if question["gone"] or not question["done"].is_set():
            raise sdk.Failed("the console stopped before it was answered", "unavailable")
        return question["answer"]

    def _answer(self, sdk, question, line):
        """A line typed for the question open here: the answer if it fits, else what to type instead."""
        dialog = question["dialog"]
        if not line.strip():                             # an empty line: declined
            answer = None
        else:
            ok, answer = render.parse_answer(dialog, line)
            why = sdk.dialog.check(dialog, answer) if ok else answer       # the kernel's own check: what fits, it takes
            if why:
                return self.write(sdk, why)              # the question stays; the next read shows its prompt again
        with self._lock:
            if self._question is not question:           # answered elsewhere just now
                return
            self._question = None
            self._settle()
        question["answer"] = answer
        question["done"].set()

    def _withdraw(self, sdk, id):
        """The question was answered on another screen: it lets go of the next line, and the prompt is the usual one."""
        with self._lock:
            question = self._question
            if question is None or question["id"] != id:
                return None
            self._question = None
            self._settle()
            question["done"].set()
            self.write(sdk, ("\n" if self._reading else "") + "(answered elsewhere)")
            if self._reading:
                self.write(sdk, self._prompt(), end="")
        return None

    def _let_go(self):
        """The console is stopping: a question open here is left to the other screens."""
        with self._lock:
            question, self._question = self._question, None
        if question is not None:
            question["gone"] = True
            question["done"].set()

    # --- plugins waiting for the person's yes -------------------------------------------------------

    @observe("plugins")
    def _changed(self, sdk, event):
        """Plugins changed state: look again for one waiting for the person (the thread below does the loading)."""
        self._look.set()

    def _load_waiting(self, sdk):
        """For as long as the terminal is held: load each plugin the kernel could not load because nobody was there to
        say yes, on the person's chain, so the question is put to them. Once per reason: a plugin refused here is tried
        again only after the kernel has (it was edited, or Second Brain restarted)."""
        tried = {}
        while self._holding and not sdk.threading.cancelled():
            if not self._look.wait(1):
                continue
            self._look.clear()
            for p in sdk.plugins.list():
                why = p.get("error") or ""
                waiting = p["state"] == "pending" and why.endswith(WAITING) and tried.get(p["name"]) != why
                tried[p["name"]] = why
                if not waiting or not self._holding:
                    continue
                try:
                    now = sdk.plugins.load(p["name"])            # its entry: refused, it is still pending
                    if now.get("state") != "active":
                        raise sdk.Failed(now.get("error") or now.get("state") or "not loaded", "refused")
                    self._say(sdk, f"(loaded the plugin '{p['name']}')")
                except sdk.Failed as exc:
                    self._say(sdk, f"(the plugin '{p['name']}' is not loaded: {exc}; /plugins enable {p['name']} asks again)")

    # --- the commands -------------------------------------------------------------------------------

    @capability("console", kind="command", usage="[name]")
    def mode(self, sdk, args):
        """Show the approval mode, or change it."""
        return commands.mode(sdk, args)

    @capability("console", kind="command", usage="[enable|disable <name>]")
    def plugins(self, sdk, args):
        """What is running, and why anything isn't; 'disable <name>' turns one off, at every start too, and
        'enable <name>' turns it on (or tries one that isn't running again, asking you if it needs to)."""
        return commands.plugins(sdk, args)

    @capability("console", kind="command", usage="[plugin[.name [value]]]")
    def config(self, sdk, args):
        """Show a plugin's settings, or change one: with no value it is asked for the way its type is
        (y/n, numbered options, a path)."""
        return commands.settings(sdk, args)

    @capability("console", kind="command", usage="[remove <number>]")
    def permissions(self, sdk, args):
        """What you have always allowed and always denied; 'remove <number>' takes one back."""
        return commands.permissions(sdk, args)

    @capability("console", kind="command")
    def help(self, sdk, args):
        """The commands."""
        return commands.help_(sdk, args)

    @capability("console", kind="command")
    def update(self, sdk, args):
        """Bring Second Brain's own code up to date and restart it, after asking you."""
        return "updating, then starting again" if sdk.app.update()["restarting"] else "Second Brain is up to date"

    @capability("console", kind="command")
    def restart(self, sdk, args):
        """Stop Second Brain and start it again."""
        sdk.app.restart()
        return "restarting"

    @capability("console", kind="command")
    def quit(self, sdk, args):
        """Stop Second Brain. (Typed here it stops at once; from elsewhere it asks you first.)"""
        sdk.app.shutdown()
        return "stopping"

    # --- writing --------------------------------------------------------------------------------------

    def _say(self, sdk, text):
        """A line of the console's own: on a line of its own, with the prompt shown again if one was showing."""
        with self._lock:
            self.write(sdk, ("\n" if self._reading else "") + text)
            if self._reading:
                self.write(sdk, self._prompt(), end="")

    def write(self, sdk, text, end="\n"):
        """Everything the console shows goes through here, made plain ASCII punctuation first."""
        sdk.terminal.write(render.plain(text), end=end)
