"""Part 3 of the tour: the rest of the kernel.

Thirteen short chapters about what keeps the app standing while plugins come,
go, break and misbehave: the order plugins load in, picking up an edited file,
refusing broken code, a plugin that crashes or hangs or is flooded with calls,
code the floor can't see into at startup, dialogs with two answerers or none,
ten approvals at once, calls nested too deep, a restart, and two speed figures.

Each chapter runs on its own Stage (a real floor on a scratch folder) and
checks what happened against what docs/TOUR_PLAN.md §8 expects. The tiny
plugins are written here as text, next to the chapter that uses them; the
larger shared ones (frontend, helper, fancy) are in demos/tour/plugins.
"""
from __future__ import annotations

import statistics
import threading
import time

from common import ALLOWED as Y, ASKED_ALLOWED as YQ, ASKED_REFUSED as NQ, REFUSED as N, Outcome, Stage, Tour, short

from floor import boxes, dialogs, policy


# --- small helpers ----------------------------------------------------------------

def holds(tour: Tour, what: str, condition: bool, evidence: object = "") -> bool:
    """A yes-or-no check: 'what' should be true; when it isn't, say what was seen."""
    return tour.check(what, "yes", "yes" if condition else f"no ({short(evidence)})")


def act(tour: Tour, label: str, out: Outcome, expected: str | None = None) -> Outcome:
    """tour.action, set off from the lines before it by a blank line (so the page renders cleanly)."""
    if tour.lines and tour.lines[-1] != "":
        tour.say()
    return tour.action(label, out, expected)


def step(tour: Tour, what: str, more: str = "") -> None:
    """A line of narration between actions: what happens next, in bold."""
    if tour.lines and tour.lines[-1] != "":
        tour.say()
    tour.say(f"**{what}**{more}")
    tour.say()


def show_plugins(tour: Tour, stage: Stage, names: list[str]) -> None:
    """A table of these plugins as the floor lists them: state, and why."""
    folder = str(stage.workspace / "plugins") + "/"            # left out of the notes: long, and different every run
    rows = []
    for name in names:
        p = stage.plugin(name)
        rows.append([name, p["state"], short(p["error"].replace(folder, ""), 160) or "—"])
    tour.table(["plugin", "state", "the floor's note"], rows)


def together(jobs: list) -> list:
    """Run every job on its own thread, all released at the same moment; their
    results (or the exception each raised) come back in the same order."""
    gate, results = threading.Barrier(len(jobs)), [None] * len(jobs)

    def one(i: int) -> None:
        gate.wait()
        try:
            results[i] = jobs[i]()
        except Exception as e:  # noqa: BLE001 — the caller looks at what came back
            results[i] = e
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return results


def as_you(stage: Stage, method: str, *args: object) -> object:
    """A bare call as the person, for many calls at once: the value, or the error raised.
    (stage.call also gathers the dialogs each call raised, which can't be told apart
    when calls overlap.)"""
    return stage.dispatcher.dispatch(policy.Chain("user"), method, list(args), {})


def order_in_log(stage: Stage, since: int, *endings: str) -> list[str]:
    """Which of these the floor's log shows after line 'since', in the order they appear."""
    found = []
    for line in stage.log_lines()[since:]:
        found += [e for e in endings if line.endswith(e)]
    return found


def plain(name: str, body: str, extra: str = "", imports: str = "") -> str:
    """The text of a minimal plugin: one class named 'name', the class lines in 'extra', the methods in 'body'."""
    head = f"{imports}\nfrom secondbrain import Plugin, capability\n\n\nclass P(Plugin):\n    name = \"{name}\"\n"
    return head.lstrip("\n") + (f"    {extra}\n" if extra else "") + "\n" + body


def method(capability: str, signature: str, *lines: str) -> str:
    """The text of one method offered under a capability."""
    return f"    @capability(\"{capability}\")\n    def {signature}:\n" + "".join(f"        {line}\n" for line in lines) + "\n"


def run(tour: Tour) -> None:
    tour.part("Part 3 — the rest of the kernel")
    tour.say("The \"floor\" is the part of Second Brain that loads plugins, passes calls between them and decides what "
             "needs your approval. This part shows what it does when things change or go wrong: each chapter starts "
             "a real floor on an empty scratch folder, does something to it, and checks the result. Plugins whose "
             "names start with `k_` are tiny ones written for these chapters.")
    for chapter in (load_order, hot_reload, broken_plugins, autoload_off, crash, timeout, busy, cold_start,
                    two_answerers, nobody_answers, parallel_approvals, chain_limit, restart, speed):
        chapter(tour)


# --- 1. load order ------------------------------------------------------------------

K_DB = plain("k_db", method("db", "get(self, sdk, key: str) -> str", "return f\"value of {key}\""))
K_REPORT = plain("k_report", extra="requires = [\"db\"]", body=(
    "    def on_load(self, sdk):\n        self.first = sdk.db.get(\"title\")      # works only if db is already running\n\n" +
    method("report", "title(self, sdk) -> str", "return self.first")))
K_AUDIT = K_REPORT.replace("k_report", "k_audit").replace("\"report\"", "\"audit\"")


def load_order(tour: Tour) -> None:
    tour.scene("1. Load order", "A plugin can say it *requires* something another plugin provides. Here `k_db` provides "
               "\"db\", and two plugins require it: `k_report` and `k_audit` (whose name sorts before `k_db`, to show "
               "the alphabet plays no part). All three files are there when the floor starts. The floor must start "
               "`k_db` first, stop the other two before it stops `k_db`, and bring them back when `k_db` returns.")
    stage = Stage(tour)
    names = ["k_audit", "k_db", "k_report"]
    for name, source in zip(names, (K_AUDIT, K_DB, K_REPORT)):
        stage.put(name, source)
    with stage:
        step(tour, "The floor starts with all three files in place.")
        show_plugins(tour, stage, names)
        tour.check("all three are running", dict.fromkeys(names, "active"), stage.states())
        loaded = order_in_log(stage, 0, *[f"loaded {n} (process, workspace)" for n in names])
        tour.check("k_db was started first (from the floor's log)", "loaded k_db (process, workspace)", loaded[0] if loaded else None)
        act(tour, "report.title — which k_report read from db while it was starting", stage.call("report.title"), Y)

        step(tour, "You unload `k_db`.")
        mark = len(stage.log_lines())
        stage.life.unload("k_db")
        show_plugins(tour, stage, names)
        tour.check("nothing that needs db is left running", dict.fromkeys(names, "pending"), stage.states())
        stopped = order_in_log(stage, mark, *[f"unloaded {n}" for n in names])
        tour.check("k_db was the last of the three to stop (from the floor's log)", "unloaded k_db", stopped[-1] if stopped else None)
        tour.check("both dependents were stopped before it", ["unloaded k_audit", "unloaded k_report"], sorted(stopped[:-1]))
        out = act(tour, "report.title while db is unloaded", stage.call("report.title"), N)
        tour.check("the refusal's code", "unavailable", out.code)

        step(tour, "You load `k_db` again.")
        act(tour, "you ask for k_db to be loaded", stage.load("k_db"), Y)
        show_plugins(tour, stage, names)
        tour.check("the two dependents came back by themselves", dict.fromkeys(names, "active"), stage.states())
        act(tour, "report.title again", stage.call("report.title"), Y)


# --- 2. hot reload --------------------------------------------------------------------

def k_greeter(words: str) -> str:
    return plain("k_greeter", method("greeter", "greet(self, sdk) -> str", f"return \"{words}\""))


def hot_reload(tour: Tour) -> None:
    tour.scene("2. Hot reload", "The floor watches the plugin folders. When a running plugin's file is edited, it waits "
               "until the file has stopped changing, then swaps the old code for the new — no restart. Here the tour "
               "edits `k_greeter` so that it says something different.")
    stage = Stage(tour)
    stage.put("k_greeter", k_greeter("good morning"))
    with stage:
        before = act(tour, "greeter.greet before the edit", stage.call("greeter.greet"), Y)
        tour.check("the old answer", "good morning", before.value)
        step(tour, "The file is edited: \"good morning\" becomes \"good evening\". Nobody tells the floor.")
        started = time.monotonic()                     # time the floor alone, not the writing-up
        stage.put("k_greeter", k_greeter("good evening"))
        seen = stage.wait_for(lambda: stage.call("greeter.greet").value == "good evening", 10)
        took = time.monotonic() - started
        after = act(tour, "greeter.greet after the edit", stage.call("greeter.greet"), Y)
        tour.check("the new answer", "good evening", after.value)
        holds(tour, "the floor noticed by itself within 10 seconds", seen, f"{took:.1f}s")
        tour.say(f"- it took {took:.1f} seconds (the tour's floor looks at the folders every {stage.watch_interval} s; "
                 f"the app looks once a second)")
        tour.check("k_greeter is running", "active", stage.states()["k_greeter"])


# --- 3. broken plugins ------------------------------------------------------------------

K_SYNTAX_FIXED = plain("k_syntax", method("syntax", "hello(self, sdk) -> str", "return \"hello\""))
K_SYNTAX = K_SYNTAX_FIXED.replace("-> str:", "-> str")           # the colon that ends the 'def' line is missing
K_OPENS = plain("k_opens", method("opens", "read(self, sdk, path: str) -> str", "return open(path).read()"))
K_HIDES = plain("k_hides", method("hides", "save(self, sdk, path: str) -> int",
                                  "files = sdk.fs               # the floor can't follow calls made through 'files'",
                                  "return files.write(path, \"x\")[\"bytes\"]"))
K_HEALTHY = plain("k_healthy", method("healthy", "ping(self, sdk) -> str", "return \"pong\""))


def broken_plugins(tour: Tour) -> None:
    tour.scene("3. Broken plugins", "Before any plugin runs, the floor reads its code. Three faulty plugins sit beside a "
               "healthy one: `k_syntax` has a typing mistake (a missing colon), `k_opens` opens a file directly with "
               "`open()` instead of going through the floor, and `k_hides` keeps `sdk.fs` in a variable and calls "
               "through it, so the floor could not tell what the call is. None of them may run, each must get a "
               "reason its author can act on, and the healthy plugin must not notice.")
    stage = Stage(tour)
    for name, source in (("k_syntax", K_SYNTAX), ("k_opens", K_OPENS), ("k_hides", K_HIDES), ("k_healthy", K_HEALTHY)):
        stage.put(name, source)
    with stage:
        tour.table(["plugin", "what is wrong with it"], [
            ["k_syntax", "`def hello(self, sdk) -> str` — the colon at the end of the line is missing"],
            ["k_opens", "`return open(path).read()` — reads a file behind the floor's back"],
            ["k_hides", "`files = sdk.fs` then `files.write(path, \"x\")` — the floor can't tell which call this is"]])
        step(tour, "The floor starts with all four files in place.")
        show_plugins(tour, stage, ["k_syntax", "k_opens", "k_hides", "k_healthy"])
        tour.check("the three faulty plugins are marked failed, the healthy one runs",
                   {"k_healthy": "active", "k_hides": "failed", "k_opens": "failed", "k_syntax": "failed"}, stage.states())
        for name, word in (("k_syntax", "syntax error"), ("k_opens", "open"), ("k_hides", "sdk")):
            reason = stage.plugin(name)["error"]
            holds(tour, f"the reason given for {name} mentions \"{word}\"", word in reason, reason)
        out = act(tour, "opens.read — calling into a refused plugin", stage.call("opens.read", "/etc/hostname"), N)
        tour.check("the refusal's code", "unavailable", out.code)
        act(tour, "healthy.ping", stage.call("healthy.ping"), Y)

        step(tour, "The missing colon in `k_syntax` is put back.")
        stage.put("k_syntax", K_SYNTAX_FIXED)
        fixed = stage.wait_for(lambda: stage.states().get("k_syntax") == "active", 10)
        holds(tour, "the mended plugin loads by itself", fixed, stage.plugin("k_syntax"))
        act(tour, "syntax.hello", stage.call("syntax.hello"), Y)


# --- 4. autoload = False ------------------------------------------------------------------

K_LATER = plain("k_later", extra="autoload = False", body=method("later", "hello(self, sdk) -> str", "return \"here now\""))


def autoload_off(tour: Tour) -> None:
    tour.scene("4. A plugin that waits to be asked", "A plugin can say `autoload = False`: the floor knows about it but "
               "does not start it until someone asks. `k_later` is one.")
    stage = Stage(tour)
    stage.put("k_later", K_LATER)
    with stage:
        show_plugins(tour, stage, ["k_later"])
        tour.check("at startup it is known but not running", "pending", stage.states()["k_later"])
        note = stage.plugin("k_later")["error"]
        holds(tour, "the floor's note says why", "not loaded at startup" in note, note)
        out = act(tour, "later.hello before loading", stage.call("later.hello"), N)
        tour.check("the refusal's code", "unavailable", out.code)
        act(tour, "you ask for k_later to be loaded", stage.load("k_later"), Y)
        tour.check("now it is running", "active", stage.states()["k_later"])
        act(tour, "later.hello after loading", stage.call("later.hello"), Y)


# --- 5. crash -----------------------------------------------------------------------------

# 'platform' is a standard module the validator can't see inside, so this code is
# untrusted (loading it needs a yes) — and through it the plugin reaches os._exit,
# which ends its own process on the spot, mid-call.
K_FRAGILE = plain("k_fragile", imports="from platform import os", body=(
    method("fragile", "ok(self, sdk) -> str", "return \"still here\"") +
    method("fragile", "crash(self, sdk) -> None", "os._exit(3)              # the process dies here, mid-call")))
K_LEANS = plain("k_leans", extra="requires = [\"fragile\"]", body=method("leans", "hello(self, sdk) -> str", "return \"leaning on fragile\""))
K_BYSTANDER = plain("k_bystander", method("bystander", "ping(self, sdk) -> str", "return \"pong\""))


def crash(tour: Tour) -> None:
    tour.scene("5. A plugin that crashes", "Each plugin from your workspace runs in a separate process of its own, so "
               "that when it falls over it falls alone. `k_fragile` has a method that kills its own process in the "
               "middle of a call. `k_leans` requires `k_fragile`; `k_bystander` has nothing to do with either. "
               "(`k_fragile` uses code the floor can't see into, so loading it needs your yes — the frontend plugin, "
               "playing you, gives it.)")
    stage = Stage(tour, plugins=["frontend"])
    names = ["k_bystander", "k_fragile", "k_leans"]
    for name, source in zip(names, (K_BYSTANDER, K_FRAGILE, K_LEANS)):
        stage.put(name, source)
    with stage:
        ours = lambda: {n: stage.states()[n] for n in names}                                           # noqa: E731
        act(tour, "you ask for k_fragile to be loaded", stage.load("k_fragile"), YQ)
        tour.check("all three are running", dict.fromkeys(names, "active"), ours())
        act(tour, "fragile.ok", stage.call("fragile.ok"), Y)

        out = act(tour, "fragile.crash — the plugin's process dies mid-call", stage.call("fragile.crash"), N)
        tour.check("the caller is told the plugin's process ended", "box_exited", out.code)
        holds(tour, "the message says how it ended", "exited with code 3" in out.message, out.message)
        after = {"k_bystander": "active", "k_fragile": "failed", "k_leans": "pending"}
        stage.wait_for(lambda: ours() == after, 10)
        show_plugins(tour, stage, names)
        tour.check("k_fragile is marked failed; k_leans, which requires it, was unloaded and waits; k_bystander runs on", after, ours())
        act(tour, "bystander.ping", stage.call("bystander.ping"), Y)
        act(tour, "you ask for k_fragile to be loaded again", stage.load("k_fragile"), YQ)
        tour.check("k_fragile is back, and k_leans with it", dict.fromkeys(names, "active"), ours())
        act(tour, "leans.hello", stage.call("leans.hello"), Y)


# --- 6. timeout -----------------------------------------------------------------------------

K_SLOW = plain("k_slow", imports="import time", extra="timeout = 1", body=(
    method("slow", "nap(self, sdk, seconds: float) -> float", "time.sleep(seconds)", "return seconds")))


def timeout(tour: Tour) -> None:
    tour.scene("6. A call that takes too long", "A plugin can say how long one call into it may run. `k_slow` says "
               "`timeout = 1` (one second) and has a method that sleeps for as long as it is told. A three-second "
               "sleep must be cut off after about one second, and the stuck process stopped.")
    stage = Stage(tour)
    stage.put("k_slow", K_SLOW)
    stage.put("k_bystander", K_BYSTANDER)
    with stage:
        act(tour, "slow.nap(0.1) — well within the limit", stage.call("slow.nap", 0.1), Y)
        started = time.monotonic()                     # time the call alone, not the writing-up after it
        out = stage.call("slow.nap", 3)
        took = time.monotonic() - started
        act(tour, "slow.nap(3) — three times the limit", out, N)
        tour.check("the refusal's code", "timeout", out.code)
        holds(tour, "the call was cut off after about one second, not three", 0.9 <= took < 2.5, f"{took:.2f}s")
        tour.say(f"- the caller waited {took:.1f} seconds")
        stage.wait_for(lambda: stage.states()["k_slow"] == "failed", 10)
        show_plugins(tour, stage, ["k_slow", "k_bystander"])
        tour.check("k_slow's process was stopped and the plugin marked failed", "failed", stage.states()["k_slow"])
        note = stage.plugin("k_slow")["error"]
        holds(tour, "the floor's note says why", "ran longer than 1s" in note, note)
        act(tour, "bystander.ping", stage.call("bystander.ping"), Y)
        act(tour, "you ask for k_slow to be loaded again", stage.load("k_slow"), Y)
        act(tour, "slow.nap(0.1) on the fresh process", stage.call("slow.nap", 0.1), Y)


# --- 7. busy -----------------------------------------------------------------------------------

def busy(tour: Tour) -> None:
    callers, limit = 200, boxes.MAX_CALLS
    tour.scene("7. Too many callers at once", f"One plugin may run at most {limit} calls at the same time; a caller beyond "
               f"that is turned away at once with the code \"busy\" (which means: try again), instead of queueing without "
               f"end. Here {callers} callers arrive at the same moment, each asking `k_slow` for a 0.3-second nap.")
    stage = Stage(tour)
    stage.put("k_slow", K_SLOW.replace("timeout = 1", "timeout = 30"))
    with stage:
        started = time.monotonic()
        results = together([lambda: as_you(stage, "slow.nap", 0.3)] * callers)
        took = time.monotonic() - started
        served = sum(1 for r in results if r == 0.3)
        turned_away = sum(1 for r in results if getattr(r, "code", "") == "busy")
        other = [short(repr(r)) for r in results if r != 0.3 and getattr(r, "code", "") != "busy"]
        tour.table(["callers", "served", "turned away as \"busy\"", "anything else", "seconds"],
                   [[callers, served, turned_away, len(other), f"{took:.1f}"]])
        tour.check("every caller was either served or told \"busy\"", callers, served + turned_away)
        tour.check("nothing else went wrong", [], other[:5])
        holds(tour, f"some were served, and never more than {limit} at once", 0 < served <= limit, served)
        holds(tour, "some were turned away", turned_away > 0, turned_away)
        tour.check("k_slow is still running afterwards", "active", stage.states()["k_slow"])
        act(tour, "slow.nap(0) after the rush", stage.call("slow.nap", 0), Y)


# --- 8. untrusted code at a cold start ----------------------------------------------------------

def cold_start(tour: Tour) -> None:
    tour.scene("8. Code the floor can't see into, at startup", "`fancy` uses `packaging`, a library from outside Python's "
               "standard library, so the floor cannot check everything it does and needs your yes before running it. "
               "At startup nobody has asked for anything yet, so the floor must not put a question on your screen: it "
               "holds the plugin back and says so. When you ask for it to be loaded, you are asked once; and if you "
               "answer \"Always allow packaging\", the next start loads it without a word.")
    names = ["fancy", "frontend", "helper"]
    with Stage(tour, plugins=names) as stage:
        show_plugins(tour, stage, names)
        tour.check("fancy is held back at startup; the other two run", {"fancy": "pending", "frontend": "active", "helper": "active"}, stage.states())
        note = stage.plugin("fancy")["error"]
        holds(tour, "the floor's note says it needs your approval", note.startswith("needs your approval"), note)
        tour.check("dialogs shown during startup", 0, len(stage._dialogs()))

        stage.answers("always")
        out = act(tour, "you ask for fancy to be loaded, and answer \"Always allow packaging\"", stage.load("fancy"), YQ)
        tour.check("you were asked exactly once", 1, len(out.dialogs))
        tour.check("the button's words: for code, just the library", "Always allow packaging",
                   next((o["label"] for o in out.dialogs[0]["options"] if o["answer"] == "always"), None) if out.dialogs else None)
        tour.check("the library is now on your list of allowed libraries (floor.standing, under \"code\")", ["packaging"],
                   stage.settings().get("floor.standing", {}).get("code", {}).get("allow"))
        act(tour, "fancy.newer(\"1.2\", \"1.10\")", stage.call("fancy.newer", "1.2", "1.10"), Y)

        step(tour, "The floor is stopped and started again on the same data.")
        asked_before = len(stage._dialogs())
        stage.restart()
        show_plugins(tour, stage, names)
        tour.check("fancy loaded by itself this time", dict.fromkeys(names, "active"), stage.states())
        tour.check("dialogs shown during this startup", 0, len(stage._dialogs()) - asked_before)
        act(tour, "helper.newest — helper calling into fancy, now without a question", stage.call("helper.newest", ["1.2", "1.10"]), Y)


# --- 9. dialogs: two answerers, and none ----------------------------------------------------------

class Terminal:
    """A stand-in for a second place a question appears (say, a terminal prompt
    next to the app's window). It shows the question and gives 'answer' after
    'wait' seconds; if it is told meanwhile that someone else answered (cancel),
    it takes the question down and gives no answer."""

    def __init__(self, answer: object = None, wait: float = 0.0) -> None:
        self.answer, self.wait = answer, wait
        self.shown: list[dict] = []               # the dialogs it was shown, as plain data
        self.cancelled: list[str] = []            # ids of the dialogs it was told to take down
        self._taken_down = threading.Event()

    def __call__(self, dialog) -> object:
        self.shown.append(dialog.data())
        self._taken_down.clear()
        told = self._taken_down.wait(self.wait) if self.wait else False
        return None if told else self.answer

    def cancel(self, dialog_id: str) -> None:
        self.cancelled.append(dialog_id)
        self._taken_down.set()

    @property
    def ids(self) -> list[str]:
        return [d["id"] for d in self.shown]


def act_at_terminal(tour: Tour, label: str, out: Outcome, terminal: Terminal, answered: str, expected: str) -> Outcome:
    """Like tour.action, for a floor without the frontend plugin: the dialogs
    written out are the ones the terminal stand-in was shown, and 'answered'
    says in words who answered, or that nobody did."""
    out.dialogs = list(terminal.shown)
    if tour.lines and tour.lines[-1] != "":
        tour.say()
    tour.say(f"**{label}**")
    for d in out.dialogs:
        buttons = "  ".join(f"[{o['label']}]" for o in d["options"])
        body = "\n".join("  " + line for line in d["body"].splitlines())
        tour.block(f"DIALOG ({d['kind']})  {d['title']}\n{body}\n  {buttons}\n  -> {answered}")
    tour.say(f"- result: `{short(out.value, 200)}`" if out.ok else f"- refused (`{out.code}`): {out.message}")
    tour.check(label, expected, out.mark)
    tour.say()
    return out


# A second dialog plugin: slow to answer, and it notes when it is told to take a dialog down.
K_SLOWFRONT = '''import time

from secondbrain import Plugin, capability, dialog


class SlowFront(Plugin):
    name = "k_slowfront"

    def on_load(self, sdk):
        self.taken_down = []

    @dialog
    def show(self, sdk, d: dict):
        if d["kind"] == "cancel":
            self.taken_down.append(d["id"])     # someone else answered: take the dialog off the screen
            return None
        time.sleep(2)                           # a person thinking
        return "no"

    @capability("slowfront")
    def cancelled(self, sdk) -> list:
        return self.taken_down
'''


def two_answerers(tour: Tour) -> None:
    tour.scene("9. Dialogs with two answerers", "A question for you can appear in more than one place at once — the "
               "app's window and a terminal, say. The floor takes the first answer and tells every other place to "
               "take the question down, so that a stale dialog is not left on a screen. Two runs: in the first the "
               "`frontend` plugin answers at once while a slow terminal stand-in is still waiting; in the second a "
               "quick terminal answers while a slow plugin (`k_slowfront`, which would say no after 2 seconds) is "
               "still thinking.")
    with Stage(tour, plugins=["frontend", "helper"]) as stage:
        terminal = Terminal(answer="no", wait=3.0)
        stage.dispatcher.dialogs.add(terminal)
        target = stage.outside / "first" / "a.txt"
        started = time.monotonic()                     # time the call alone, not the writing-up after it
        out = stage.call("helper.save", str(target))
        took = time.monotonic() - started
        act(tour, "helper.save outside the workspace — frontend says \"Allow once\" at once; the terminal would say no after 3 s",
            out, YQ)
        asked = [d["id"] for d in out.dialogs]
        tour.check("the terminal was shown the same dialog", asked, terminal.ids)
        stage.wait_for(lambda: terminal.cancelled == asked, 5)
        tour.check("the terminal was told to take that dialog down", asked, terminal.cancelled)
        holds(tour, "the call did not wait for the slow terminal", took < 2.0, f"{took:.2f}s")
        tour.check("the file was written (the first answer, a yes, is the one that counted)", True, target.exists())
        tour.say()

    stage = Stage(tour, plugins=["helper"])
    stage.put("k_slowfront", K_SLOWFRONT)
    with stage:
        terminal = Terminal(answer="once")
        stage.dispatcher.dialogs.add(terminal)
        target = stage.outside / "second" / "a.txt"
        started = time.monotonic()
        out = stage.call("helper.save", str(target))
        took = time.monotonic() - started
        act_at_terminal(tour, "helper.save again, on a second floor — the terminal says \"Allow once\" at once; k_slowfront would say no after 2 s",
                        out, terminal, "the terminal answers: 'once'", YQ)
        tour.check("the terminal was shown one dialog", 1, len(terminal.shown))
        holds(tour, "the call did not wait for the slow plugin", took < 1.5, f"{took:.2f}s")
        tour.check("the file was written (the terminal's yes counted, not the plugin's later no)", True, target.exists())
        stage.wait_for(lambda: stage.call("slowfront.cancelled").value == terminal.ids, 5)
        tour.check("k_slowfront was told to take that dialog down", terminal.ids, stage.call("slowfront.cancelled").value)


def nobody_answers(tour: Tour) -> None:
    wait = 1.0
    tour.scene("9 (continued). A dialog nobody answers", "If you are away, a question must not wait for ever and must "
               f"never count as a yes. The floor normally waits {dialogs.DIALOG_TIMEOUT / 60:g} minutes; for this chapter "
               f"the wait is set to {wait:g} second. The only answerer is a terminal stand-in that shows the question "
               "and never answers.")
    with Stage(tour, plugins=["helper"]) as stage:
        terminal = Terminal(answer=None, wait=10.0)
        stage.dispatcher.dialogs.add(terminal)
        stage.dispatcher.dialogs.timeout = wait
        target = stage.outside / "unanswered" / "a.txt"
        started = time.monotonic()
        out = stage.call("helper.save", str(target))
        took = time.monotonic() - started
        act_at_terminal(tour, "helper.save outside the workspace, with nobody answering", out, terminal,
                        f"no answer; after {wait:g} second the floor stops waiting", NQ)
        tour.check("the terminal was shown the question", 1, len(terminal.shown))
        tour.check("the request was refused for want of an answer", "unattended", out.code)
        holds(tour, f"the floor gave up after about {wait:g} second", wait * 0.9 <= took < wait + 2.0, f"{took:.2f}s")
        tour.say(f"- the caller waited {took:.1f} seconds")
        tour.check("nothing was written", False, target.exists())
        stage.wait_for(lambda: terminal.cancelled == terminal.ids, 5)
        tour.check("the terminal was told to take the question down", terminal.ids, terminal.cancelled)
        act(tour, "helper.count — the floor is not stuck", stage.call("helper.count", "a b c"), Y)


# --- 10. approvals in parallel ----------------------------------------------------------------------

class Overlap:
    """Counts how many dialogs are in front of the answerers at the same moment,
    by wrapping the one method of the floor every dialog goes through."""

    def __init__(self, floor_dialogs) -> None:
        self.open, self.most, self._lock = 0, 0, threading.Lock()
        inner = floor_dialogs._broadcast

        def counted(dialog, chain):
            with self._lock:
                self.open += 1
                self.most = max(self.most, self.open)
            try:
                return inner(dialog, chain)
            finally:
                with self._lock:
                    self.open -= 1
        floor_dialogs._broadcast = counted


def parallel_approvals(tour: Tour) -> None:
    count = 10
    tour.scene("10. Ten approvals at once", f"{count} requests that each need your approval arrive at the same moment "
               f"({count} saves into {count} different folders outside the workspace). You are one person, so the floor "
               "must show the dialogs one at a time, wait for each answer, and not get stuck. `frontend` records each "
               "dialog it answers, and the tour counts how many dialogs are open at any moment.")
    with Stage(tour, plugins=["frontend", "helper"]) as stage:
        watch = Overlap(stage.dispatcher.dialogs)
        targets = [stage.outside / f"folder{i}" / "a.txt" for i in range(count)]
        started = time.monotonic()
        results = together([lambda t=t: as_you(stage, "helper.save", str(t)) for t in targets])
        took = time.monotonic() - started
        seen = stage._dialogs()
        tour.table(["requests", "dialogs frontend answered", "most dialogs open at once", "files written", "seconds"],
                   [[count, len(seen), watch.most, sum(t.exists() for t in targets), f"{took:.1f}"]])
        tour.check("every request was asked about", count, len(seen))
        tour.check("each dialog was about a different folder", count, len({d["detail"]["args"]["path"] for d in seen}))
        tour.check("never more than one dialog open at a time", 1, watch.most)
        tour.check("every request went through", [], [short(repr(r)) for r in results if isinstance(r, Exception)])
        tour.check("every file was written", count, sum(t.exists() for t in targets))
        holds(tour, "it all finished within a few seconds", took < 10, f"{took:.1f}s")


# --- 11. chain limits -----------------------------------------------------------------------------------

K_PING = plain("k_ping", method("ping", "hit(self, sdk, n: int) -> int", "return sdk.pong.hit(n + 1)       # ... which calls ping.hit again"))
K_PONG = plain("k_pong", method("pong", "hit(self, sdk, n: int) -> int", "return sdk.ping.hit(n + 1)"))
K_TICK = plain("k_tick", method("tick", "down(self, sdk, n: int) -> str", "return \"done\" if n <= 1 else sdk.tock.down(n - 1)"))
K_TOCK = plain("k_tock", method("tock", "down(self, sdk, n: int) -> str", "return \"done\" if n <= 1 else sdk.tick.down(n - 1)"))


def chain_limit(tour: Tour) -> None:
    deep = policy.MAX_DEPTH
    tour.scene("11. Calls nested too deep", f"Plugins may call each other, but only {deep} deep: a longer chain of calls "
               "is cut, so two plugins that call each other for ever cannot hang the app. `k_ping` and `k_pong` do "
               "exactly that. `k_tick` and `k_tock` also call each other, but count down and stop: `tick.down(n)` "
               "makes a chain n plugins long.")
    stage = Stage(tour)
    names = ["k_ping", "k_pong", "k_tick", "k_tock"]
    for name, source in zip(names, (K_PING, K_PONG, K_TICK, K_TOCK)):
        stage.put(name, source)
    with stage:
        act(tour, f"tick.down({deep}) — a chain {deep} plugins long, the longest allowed", stage.call("tick.down", deep), Y)
        out = act(tour, f"tick.down({deep + 1}) — one more", stage.call("tick.down", deep + 1), N)
        tour.check("the refusal's code", "too_deep", out.code)
        started = time.monotonic()                     # time the call alone, not the writing-up after it
        out = stage.call("ping.hit", 1)
        took = time.monotonic() - started
        act(tour, "ping.hit(1) — ping and pong calling each other without end", out, N)
        tour.check("the refusal's code", "too_deep", out.code)
        holds(tour, "it was refused promptly rather than hanging", took < 5, f"{took:.1f}s")
        tour.check("all four plugins are still running", dict.fromkeys(names, "active"), stage.states())
        act(tour, "tick.down(3) afterwards", stage.call("tick.down", 3), Y)


# --- 12. restart ---------------------------------------------------------------------------------------------

def restart(tour: Tour) -> None:
    tour.scene("12. Restart", "What you decided must outlast the app being closed: the approval mode you chose, the "
               "folders you said plugins may always write in, and the commands you said may never run — kept per "
               "capability method, for every plugin. Here you "
               "give one \"always allow\" and one \"always deny\" answer, the floor is stopped and started again on the "
               "same data, and the same two requests are made again. Then you choose lockdown, and the floor is "
               "restarted once more.")
    running = {"frontend": "active", "helper": "active"}
    with Stage(tour, plugins=["frontend", "helper"]) as stage:
        kept, made = stage.outside / "kept", stage.outside / "made"
        stage.answers("always")
        act(tour, "helper.save into a folder outside the workspace, answered \"Always allow fs.write: <that folder>\"",
                    stage.call("helper.save", str(kept / "a.txt")), YQ)
        stage.answers("never")
        act(tour, "helper.run: mkdir, answered \"Always deny proc.run: mkdir\"", stage.call("helper.run", ["mkdir", str(made)]), NQ)
        before = stage.settings()

        step(tour, "First restart.")
        stage.restart()
        tour.check("the plugins are running again", running, stage.states())
        tour.check("the settings are as they were before the restart", before, stage.settings(), show=False)
        tour.table(["setting", "value after the restart"], [[k, short(stage.settings().get(k, "(never set: the default, ask)"), 120)] for k in
                   ("floor.approval_mode", "floor.standing")])
        standing = stage.settings().get("floor.standing", {})
        tour.check("the folder is still on your list (fs.write's allow list)", [str(kept)], standing.get("fs.write", {}).get("allow"))
        tour.check("the denial is still on your list (proc.run's deny list)", ["mkdir"], standing.get("proc.run", {}).get("deny"))
        tour.check("the mode in force (none was ever chosen, so the default)", "ask", stage.call("approvals.mode").value)
        act(tour, "helper.save into the same folder again", stage.call("helper.save", str(kept / "b.txt")), Y)
        act(tour, "helper.run: mkdir again", stage.call("helper.run", ["mkdir", str(made)]), N)
        tour.check("the folder mkdir would have made does not exist", False, made.exists())
        act(tour, "helper.save into a different folder — asked, as before",
                    stage.call("helper.save", str(stage.outside / "other" / "a.txt")), YQ)

        step(tour, "You choose lockdown (tightening is free), and the floor is restarted a second time.")
        act(tour, "helper.switch(\"lockdown\")", stage.call("helper.switch", "lockdown"), Y)
        stage.restart()
        tour.check("the plugins are running again", running, stage.states())
        tour.check("the mode in force is still lockdown", "lockdown", stage.call("approvals.mode").value)
        tour.check("the setting on disk", "lockdown", stage.settings().get("floor.approval_mode"))
        out = act(tour, "helper.save into yet another folder, under lockdown", stage.call("helper.save", str(stage.outside / "third" / "a.txt")), N)
        tour.check("the refusal's code", "lockdown", out.code)
        act(tour, "helper.save into the folder you always allowed — your own rule still holds under your own lockdown",
                    stage.call("helper.save", str(kept / "c.txt")), Y)


# --- 13. speed ---------------------------------------------------------------------------------------------------

K_ECHO = plain("k_echo", imports="import time", body=(
    method("echo", "back(self, sdk, value: int) -> int", "return value") +
    method("echo", "wait(self, sdk, seconds: float) -> float", "time.sleep(seconds)", "return seconds")))


def speed(tour: Tour) -> None:
    calls, callers, rounds, wait = 1000, 64, 5, 0.05
    tour.scene("13. Speed", "Two figures, to compare from one run of the tour to the next. They are information, not a "
               "test: only very loose bounds are checked, so that a slow machine does not fail the tour. `k_echo` runs "
               "in its own process, like every workspace plugin, so each call crosses from the floor to that process "
               "and back.")
    stage = Stage(tour)
    stage.put("k_echo", K_ECHO)
    with stage:
        tour.check("k_echo runs in its own process", "process", stage.plugin("k_echo")["where"])
        for i in range(50):                        # warm up
            as_you(stage, "echo.back", i)
        times, wrong = [], []
        for i in range(calls):
            started = time.perf_counter()
            value = as_you(stage, "echo.back", i)
            times.append((time.perf_counter() - started) * 1000)
            if value != i:
                wrong.append((i, value))
        times.sort()
        median, p95 = statistics.median(times), times[int(len(times) * 0.95)]
        step(tour, f"{calls:,} trivial calls, one after another", " (each sends a number and gets it back):")
        tour.table(["calls", "median", "95 in 100 were faster than", "slowest"],
                   [[f"{calls:,}", f"{median:.2f} ms", f"{p95:.2f} ms", f"{times[-1]:.2f} ms"]])
        tour.check("every call returned the number it was sent", [], wrong[:5])
        holds(tour, "sanity: the median call takes under 50 ms", median < 50, f"{median:.2f} ms")

        started = time.perf_counter()
        results = together([lambda: [as_you(stage, "echo.wait", wait) for _ in range(rounds)]] * callers)
        took = time.perf_counter() - started
        done = sum(len(r) for r in results if isinstance(r, list))
        in_a_row = callers * rounds * wait
        step(tour, f"{callers} callers at once", f", each making {rounds} calls that wait {wait * 1000:.0f} ms inside the plugin:")
        tour.table(["calls", "seconds", "calls per second", "one after another would take"],
                   [[done, f"{took:.2f}", f"{done / took:.0f}", f"{in_a_row:.0f} s"]])
        tour.check("every call came back", callers * rounds, done)
        holds(tour, "sanity: the calls overlapped (faster than one after another)", took < in_a_row, f"{took:.2f}s")
