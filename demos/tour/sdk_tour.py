"""Part 2 of the tour: every built-in SDK method, called and checked.

The SDK is the only door a plugin or a script has to the world: files, the
network, commands, settings, the person. Here a handful of small scripts
(demos/tour/scripts/sdk_*.py) walk through that door one method at a time. Each
script is started the way any script is — sdk.scripts.run, on a real floor —
and returns rows: [method, what it did, expected, actual, ok]. This module
runs them in order, writes each script's rows into the transcript as a table,
and records every row as a check.

It ends by counting: the floor lists its built-in methods (sdk.info.list), and
the driver has noted every call the floor actually received from the tour's
scripts. A built-in that was never called successfully, or has no row in a
table, fails the tour — so a method added later without a tour line fails too.
"""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from common import Outcome, Stage, Tour, short

PLUGINS = ["frontend", "automode", "tour_objects", "tour_vault", "tour_sample"]
TOKEN = "tour-s3cret-4471"          # the value the person gives tour_vault's secret setting
STAND_IN = "<secret:"               # how a secret looks to everyone but the floor


def run(tour: Tour) -> None:
    tour.part("Part 2 — the SDK tour: every built-in method, called and checked")
    tour.say("Plugins and scripts cannot touch the world directly. Everything they do — read a file, fetch a page, "
             "run a command, ask you a question — is a call on the SDK, which the floor (Second Brain's kernel) "
             "judges and carries out. This part calls **every method the SDK has built in**, from real scripts "
             "running on a real floor, and checks each answer against what was expected.")
    tour.say()
    tour.say("How to read the tables: each row is one call (or a call and a look at its effect). The last column "
             "shows what came back, in code type, with ✅ if it is what the script expected and ❌ if not. "
             "When a call is refused or fails, the script gets a short code instead of an answer, and the table "
             "shows that code: `never` (Second Brain never allows this), `refused` (you said no), `lockdown` "
             "(your lockdown mode said no without asking), `not_found`, `invalid_argument` (the call was "
             "written wrongly), `unavailable` (nothing provides that method), `timeout`. A refusal in a row "
             "with ✅ is a refusal the tour wanted to see.")
    tour.say()
    tour.say("Except where a scene says otherwise, the approval mode is **yolo** (allow without asking), so that "
             "approvals do not interrupt; part 1 covers approvals. The scripts are in demos/tour/scripts/, one per "
             "scene, and read top to bottom like the tables.")

    site = Site()
    with Stage(tour, plugins=PLUGINS, scripts=["sdk_child"]) as stage:
        show = Show(tour, stage)
        try:
            _scenes(tour, stage, show, site)
            _coverage(tour, stage, show)
        finally:
            site.close()


# --- the scenes, in order ---------------------------------------------------------------

def _scenes(tour: Tour, stage: Stage, show: "Show", site: "Site") -> None:
    tour.scene("Setting the stage", "A fresh Second Brain on a scratch data folder, with five small plugins. The "
               "person — you — chooses yolo mode and gives the plugin tour_vault a secret token. Both are done "
               "directly, as you would do them, not by a script.")
    tour.check("the plugins are running", {name: "active" for name in sorted(PLUGINS)}, stage.states())
    tour.say()
    tour.action("you choose the approval mode yolo", stage.call("approvals.set_mode", "yolo"), "✓")
    out = stage.call("config.write", "tour_vault.secret_token", TOKEN)
    tour.check("you store tour_vault's secret token", "✓", out.mark)
    tour.say()
    tour.say("From here on, each scene is one script. The 'frontend' plugin plays you whenever a question comes up.")

    # Scene 1. The log keeps INFO and above by default; for this scene it keeps
    # everything, so that the debug line can be looked for too.
    root_logger, level = logging.getLogger(), logging.getLogger().level
    root_logger.setLevel(logging.DEBUG)
    try:
        show.scene("sdk_basics", "1. Finding your way around (info, paths, log)",
                   "What can be called and how (info), where things are on disk (paths), and writing to Second "
                   "Brain's log. It also shows what a wrong call looks like: a method that does not exist, and "
                   "arguments that do not fit.")
    finally:
        root_logger.setLevel(level)
    tour.say("The four log calls return nothing, so the driver looked in the log file itself:")
    tour.say()
    found = {line.split()[2]: line.split(": ", 1)[1] for line in stage.log_lines("script.sdk_basics: tour-")}
    tour.check("the four lines are in the log file, each at its level",
               {"DEBUG": "tour-debug-line", "INFO": "tour-info-line", "WARNING": "tour-warning-line",
                "ERROR": "tour-error-line"}, found)

    show.scene("sdk_files", "2. Files and folders (fs)",
               "A small tree of files is built in the workspace, read back, searched, moved and deleted; text and "
               "raw bytes both make the round trip. At the end the script goes after Second Brain's own "
               "settings file, which is refused whatever the mode.", outside=str(stage.outside))
    tour.say("Checked by the driver on the disk itself, not through the SDK:")
    tour.say()
    report = stage.outside / "report.txt"
    tour.check("the file written outside the workspace is really there", "written outside the workspace",
               report.read_text() if report.exists() else "(no such file)")
    tour.check("Second Brain's settings file survived untouched: your mode is still in it", "yolo",
               stage.settings().get("floor.approval_mode"))

    show.scene("sdk_net", "3. The network (net)",
               "This machine has no internet, so the driver runs a small web server of its own and the script "
               "talks to that. It fetches, posts, downloads into a file, and meets a missing page and a server "
               "that is not there. Last comes a credential: tour_vault signs in with its secret token without the "
               "token ever being in a plugin's or script's hands.", site=site.url)
    tour.say("What the web server saw, from its own side:")
    tour.say()
    tour.check("it received the real token exactly once, at /login", 1, site.tokens.count(TOKEN))
    tour.check("it never received the stand-in text", [], [t for t in site.tokens if STAND_IN in t])

    show.scene("sdk_proc", "4. Commands (proc)",
               "Running other programs: one that is waited for, one that takes too long, one that fails, and one "
               "that is started in the background, watched and stopped.")

    show.scene("sdk_scripts", "5. Scripts (scripts)",
               "Every scene here is itself a script started with scripts.run. This one runs a second script, "
               "sdk_child.py: with arguments, by another of its functions, and several at once in the background "
               "— collecting their results and stopping one that takes too long.")

    show.scene("sdk_settings", "6. Settings and secrets (config, secrets)",
               "A script has no settings of its own, so the plugin tour_vault plays the owner of two: a plain "
               "greeting and a secret token. Anyone may read the greeting; the token's real value goes to "
               "tour_vault alone. The script also tries three changes it must not make by itself.",
               answers=["no"], token=TOKEN)
    tour.say("Checked by the driver in the settings file:")
    tour.say()
    saved = stage.settings()
    tour.check("the greeting the script wrote, and no new workspace",
               ["changed by a script", None], [saved.get("tour_vault.greeting"), saved.get("floor.workspace")])

    show.scene("sdk_plugins", "7. Plugins (plugins)",
               "Listing and describing plugins, checking a plugin's code before it is loaded (a good file, one "
               "that will not load, one that loads but is not trusted), and unloading, loading and reloading a "
               "running plugin. The plugin counts how often it was asked since it started, which is how a fresh "
               "start shows.")
    tour.check("afterwards every plugin is running again", {name: "active" for name in sorted(PLUGINS)}, stage.states())

    show.scene("sdk_objects", "8. Live objects: handles and streams (stream)",
               "Some things cannot be sent from one plugin to another: an open document, a long list still being "
               "produced. A plugin keeps such a thing and hands out a reference to it (a handle), or gives its "
               "answers a few at a time (a stream). The plugin tour_objects does both. The SDK's two methods "
               "for reading streams, stream.next and stream.close, are normally called for you by a for loop; "
               "the script uses them both ways.")

    show.scene("sdk_approvals", "9. Approval modes (approvals)",
               "The four methods about approval modes. Tightening (to lockdown) needs nobody's permission; "
               "loosening is your decision alone, so the script's request to go back to yolo is put to you — "
               "the frontend plugin answers for you, first no, then yes. The scene ends in the mode ask.",
               answers=["no", "once"], outside=str(stage.outside))
    tour.check("the settings file holds the mode the scene ended in", "ask", stage.settings().get("floor.approval_mode"))
    tour.check("nothing was written during the lockdown", False, (stage.outside / "during_lockdown.txt").exists())

    show.scene("sdk_dialog", "10. Asking you (dialog)",
               "A script may ask you a question and wait for the answer. One question of each kind is asked — "
               "words, a choice, yes or no, a number, a whole number — then two requests for a plain yes or no. "
               "The mode is ask now, so those two reach you as well. The frontend plugin gives the answers the "
               "driver prepared.", answers=["Henry", "txt", False, 1.5, 3, "once", "no"])

    _app(tour, stage, show)


def _app(tour: Tour, stage: Stage, show: "Show") -> None:
    """The last scene is not a table: after each request the driver looks at the floor."""
    tour.scene("11. Stopping and restarting the app (app)",
               "Stopping Second Brain is always your decision: both methods ask you, whatever the approval mode. "
               "A script asks three times. After each, the driver looks at whether the floor was told to stop. "
               "(The scratch floor of this tour is not actually taken down; being told to stop is what is checked.)")
    stage.put_script("sdk_app")
    floor = stage.floor

    stage.answers("no")
    out = show.run("the script asks to restart — you say no", "sdk_app", entry="restart")
    tour.check("app.restart, refused: the script is told so", "refused: refused", out.value)
    tour.check("nothing was told to stop", False, floor.stop_requested)

    stage.answers("once")
    out = show.run("the script asks to shut down — you allow it", "sdk_app", entry="shutdown")
    tour.check("app.shutdown, allowed", "Shutting down.", out.value)
    tour.check("the floor was told to stop, and not to start again", [True, False], [floor.stop_requested, floor.restart])

    stage.answers("once")
    out = show.run("the script asks to restart — this time you allow it", "sdk_app", entry="restart")
    tour.check("app.restart, allowed", "Restarting.", out.value)
    tour.check("the floor was told to stop and start again", [True, True], [floor.stop_requested, floor.restart])
    show.tabled |= {"app.restart", "app.shutdown"}


# --- the count at the end ------------------------------------------------------------------

def _coverage(tour: Tour, stage: Stage, show: "Show") -> None:
    tour.scene("12. Was every built-in method called?",
               "The floor itself is asked for the list of its built-in methods. Beside it the driver lays two "
               "lists of its own: the calls the floor really received from the tour's scripts (and from the tour "
               "plugins working for them) that were carried out, and the methods that have a row in the tables "
               "above. A built-in missing from either fails the tour. (Fewer calls were carried out than received "
               "because many were refused or failed on purpose: those are the rows showing a code.)")
    listed = stage.call("info.list").value or []
    builtin = sorted(m["name"] for m in listed if m["provider"] == "floor")
    by_capability: dict[str, list[str]] = {}
    for name in builtin:
        by_capability.setdefault(name.split(".")[0], []).append(name)
    tour.table(["capability", "methods", "calls the floor received", "carried out"],
               [[cap, ", ".join(n.split(".")[1] for n in names), sum(show.received.get(n, 0) for n in names),
                 sum(show.carried_out.get(n, 0) for n in names)] for cap, names in sorted(by_capability.items())])
    tour.check("built-in methods never called successfully", [], [n for n in builtin if not show.carried_out.get(n)])
    tour.check("built-in methods without a row in the tables", [], [n for n in builtin if n not in show.tabled])
    called = [n for n in builtin if show.carried_out.get(n) and n in show.tabled]
    tour.say()
    tour.say(f"**{len(called)} of {len(builtin)} built-in methods called** "
             f"({sum(show.received.get(n, 0) for n in builtin)} calls in all).")


# --- running one script and showing its rows ----------------------------------------------

class Show:
    """Runs the tour's scripts as the person would, turns the rows they return
    into tables and checks, and keeps count of the calls the floor receives."""

    def __init__(self, tour: Tour, stage: Stage) -> None:
        self.tour, self.stage = tour, stage
        self.received: dict[str, int] = {}       # method -> calls that reached the floor from a tour script
        self.carried_out: dict[str, int] = {}    # ... and of those, the ones that returned an answer
        self.tabled: set[str] = set()            # methods with a row in the transcript
        self._listen()

    def _listen(self) -> None:
        """Count every call on its way through the floor's one entrance (dispatch).
        Only calls made by, or on behalf of, a tour script count: not the driver's own."""
        dispatch = self.stage.dispatcher.dispatch

        def counted(chain, method, args, kwargs):
            ours = any(link.startswith("script:sdk_") for link in chain.links)
            if ours:
                self.received[method] = self.received.get(method, 0) + 1
            value = dispatch(chain, method, args, kwargs)
            if ours:
                self.carried_out[method] = self.carried_out.get(method, 0) + 1
            return value
        self.stage.dispatcher.dispatch = counted

    def run(self, label: str, script: str, **kwargs: Any) -> Outcome:
        """Run one script with scripts.run, as the person, and write the call into the transcript."""
        out = self.stage.call("scripts.run", f"{script}.py", **kwargs)
        return self.tour.action(label, out)

    def scene(self, script: str, title: str, about: str, answers: list | tuple = (), **kwargs: Any) -> None:
        """One scene: queue the person's answers, run the script, show its rows."""
        tour, stage = self.tour, self.stage
        tour.scene(title, about + f" Script: demos/tour/scripts/{script}.py.")
        stage.put_script(script)
        stage.answers(*answers)
        out = stage.call("scripts.run", f"{script}.py", **kwargs)
        if not tour.check(f"{script}.py ran and returned its rows", "ran", "ran" if out.ok else f"{out.code}: {out.message}",
                          show=not out.ok):
            return
        table = []
        for method, did, expected, actual, ok in out.value:
            self.tabled.add(method)
            expected, actual = self._plain(expected), self._plain(actual)
            in_words = ok != (expected == actual)          # 'expected' describes; the script judged
            if in_words:
                tour.check(f"{method}: {did} — expected {expected}", "yes", "yes" if ok else f"no: {short(actual)}", show=False)
                result = f"✅ {_code(actual)} — {expected}" if ok else f"❌ expected {expected}; got {_code(actual)}"
            else:
                tour.check(f"{method}: {did}", expected, actual, show=False)
                result = f"✅ {_code(actual)}" if ok else f"❌ expected {_code(expected)}, got {_code(actual)}"
            table.append([method, did, result])
        tour.table(["method", "what the script did", "what came back"], table)
        if len(answers) or out.dialogs:
            tour.say("What you were asked during this scene, and what the frontend plugin answered for you:")
            tour.table(["the question", "kind", "the answer given"],
                       [[d["title"], "approval: " + " / ".join(o["label"] for o in d["options"])
                         if d["kind"] == "approval" else d["type"], _code(d["answer"])] for d in out.dialogs])
        tour.check("questions put to you during this scene", len(answers), len(out.dialogs))
        tour.say()

    def _plain(self, value: Any) -> Any:
        """The same value with the scratch folder's long random name shortened, for reading."""
        if isinstance(value, str):
            return value.replace(str(self.stage.root), "(scratch)")
        if isinstance(value, list):
            return [self._plain(v) for v in value]
        if isinstance(value, dict):
            return {k: self._plain(v) for k, v in value.items()}
        return value


def _code(value: Any) -> str:
    """A value as the table shows it: exactly, in code type (text keeps its quotes)."""
    return "`" + short(json.dumps(value, ensure_ascii=False, default=str), 110).replace("`", "'") + "`"


# --- the small web server the network scene talks to ----------------------------------------

class Site:
    """A web server on this machine, on a free port, running in a thread.

      GET  /hello.json    a small JSON document
      any  /echo          what the server received: method, query, headers, body
      GET  /old-address   a redirect to /hello.json
      GET  /big.bin       50,000 bytes
      POST /login         200 with the right token in the Authorization header, else 401
      anything else       404
    """

    def __init__(self) -> None:
        self.tokens: list[str] = []              # every token /login was shown
        site = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, status: int, body: bytes, kind: str = "application/json", **headers: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def respond(self) -> None:
                url = urlsplit(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if url.path == "/hello.json":
                    self.answer(200, json.dumps({"hello": "world", "n": 3}).encode())
                elif url.path == "/echo":
                    text = body.decode("utf-8", "replace")
                    try:
                        sent = json.loads(text)
                    except ValueError:
                        sent = None
                    self.answer(200, json.dumps({"method": self.command, "query": url.query, "body": text, "json": sent,
                                                 "headers": {k.lower(): v for k, v in self.headers.items()}}).encode())
                elif url.path == "/old-address":
                    self.answer(302, b"", Location="/hello.json")
                elif url.path == "/big.bin":
                    self.answer(200, b"x" * 50_000, "application/octet-stream")
                elif url.path == "/login" and self.command == "POST":
                    token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                    site.tokens.append(token)
                    ok = token == TOKEN
                    self.answer(200 if ok else 401, json.dumps({"welcome": ok}).encode())
                else:
                    self.answer(404, b"no such page", "text/plain")

            do_GET = do_POST = do_PUT = respond

            def log_message(self, *args: Any) -> None:        # keep the terminal quiet
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, name="tour-site", daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
