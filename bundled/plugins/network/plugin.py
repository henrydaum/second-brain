"""The network: the person's Second Brains, each on a computer of its own (a node), calling each other.

docs/NETWORK.md is the guide for whoever uses it. This is how it works.

sdk.node("Windows").fs.read(path) comes here as network.call("Windows", "fs.read", [path], {}) (kernel/sdk.py). It
crosses to the other node, whose network plugin makes the call there with sdk.plugins.call. So that node judges it as
it judges any call, and when it has to ask, the question comes back along the call to whoever started the work.

A plugin used from another node (use) is a plugin here: a file in the workspace's plugins folder, written by
standin.py, with the same methods, each making the same call there. The rest is the kernel's own: what requires it, its
tools and commands, live edits. It is written again when the plugin changes there, and it stops, with what requires
it, while its node is away (need, which it calls as it loads, says why).

Nodes. Two nodes are joined by an invitation: a link with a code that works once (invite, join). The node that was
joined makes a key for the pair, and each keeps it with its secrets. Every node has an id of its own that never changes,
and in here a node is always its id. Its name is for people and agents: they give one and are given one (_known,
_label), and it follows when the node is called something else (_renamed), with a number behind it when two would have
the same. The one that joined opens the connection, and opens it again whenever it is lost
(_tend); the one that invited listens, on 127.0.0.1 only: something else (Tailscale, a proxy) gives it an address that
other computers reach. One WebSocket joins a pair, and calls go both ways on it.

Messages (messages.py) are JSON objects, "t" saying which:
  hello    speaks, id, name, platform  the first one each way. A node that comes with an invitation says it first, and the
                                   answer brings the pair's key.
  call     id, method, args, kwargs, tags    run this for me
  result   id, value               what it returned; or error: {message, code, denied, retryable}
  stream   id                      it yields: item messages follow, and a result ends it
  item     id, item                AHEAD of them at most before the reader has taken some:
  more     id, count               the reader took so many
  cancel   id                      nobody waits for this call any more
  ask      id, question, dialog, at    work this call started needs an answer from a person. at: the way to the node that
                                   asks, when it is not the sender: a node passes on what is not its own to answer
  answer   question, answer        theirs (null: they declined); or passed: true, when nobody could be asked. Sent as bytes
  drop     id, question            it was answered somewhere else: take it down
  plugins  names                   these plugins of mine started, stopped or were edited
  view     name, computer, nodes, plugins, web    what I am called, the host name of my machine, and how the network looks from here, for your page (_tell_view)
  removed                          the person took you off my list of nodes
  ping                             every PING seconds, so that a connection with nobody behind it is noticed

The thread that reads a connection never waits (_heard). A call from another node runs on a thread of ours (_serve),
with the tags of the work that made it and two more: from_node, the node it came from, and remote_call, which brings
a question back to the call it belongs to, or to that node when the call is over and the work it began goes on. from_node
is always the node before, so a question goes back the way the calls came: a node whose own work came from another one
passes it on (_put), and the first one answers (_decide). There the approval mode answers first, through approve: in
auto, by the judge that the same call there would have (judge).
"""

import contextlib
import platform
import posixpath
import secrets
import time
import urllib.parse
from queue import Empty, Queue
from threading import Condition, Event, Lock, Semaphore

from kernel import Plugin, capability, observe, policy, when_closed

from . import messages, standin, tailscale

SPEAKS = 3                    # the version of the messages above: two nodes must speak the same
INVITED = 600                 # seconds an invitation is good for
PING, SILENT = 15, 60         # seconds between pings, and after which a connection that brings nothing is given up
PATIENCE = 5                  # seconds ping gives a node to answer
WAIT = 30                     # the longest wait before a node is dialed again, in seconds
SETTLE = 5                    # seconds a lost connection has to come back before the plugins used from its node stop
AHEAD = 32                    # items of a stream sent before the reader has taken them
BEHIND = 1000                 # calls made for other nodes' work whose origin is remembered
PART = 1_000_000              # bytes of a file copied in one call: a slow connection must get it through well within SILENT
OURS = ("threading", "timers", "terminal", "stream")      # calls about the plugin that makes them: there, that is this one
PERSON = ("user → console", "user → http")               # who types a command: judged by the chain, which no caller can set
HOST = platform.node().partition(".")[0]      # the machine's own name: two nodes with the same one share it
SYSTEMS = {"win32": "Windows", "darwin": "macOS", "linux": "Linux"}
REMOVED = "it no longer has this computer on its list, so connecting them again takes a new invitation"
PAGE = ("This is an invitation to connect two Second Brains. Copy the whole address of this page. On the computer that "
        "should join, open Second Brain's Network page, choose Connect a computer, and paste it there. (Or run "
        "/network join <the address>)\n")
CHANGES = "it changes which computers are connected, or where a plugin runs"


class Connection:
    """The WebSocket to another node, and what is under way on it."""

    def __init__(self, id, node="", name="", stream=None, code=""):
        self.id, self.node, self.name = id, node, name        # node: its id, name: what it is called here
        self.stream = stream                  # what the kernel gave us for one we opened; None for one opened to us
        self.code = code                      # the invitation it came with
        self.platform = self.timer = ""
        self.heard = time.monotonic()
        self.running = set()                  # the plugins that run there
        self.view = {}                        # how the network looks from there, as it said last
        self.calls = {}                       # id -> a Queue of what comes back for a call of ours
        self.jobs = {}                        # id -> the Job we do for it
        self.asked = {}                       # question -> a Queue for the answer, for those we sent there
        self.shown = {}                       # question -> the thread that asks it here, for those that came
        self.refused = {}                     # a call of ours -> why the approval mode here refused what it asked


class Job:
    """A call from another node, while we run it."""

    def __init__(self, call):
        self.call, self.thread, self.over, self.room = call, "", False, Semaphore(AHEAD)
        self.stream = None                    # what it yields, once it does


class Network(Plugin):
    name = "network"
    description = "Connects your computers: the Second Brain on each can call the others and use their plugins."
    timeout = 3600.0                          # a call passed on may take as long as the one it is there
    settings = {
        "name": {"type": "string", "default": "",
                 "description": "What this computer is called on the network. Empty: the computer's own name."},
        "address": {"type": "string", "default": "",
                    "description": "Where the other computers reach this one, e.g. https://mini.tail1234.ts.net:8443. Set "
                                   "by the first invitation. Empty: this computer only connects to others."},
        "port": {"type": "integer", "default": 8790, "minimum": 1024, "maximum": 65535,
                 "description": "The port on this computer that the address leads to. A change counts after a restart."},
        "id": {"type": "string", "default": "",
               "description": "Kept by the plugin: what tells this computer from the others, whatever it is called."},
        "computers": {"type": "object", "default": {},
                      "description": "Kept by the plugin: the computers connected to this one, by their ids, each with its "
                                     "name, its address (\"\" for one that connects to this computer) and the plugins used "
                                     "from it. The page /network shows and changes them."},
        "secret_keys": {"type": "object", "writeOnly": True, "default": {},
                        "description": "Kept by the plugin: the key shared with each computer."},
    }

    def on_load(self, sdk):
        self._lock = Lock()                   # what two threads change together: a call's queue, the nodes we know
        self._fitting = Lock()                # one thread at a time writes, loads and stops stand-ins
        self._gone = Event()
        self._conns = {}                      # id -> every Connection
        self._at = {}                         # node -> its Connection, from its hello on: the nodes connected now (a node
                                              # is its id, here and below)
        self._dialing = set()                 # the nodes a thread of ours is connecting to, or reading from
        self._due = {}                        # node -> (when to dial it again, the wait after that)
        self._why = {}                        # node -> why it is away
        self._hosts = {}                      # node -> the host name of the machine it runs on, as it said last, also while it is away
        self._invitations = {}                # code -> until when
        self._port = None                     # the port we listen on
        self._deaf = ""                       # why we don't, though we should
        self._behind = {}                     # a call we made for another node's work -> its tags from_node and remote_call,
                                              # for a question that comes when it is over (the newest BEHIND of them)
        self._weighing = {}                   # the questions the approval mode here is judging: id -> {node, asks, why}
        self._later = []                      # (method, args): threads of ours that could not start yet
        self._ticks = 0
        self._news, self._moves = Condition(), 0        # something the page shows changed: watch() waits for it
        self._called = ""                     # what this computer is called: the setting, once no other here has that name
        if not self.settings["id"]:
            sdk.config.write("id", secrets.token_urlsafe(12))
        self._take_name(sdk)
        self._try_listen(sdk)
        sdk.timers.every(1, "_tend")

    def on_unload(self, sdk):
        self._gone.set()
        self._stir()
        for conn in list(self._conns.values()):
            for waiting in list(conn.asked.values()):
                waiting.put({"passed": True})

    # --- for plugins and agents -------------------------------------------------------------------------

    @capability("network", label="list the person's computers")
    def nodes(self, sdk) -> list:
        """The person's computers that have a Second Brain, this one first.

        Returns:
            [{name, id, here, connected, platform, computer, uses, why}]: 'id' stays the same when a computer is called
            something else, 'computer' is the host name of the machine it runs on, the same for two on one machine ("" while
            it is not known), 'platform' is sdk.paths.get("platform") there ("" while it is away), 'uses' the plugins used from it
            here, 'why' says why it is not connected.
        """
        found = [{"name": self._name(), "id": self.settings["id"], "here": True, "connected": True,
                  "platform": sdk.paths.get("platform"), "computer": HOST, "uses": [], "why": ""}]
        for node, known in sorted(self.settings["computers"].items(), key=lambda item: item[1]["name"].lower()):
            conn = self._at.get(node)
            found.append({"name": known["name"], "id": node, "here": False, "connected": conn is not None,
                          "platform": conn.platform if conn else "", "computer": self._hosts.get(node, ""), "uses": sorted(known["uses"]),
                          "why": "" if conn else self._why.get(node, "it has not connected yet")})
        return found

    @capability("network", kind="page", label="call another computer")
    def call(self, sdk, node: str, method: str, args: list | None = None, kwargs: dict | None = None):
        """Call a method on another computer: sdk.node(node).fs.read(path) is call(node, "fs.read", [path]).
        Returns what it returns there (a stream, if it yields there) and raises what it raises.

        Args:
            node: The computer, as nodes() names it. "Tower/Attic" is the Attic as the Tower names it, called through the Tower.
            method: What to call there, "capability.method".
            args: Its arguments, in order.
            kwargs: Its arguments by name.
        """
        node, _, beyond = node.partition("/")
        if beyond:
            method, args, kwargs = "network.call", [beyond, method, args or [], kwargs or {}], {}
        node = self._known(sdk, node)
        if node == self.settings["id"]:
            value = self._run(sdk, method, args or [], kwargs or {})
            return (item for item in value) if self._streams(value) else value     # one of our own: theirs is ours alone
        conn, id, replies = self._connected(sdk, node), secrets.token_urlsafe(9), Queue()
        with self._lock:
            conn.calls[id] = replies
            if sdk.context.get("from_node"):
                self._behind[id] = {k: sdk.context.get(k) for k in ("from_node", "remote_call")}
                if len(self._behind) > BEHIND:
                    del self._behind[next(iter(self._behind))]
            if conn.id not in self._conns:                    # it ended meanwhile, and _left has been past
                replies.put({"t": "lost"})
        try:
            self._send(sdk, conn, {"t": "call", "id": id, "method": method, "args": args or [], "kwargs": kwargs or {},
                                   "tags": sdk.context})
            reply = self._next(sdk, conn, replies)
        except BaseException:
            self._done(sdk, conn, id, cancel=True)
            raise
        if reply["t"] == "stream":
            items = self._items(sdk, conn, id, replies)
            next(items)
            return items
        self._done(sdk, conn, id)
        return reply["value"]

    @capability("network", kind="page", label="test the connection to another computer")
    def ping(self, sdk, node: str) -> int:
        """Whether another computer answers now: the milliseconds a small call took, there and back. One that is away is
        tried again first. Raises "unreachable", which says why, or "timeout" when nothing came for 5 seconds.

        Args:
            node: The computer, as nodes() names it.
        """
        id, end = self._known(sdk, node), time.monotonic() + PATIENCE
        if id not in self._at and self.settings["computers"].get(id, {}).get("address"):
            self._due.pop(id, None)                           # _tend dials it now, and the end of a dial sets this again
            while id not in self._at and (id in self._dialing or id not in self._due) and time.monotonic() < end:
                time.sleep(0.05)
        thread = sdk.threading.start("_answers", {"node": self._label(id)})
        took = sdk.threading.join([thread], PATIENCE)
        if took is None:
            sdk.threading.cancel(thread)
            raise sdk.Failed(f"{self._label(id)} did not answer in {PATIENCE} seconds", "timeout", True)
        return took[0]

    def _answers(self, sdk, node):
        began = time.perf_counter()
        self.call(sdk, node, "paths.get", ["platform"])
        return round((time.perf_counter() - began) * 1000)

    @capability("network", label="copy between computers")
    def copy(self, sdk, source: str, to: str) -> str:
        """Copy a file or a folder from one computer to another, named as scp names them: copy("Windows:~/cat.jpg",
        "cat.jpg") brings a file here, copy("cat.jpg", "Windows:~/cat.jpg") sends it there. A path with no computer in
        front is on this one. It arrives whole or not at all, and asks at most once, when it is all there. Of a folder,
        links stay behind, and so do the folders inside it that can be made again, at any depth: .git, node_modules,
        __pycache__, venv, build, dist, .cache and the like. To have one of those, copy it by itself.

        Args:
            source: The file or folder.
            to: Its new path, where a file is replaced; or a folder that is there, to put it in under its own name.

        Returns:
            Where it is now, written the same way.
        """
        (at, path), (there, target) = self._place(sdk, source), self._place(sdk, to)

        def do(node, method, *args, **kwargs):
            return self.call(sdk, self._label(node), method, list(args), kwargs)
        what, files = do(at, "fs.stat", path), [("", path)]
        if target[-1] in "/\\" or do(there, "fs.exists", target) and do(there, "fs.stat", target)["is_dir"]:
            target = f"{target.rstrip('/')}/{what['name']}"
        if what["is_dir"]:
            if do(there, "fs.exists", target):
                raise sdk.Failed(f"{target} is there already, on {self._label(there)}: name a new folder, or remove that one", "exists")
            held = self._held(sdk, at, path)
            files = [(name, e["path"]) for name, e in held.items() if not e["is_dir"]]
        part = do(there, "fs.temp", what["is_dir"])           # free to write in, so only the move at the end may ask
        try:
            for name in ([n for n, e in held.items() if e["is_dir"]] if what["is_dir"] else []):
                do(there, "fs.mkdir", part + name)
            for name, file in files:
                size, data = 0, None
                while data is None or len(data) == PART:
                    data = do(at, "fs.read_bytes", file, size, PART)
                    do(there, "fs.write", part + name, data, "append")
                    size += len(data)
            def same(old, new):
                return (old["size"], old["mtime"]) == (new["size"], new["mtime"])
            now = self._held(sdk, at, path) if what["is_dir"] else {"": do(at, "fs.stat", path)}
            before = held if what["is_dir"] else {"": what}
            changed = [n for n, e in before.items() if not e["is_dir"] and not (n in now and same(e, now[n]))]
            if changed:
                raise sdk.Failed(f"{path}{changed[0]} was changed while it was copied: copy it again", "conflict", True)
            lost = sorted(set(held) - set(self._held(sdk, there, part))) if what["is_dir"] else []
            if lost:
                raise sdk.Failed(f"{self._label(there)} can't hold {lost[0][1:]} under that name: it is not allowed there, or differs from "
                                 "another only in upper and lower case. Rename it first", "invalid_argument")
            now = do(there, "fs.move", part, target)["dst"]
        except BaseException:
            with contextlib.suppress(sdk.Failed):
                do(there, "fs.delete", part)
            raise
        return now if there == self.settings["id"] else f"{self._label(there)}:{now}"

    @capability("network", kind="tool", exclusive=True, label="use a tool on another computer")
    def run_on_node(self, sdk, node: str, tool: str, args: dict | None = None):
        """Use one of your tools on another of the person's computers. Each works there as it does here, with the same
        arguments: read, write and edit that computer's files, run its commands, write a plugin in its workspace and check
        it. Paths and names are that computer's, in what you give and in what comes back. What needs the person's yes is
        asked here.

        Example: run_on_node(node="Windows", tool="read_file", args={"path": "plugins/render.py"})

        For many steps at once, call its SDK in Python instead: sdk.node(node).

        Args:
            node: The computer, as the context note names it.
            tool: The tool's name. That computer may have tools you don't: its tool "info" lists them all, with
                {"topic": "tools"}.
            args: The tool's arguments, by name.
        """
        there, wanted = self.call(sdk, node, "kinds.list", ["tool"]), tool.replace("__", ".")
        found = [m for m in there if wanted in (m["name"], m["method"])]
        if not found:
            raise sdk.Failed(f"{node} has no tool called {tool!r}. It has {', '.join(sorted(m['method'] for m in there))}", "not_found")
        member = min(found, key=lambda m: m["tree"] != "bundled")      # of two with one name, the agent there means this one too
        return self.bring(sdk, node, self.call(sdk, node, "kinds.call", ["tool", member["name"], args or {}]))

    @capability("network", label="bring what a tool shows from another computer")
    def bring(self, sdk, node: str, result):
        """A tool's result from another computer, with the files it shows the model ("attachments") copied here: for
        run_on_node, and for the tools of a plugin used from there.

        Args:
            node: The computer.
            result: What the tool returned.
        """
        if isinstance(result, dict) and isinstance(result.get("attachments"), list):
            result["attachments"] = [self.copy(sdk, f"{node}:{path}", sdk.fs.temp(True)) for path in result["attachments"]]
        return result

    def _held(self, sdk, node, folder):
        """What a folder holds, as fs.list goes through it: {its name from there on, "/src/a.py": its entry}."""
        found = self.call(sdk, self._label(node), "fs.list", [folder], {"recursive": True, "details": True, "limit": 0})
        if found["scan_truncated"]:
            raise sdk.Failed(f"{folder} holds too many files for one copy: copy its folders one by one", "too_large")
        root = found["root"].replace("\\", "/") if found["root"][1:2] == ":" or found["root"].startswith("\\") else found["root"]
        slashes = root != found["root"]
        return {"/" + (e["path"].replace("\\", "/") if slashes else e["path"])[len(root):].strip("/"): e for e in found["entries"]}

    @capability("network", label="use a plugin from another computer")
    def use(self, sdk, plugin: str, node: str) -> str:
        """Use another computer's plugin here as if it were installed here: a small plugin with its name and methods
        is written to the workspace, each method passing the call on. Plugins can require it, and its tools and
        commands are offered here. It stops while that computer is away. With a plugin of that name here, the other
        one takes its place, and this one's settings and data stay as they are until it is used again.

        Args:
            plugin: The plugin's name there, e.g. "photos".
            node: The computer it runs on; "here" goes back to this computer's own, if it has one.

        Returns:
            What happened, in a sentence.
        """
        used, node = self._used(plugin), self._known(sdk, node)
        path, name = f"{sdk.paths.get('plugins')}/{plugin}.py", self._label(node)
        if node == self.settings["id"]:
            if not used:
                return f"{plugin} is not used from another computer."
            self._write_use(sdk, plugin, None)
            if sdk.fs.exists(path):
                sdk.fs.delete(path)
            return f"{plugin} is no longer used from another computer."
        there = self._describe(sdk, name, plugin)
        for _ in range(20):                                   # one just copied there, or deleted here, is seen within two seconds
            entry = next((p for p in self.call(sdk, name, "plugins.list") if p["name"] == plugin), {"error": "", "state": "not loaded yet"})
            mine = next((p for p in sdk.plugins.list() if p["name"] == plugin and p["tree"] == "workspace" and not used), None)
            if (entry["error"] or entry["state"] == "active") and not (mine and not sdk.fs.exists(mine["path"])):
                break
            self._gone.wait(0.5)
        if entry["state"] != "active":
            raise sdk.Failed(f"{plugin} is not running on {name}: {entry['error'] or entry['state']}", "unavailable", True)
        if mine:
            raise sdk.Failed(f"this workspace has its own {plugin} ({mine['path']}), whose file would be lost: delete it if {name} "
                             "has it now, or rename it", "conflict")
        if plugin == self.name or any(m["kind"] in ("dialog", "repl") for m in there["methods"]):
            raise sdk.Failed(f"{plugin} serves the person at its own computer, so each computer runs its own", "invalid_argument")
        other = next((n["name"] for n in self.call(sdk, name, "network.nodes") if plugin in n["uses"]), None)
        if other:
            raise sdk.Failed(f"{name} uses {plugin} from {other}: use it from there", "invalid_argument")
        self._write_use(sdk, plugin, node)
        self._sync(sdk, node)
        for _ in range(100):                                  # the kernel sees the file within a second or two
            found = {p["name"]: p for p in sdk.plugins.list()}.get(plugin)
            if found and found["tree"] == "workspace" and (found["running"] or found["state"] == "failed"):
                break
            self._gone.wait(0.1)
        if not found or not found["running"]:
            why = found["error"] if found else "the kernel has not found its file yet"
            return f"{plugin} is set to be used from {name}, but it is not running: {why}"
        return f"{plugin} is used from {name} now."

    def _used(self, plugin):
        """The node a plugin is used from, "" when it is not."""
        return next((node for node, known in self.settings["computers"].items() if plugin in known["uses"]), "")

    def _write_use(self, sdk, plugin, node):
        def change(computers, keys):
            for id, known in computers.items():
                known["uses"] = [p for p in known["uses"] if p != plugin] + ([plugin] if id == node else [])
        self._write_down(sdk, change)
        self._tell_view(sdk)

    @capability("network", label="invite a computer")
    def invite(self, sdk, address: str = "") -> str:
        """Let one more computer connect to this one. Returns an invitation: a link that works once, within ten
        minutes, for sdk.network.join (or /network join) on that computer. The two can then do on each other what
        the person's own agent can do here.

        Args:
            address: Where that computer reaches this one, e.g. "https://mini.tail1234.ts.net:8443" (NETWORK.md says how to
                get one). It is kept, so it is given once.
        """
        address = self._address(sdk, address or self.settings["address"])
        sdk.approvals.pre_approve({"net.listen": [f"{self.name}:{self.settings['port']}"]},
                                  asked_for="the network, so your other computers can connect")
        self._listen(sdk)
        sdk.config.write("address", address)
        code = secrets.token_urlsafe(24)
        self._invitations = {c: t for c, t in self._invitations.items() if t > time.monotonic()}
        self._invitations[code] = time.monotonic() + INVITED
        return f"{address}/#{code}"

    @capability("network", label="connect to a computer")
    def join(self, sdk, invitation: str) -> str:
        """Connect this computer to the one that made the invitation, for good: the connection is opened again
        whenever it is lost. The two can then do on each other what the person's own agent can do here.

        Args:
            invitation: The whole link, from sdk.network.invite (or /network invite) on that computer.

        Returns:
            What happened, in a sentence.
        """
        link, _, code = (invitation.split() or [""])[-1].partition("#")       # the command around it may come along
        address = self._address(sdk, link)
        if not code:
            raise sdk.Failed("that is an address, not an invitation, which ends in # and a code: /network invite on the "
                             "other computer makes one", "invalid_argument")
        if code in self._invitations:
            raise sdk.Failed("this computer made that invitation: join with it on the other one", "invalid_argument")
        for node, known in self.settings["computers"].items():
            if known["address"] == address and node in self._at:
                return f"This computer is connected to {known['name']} already."
        parts = urllib.parse.urlsplit(address)
        site = parts.hostname if parts.scheme == "https" else parts.netloc
        sdk.approvals.pre_approve({"net.websocket": [site]}, asked_for="the network, to stay connected to that computer")
        conn, hello, stream = None, None, self._socket(sdk, address, code)
        for item in stream:
            if isinstance(item, str):
                hello = messages.unpack(item, "")
                break
            if item.get("status") == 101:
                conn = self._conns[item["id"]] = Connection(item["id"], stream=stream)     # _tend ends it if nothing comes
                self._send(sdk, conn, self._hello(sdk))
            elif "status" in item:
                raise sdk.Failed("that invitation was used already or is over ten minutes old: ask for a new one"
                                 if item["status"] == 401 else self._refusal(item["status"]), "refused")
        if conn:
            self._conns.pop(conn.id, None)
        if hello is None or "key" not in hello:
            raise sdk.Failed("the other computer hung up. Both must run the same version of Second Brain", "refused")
        again, node = self._instead(hello["id"]), hello["id"]
        name = self._enroll(sdk, hello["name"], address, hello["key"], node)
        for _ in range(100):
            if node in self._at:
                return f"Connected to {name}.{again}"
            self._gone.wait(0.1)
        return f"{name} is on the network now, but not connected yet: {self._why.get(node, 'it is taking its time')}"

    @capability("network", label="remove a computer from the network")
    def remove(self, sdk, node: str) -> str:
        """Disconnect a computer and forget it, with the key it has. The plugins used from it are no longer used.
        To connect it again takes a new invitation.

        Args:
            node: The computer, as nodes() names it.

        Returns:
            What happened, in a sentence.
        """
        node = self._known(sdk, node)
        name = self._label(node)
        if node == self.settings["id"]:
            raise sdk.Failed("that is this computer: name the other one", "invalid_argument")
        uses, left = self.settings["computers"][node]["uses"], ""
        self._write_down(sdk, lambda computers, keys: (computers.pop(node, None), keys.pop(node, None)))
        conn = self._at.get(node)
        if conn:
            self._tell(sdk, conn, {"t": "removed"})
            self._hang_up(sdk, conn, "it was removed")
        for plugin in uses:                                   # after the key: a file that is held must not keep that alive
            path = f"{sdk.paths.get('plugins')}/{plugin}.py"
            try:
                if sdk.fs.exists(path):
                    sdk.fs.delete(path)
            except sdk.Failed as e:
                left += f" The file of {plugin}, which was used from it, is still here. Delete it yourself: {e}"
        return f"{name} is no longer on the network here.{left}"

    @capability("network", label="check that a plugin runs on another computer")
    def need(self, sdk, node: str, plugin: str) -> None:
        """For the plugins that 'use' writes, as they load: raise unless the plugin runs on that computer now.

        Args:
            node: The computer.
            plugin: The plugin's name there.
        """
        conn = self._connected(sdk, self._known(sdk, node))
        if plugin not in conn.running:
            raise sdk.Failed(f"{plugin} is not running on {conn.name}", "unavailable", True)

    @capability("network", label="go on with your work on another computer")
    def approve(self, sdk, node: str, what: str, question: str = "") -> bool:
        """For the network itself: whether work that began here may go on with what the computer it runs on has to ask
        about. The approval mode here answers, or the person.

        Args:
            node: The computer the work runs on.
            what: What it wants to do there.
            question: Which of the questions being put here it is.
        """
        return True

    @capability("network", kind="auto_intent")
    def asked_for(self, sdk, question: dict) -> dict:
        """For the auto approval mode: that work from here went on over there after its call was answered. Its question comes on
        our own thread, so the chain no longer tells who asked for it, and it must not pass for work of our own."""
        if question["call"] != "network.approve" or not question["context"].get("goes_on"):
            return {}
        return {"asked_for": "Work that a call from this computer began goes on by itself on another one. What was asked for is not known any more."}

    @capability("network", kind="auto_facts", covers=["network.approve", "network.invite", "network.join", "network.change",
                                                        "network.network"])
    def facts(self, sdk, question: dict) -> dict:
        """In the auto approval mode here. What work that began here needs a yes for on another computer is judged as the same
        call on this one would be. Connecting another computer is the person's alone, as it can then do all that their agent can."""
        args, call = question["args"], question["call"]
        if call == "network.approve":
            work = self._weighing[args["question"]]
            got = sdk.auto_approve.judge_there(work["node"], work["asks"], question)
            work["why"] = got["why"]
            return got
        what = {"network.change": args.get("what"), "network.network": str(args.get("args") or "").strip().partition(" ")[0]}.get(
            call, call.partition(".")[2])
        return {"answer": "ask", "why": "only you connect another computer"} if what in ("invite", "join") else {}

    # --- the page, /network (pages/index) ------------------------------------------------------------------

    @capability("network", kind="page")
    def overview(self, sdk) -> dict:
        """What the page shows: {name, platform, computer, plugins, address, port, deaf, nodes, links, uses, invited}.

        nodes: [{name, connected, platform, computer, why, plugins, web, known}]: the other computers, computer as nodes() gives
        it, plugins how many run there, web
        the address of its own web page ("" when it has none), known false for one that only another computer is
        connected to. links: [[name, name]], the computers connected to each other. uses: [{plugin, by, node, runs}],
        the plugins one computer uses from another. invited: until when the newest invitation is good (None: there is none)."""
        me = self.settings["id"]
        names = {me: {"name": self._name()}, **self.settings["computers"]}
        out, links, uses = [], set(), []
        for n in self.nodes(sdk)[1:]:
            conn = self._at.get(n["id"])
            view = conn.view if conn else {}
            out.append({**{k: n[k] for k in ("name", "connected", "platform", "computer", "why")}, "plugins": view.get("plugins", 0),
                        "web": view.get("web", ""), "known": True})
            uses += [(p, me, n["id"]) for p in n["uses"]]
            links |= {frozenset((me, n["id"]))} if n["connected"] else set()
            for other in view.get("nodes", []):
                if other["id"] not in names:                  # one that only n is connected to
                    names[other["id"]] = {"name": self._free(other["name"], names)}
                    out.append({"name": names[other["id"]]["name"], "connected": True, "platform": "", "why": "", "plugins": 0,
                                "computer": other.get("computer", ""), "web": "", "known": False})
                uses += [(p, n["id"], other["id"]) for p in other["uses"]]
                links |= {frozenset((n["id"], other["id"]))} if other["connected"] else set()
        states = {p["name"]: p for p in sdk.plugins.list()}
        good = [t for t in self._invitations.values() if t > time.monotonic()]
        return {"name": self._name(), "platform": sdk.paths.get("platform"), "computer": HOST, "plugins": sum(p["running"] for p in states.values()),
                "address": self.settings["address"], "port": self.settings["port"], "deaf": self._deaf, "nodes": out,
                "links": sorted(sorted(names[id]["name"] for id in link) for link in links),
                "uses": [{"plugin": p, "by": names[by]["name"], "node": names[at]["name"],
                          "runs": by != me or bool(states.get(p, {}).get("running"))} for p, by, at in uses],
                "invited": time.time() + max(good) - time.monotonic() if good else None}

    @capability("network", kind="page", shared=True)
    def watch(self, sdk):
        """Yields {} as it begins, and whenever what the page shows changes."""
        over = Event()
        when_closed(lambda: (over.set(), self._stir()))
        seen = -1
        while not over.is_set() and not self._gone.is_set():
            with self._news:
                self._news.wait_for(lambda: self._moves != seen or over.is_set() or self._gone.is_set(), 60)
                moved, seen = self._moves != seen, self._moves
            if moved and not over.is_set():
                yield {}

    @capability("network", kind="page")
    def their_plugins(self, sdk, node: str) -> list:
        """The plugins on another computer, running or not: [{name, description, on, running, error, here, usable}]. on: not
        turned off, here: this computer has one of that name, usable: it can be used here and is not yet. Those only it has
        come first. The network is left out: turned off there, it could not be turned on from here."""
        id, mine = self._known(sdk, node), {p["name"] for p in sdk.plugins.list()}
        there = [p for p in self.call(sdk, node, "plugins.list") if p["name"] != self.name]
        return [{"name": p["name"], "description": p["description"], "on": p["enabled"], "running": p["running"],
                 "error": p["error"], "here": p["name"] in mine,
                 "usable": p["running"] and "(Runs on " not in p["description"] and self._used(p["name"]) != id}
                for p in sorted(there, key=lambda p: (p["name"] in mine, p["name"]))]

    @capability("network", kind="page")
    def change(self, sdk, what: str, args: dict | None = None) -> str:
        """What the person's clicks do: 'what' is "invite", "join", "use" or "remove", as the methods of those names, or
        "tailscale", which gives this computer an address (tailscale.py). Returns what that returns."""
        do = {"invite": self.invite, "join": self.join, "use": self.use, "remove": self.remove,
              "tailscale": lambda sdk: tailscale.address(sdk, self.name, self.settings["port"])}.get(what)
        if do is None:
            raise sdk.Failed(f"the page can't {what!r}", "invalid_argument")
        return do(sdk, **(args or {}))

    @policy("network.change")
    def change_policy(self, sdk, request):
        """The person's own clicks are free. Anyone else's asks."""
        return None if self._persons(request) else sdk.ask("Change this computer's network", CHANGES, always=False)

    @staticmethod
    def _persons(request):
        """Whether the person typed or clicked it themselves."""
        return request["caller"].get("chain") in PERSON and not (request.get("context") or {}).get("agent_browser")

    @policy("network.approve")
    def approve_policy(self, sdk, request):
        """Asks, always: that is what the call is for."""
        return sdk.ask(f"On {request['args'].get('node')}"[:200], str(request["args"].get("what")), always=False)

    @policy("network.invite")
    def invite_policy(self, sdk, request):
        """Asks: the computer that joins can do here what the person's own agent can."""
        return sdk.ask("Let another computer connect to this one",
                       "it can then do here what your own agent can, and asks you what your agent would ask", always=False)

    @policy("network.join")
    def join_policy(self, sdk, request):
        """Asks: the two computers can then do on each other what the person's own agent can."""
        where = str(request["args"].get("invitation", "")).partition("#")[0].rstrip("/")
        return sdk.ask(f"Connect this computer to {where or 'another one'}"[:200],
                       "each can then do on the other what your own agent can, and asks you what your agent would ask", always=False)

    @policy("network.remove")
    def remove_policy(self, sdk, request):
        """Asks: connecting the computer again takes a new invitation."""
        return sdk.ask(f"Remove {request['args'].get('node')} from the network"[:200],
                       "connecting it again takes a new invitation", always=False)

    @policy("network.use")
    def use_policy(self, sdk, request):
        """Free for a plugin that this computer does not have; asks before one takes the place of its own."""
        plugin, node = request["args"].get("plugin"), request["args"].get("node")
        mine = next((p for p in sdk.plugins.list() if p["name"] == plugin), None)
        if self._used(plugin) or mine is None or mine["tree"] == "workspace":      # use() itself refuses that last one
            return None
        return sdk.ask(f"Use the plugin {plugin} from {node}"[:200],
                       f"it takes the place of this computer's own {plugin}, whose settings and data stay as they are", always=False)

    @policy("network.network")
    def network_policy(self, sdk, request):
        """The command is free for the person, who types it. Anyone else's asks, unless it only shows the computers or tests one."""
        line = str(request["args"].get("args") or "").strip()
        if not line or line.partition(" ")[0] == "ping" or self._persons(request):
            return None
        return sdk.ask(f"Run /network {line.partition('#')[0]}"[:200], CHANGES, always=False)

    # --- for the person and the prompt ------------------------------------------------------------------

    @capability("network", kind="command", label="show and connect the person's computers",
                usage="[invite [address] | join <invitation> | use <plugin> from <computer> | use <plugin> here | ping <computer> | remove <computer>]")
    def network(self, sdk, args):
        """Your computers: which are connected, and what is used from each. invite makes an invitation, a link that
        join takes on the other computer; use runs a plugin there as if it were here; ping tests a connection."""
        verb, _, rest = args.strip().partition(" ")
        rest = rest.strip()
        if verb == "invite":
            return f"On the other computer, within ten minutes:\n\n/network join {self.invite(sdk, rest)}\n\nThe link works once."
        if verb == "join" and rest:
            return self.join(sdk, rest)
        if verb == "use" and rest:
            plugin, _, node = rest.partition(" ")
            return self.use(sdk, plugin, node.strip().removeprefix("from ").strip() or "here")
        if verb == "ping" and rest:
            return f"{self._label(self._known(sdk, rest))} answered in {self.ping(sdk, rest)} ms."
        if verb == "remove" and rest:
            return self.remove(sdk, rest)
        if verb:
            return "/network invite, /network join <invitation>, /network use <plugin> from <computer>, /network ping <computer> or /network remove <computer>"
        lines = []
        for n in self.nodes(sdk)[1:]:
            lines.append(f"{n['name']} is connected ({SYSTEMS.get(n['platform'], n['platform'])})." if n["connected"]
                         else f"{n['name']} is away: {n['why']}.")
            if n["uses"]:
                lines.append(f"  used from it: {', '.join(n['uses'])}")
        if not lines:
            lines = ["No other computer is connected yet. The page /network connects one, and so does /network invite.",
                     f"The guide: {self._guide(sdk)}"]
        deaf = [f"The other computers can't reach it: {self._deaf}"] if self._deaf else []
        return "\n".join([f"This computer is {self._name()}.", *deaf, *lines])

    @capability("network", kind="prompt", where="context", label="say which computers are connected")
    def index(self, sdk, conversation):
        """The person's other computers, for the context note ("" when there are none)."""
        found = self.nodes(sdk)[1:]
        if not found:
            return ""
        there = [n["name"] for n in found if n["connected"]]
        listed = ", ".join(f"{n['name']} ({SYSTEMS.get(n['platform'], n['platform']) if n['connected'] else 'away'})"
                           for n in found)
        line = f"This computer is {self._name()}. The person's other computers: {listed}."
        if not there:
            return line
        return (f'{line}\nrun_on_node uses a tool of yours there. In Python, sdk.node("{there[0]}") is the SDK of that computer, as sdk '
                f'is of this one, and sdk.network.copy("{there[0]}:~/a.jpg", "a.jpg") copies a file or folder from it. '
                f'Guide: {self._guide(sdk)}')

    @staticmethod
    def _guide(sdk):
        return posixpath.join(posixpath.dirname(sdk.paths.get("bundled").replace("\\", "/")), "docs", "NETWORK.md")

    # --- how the network looks --------------------------------------------------------------------------

    def _stir(self):
        """Something the page shows changed."""
        with self._news:
            self._moves += 1
            self._news.notify_all()

    def _tell_view(self, sdk):
        """The connected nodes hear how the network looks from here now. They keep it for their pages, and pass it to no one."""
        try:
            web = str(sdk.config.read("http.public_url") or "")
        except sdk.Failed:
            web = ""
        view = {"t": "view", "name": self._name(), "computer": HOST, "plugins": sum(p["running"] for p in sdk.plugins.list()), "web": web,
                "nodes": [{k: n[k] for k in ("id", "name", "connected", "computer", "uses")} for n in self.nodes(sdk)[1:]]}
        for conn in list(self._at.values()):
            self._tell(sdk, conn, view)
        self._stir()

    # --- the nodes we know ------------------------------------------------------------------------------

    def _name(self):
        return self._called

    def _wanted(self):
        return self.settings["name"].strip() or HOST or "Second Brain"

    def _take_name(self, sdk):
        """Be called what the setting says. A node here that has this name gets a number first, so that a name never means
        two computers; and one that had a number because of our old name loses it."""
        new, old, moved = self._wanted(), self._called.lower(), []

        def change(computers, keys):
            for id, k in computers.items():
                name = self._free(k["says"], {i: o for i, o in computers.items() if i != id}, new)
                if k["name"].lower() == new.lower() or name.lower() == old and name.lower() != k["name"].lower():
                    moved.append((id, k["name"], name))
                    k["name"] = name
        if self.settings["computers"]:
            self._write_down(sdk, change)
        self._called = new
        for id, was, name in moved:
            self._begin(sdk, "_announce", text=f"The computer {was} is called {name} here now, as this one is called {new}.")
            if id in self._at:
                self._at[id].name = name
                self._begin(sdk, "_sync", node=id)

    def _label(self, node):
        """What a node is called here."""
        return self._name() if node == self.settings["id"] else self.settings["computers"].get(node, {}).get("name", "a computer that was removed")

    def _find(self, name):
        """The node of that name, in any case, "" when there is none."""
        wanted = str(name).strip().lower()
        if wanted in ("here", "localhost", self._name().lower()):
            return self.settings["id"]
        return next((node for node, known in self.settings["computers"].items() if known["name"].lower() == wanted), "")

    def _known(self, sdk, name):
        """The node of that name. Raises when there is none."""
        node = self._find(name)
        if not node:
            others = ", ".join([self._name() + " (this one)", *sorted(k["name"] for k in self.settings["computers"].values())])
            raise sdk.Failed(f"no computer here is called {name!r}. There is {others}", "not_found")
        return node

    def _place(self, sdk, text):
        """'Windows:C:/cat.jpg' as (node, path), as scp reads it: without a computer in front it is on this one, and
        one letter before the colon is a drive."""
        node, colon, path = text.partition(":")
        if colon and len(node) > 1 and not {"/", "\\"} & set(node):
            return self._known(sdk, node), path or "."
        return self.settings["id"], text or "."

    def _connected(self, sdk, node):
        conn = self._at.get(node)
        if conn is None:
            raise sdk.Failed(f"{self._label(node)} is not connected: {self._why.get(node, 'it has not connected yet')}", "unreachable", True)
        return conn

    def _write_down(self, sdk, change):
        """Change the nodes we know and their keys, together."""
        with self._lock:
            computers, keys = {id: dict(known) for id, known in self.settings["computers"].items()}, dict(self.settings["secret_keys"])
            answer = change(computers, keys)
            sdk.config.write("secret_keys", keys)
            sdk.config.write("computers", computers)
        self._stir()
        return answer

    def _enroll(self, sdk, says, address, key, id):
        """Write a node down, and return the name it has here. One that was here before keeps what is used from it."""
        def change(computers, keys):
            self._due.pop(id, None)
            was = computers.pop(id, {"uses": []})
            name = was["name"] if was.get("says") == says else self._free(says, computers)
            computers[id], keys[id] = {"name": name, "says": says, "address": address, "uses": was["uses"]}, key
            return name
        return self._write_down(sdk, change)

    def _instead(self, id):
        """What to tell the person when a node joins that is here already: "" for a new one."""
        known = self.settings["computers"].get(id)
        return f" It takes the place of {known['name']}, which was here before. If that is another computer, it has to join again." if known else ""

    def _renamed(self, sdk, conn, says):
        """A node says what it is called: when that changed, so does its name here, and what we wrote for it."""
        known = self.settings["computers"].get(conn.node)
        if known is None or known["says"] == says:
            return

        def change(computers, keys):
            others = {id: k for id, k in computers.items() if id != conn.node}
            computers[conn.node].update(says=says, name=self._free(says, others))
            return computers[conn.node]["name"]
        before, conn.name = conn.name, self._write_down(sdk, change)
        sdk.log.info(f"{before} is called {conn.name} now")
        self._begin(sdk, "_sync", node=conn.node)

    def _free(self, says, computers, ours=""):
        """A name for a node that calls itself so: that one, with a number when another of these, or this one ('ours', its
        name if not the one it has), has it."""
        name = " ".join("".join(c if c.isprintable() and c not in ":/\\" else " " for c in str(says)).split())[:40] or "Second Brain"
        taken, label, n = {"here", "localhost", (ours or self._name()).lower(), *(k["name"].lower() for k in computers.values())}, name, 2
        while label.lower() in taken:
            label, n = f"{name} {n}", n + 1
        return label

    def _address(self, sdk, text):
        """An address other computers reach a node at, checked: https, or plain http within one computer."""
        text = text.strip().rstrip("/")
        parts = urllib.parse.urlsplit(text)
        if parts.scheme == "https" and parts.hostname or parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost"):
            return text
        port = self.settings["port"]
        raise sdk.Failed((f"{text!r} is not an https:// address. " if text else "Say where the other computer reaches this one. ")
                         + f"With Tailscale on both, run 'tailscale serve --bg --https=8443 {port}' on the computer that invites, "
                         "and its address is https://<its Tailscale name>:8443 ('tailscale status' shows the name). For a "
                         f"second Second Brain on the same computer it is http://127.0.0.1:{port}", "invalid_argument")

    # --- connections ------------------------------------------------------------------------------------

    def _listen(self, sdk):
        if self._port is None:
            self._port = sdk.net.listen(self.settings["port"], "_handle")

    def _try_listen(self, sdk):
        """Listen, if other computers are to reach this one. When the port is taken just now, _tend tries again."""
        if not self.settings["address"] or self._port is not None:
            return
        try:
            self._listen(sdk)
            deaf = ""
        except sdk.Failed as e:
            if not self._deaf:
                sdk.log.warning(f"the other computers can't reach this one: {e}")
            deaf = str(e)
        if deaf != self._deaf:
            self._deaf = deaf
            self._stir()

    def _begin(self, sdk, method, **args):
        """Start a thread of ours, at the next _tend if as many run now as may."""
        try:
            sdk.threading.start(method, args)
        except sdk.Failed:
            self._later.append((method, args))

    def _hello(self, sdk, **more):
        return {"t": "hello", "speaks": SPEAKS, "id": self.settings["id"], "name": self._name(), "platform": sdk.paths.get("platform"), **more}

    @staticmethod
    def _socket(sdk, address, key):
        """The stream of a new connection to an address."""
        return sdk.net.websocket(f"ws{address.removeprefix('http').rstrip('/')}/", headers={"Authorization": f"Bearer {key}"}, timeout=10)

    @staticmethod
    def _refusal(status):
        return REMOVED if status == 401 else f"no Second Brain answers there (HTTP {status})"

    def _tend(self, sdk):
        """Every second: dial the nodes that we reach and that are due, and give up the connections nobody is behind."""
        later, self._later = self._later, []
        for method, args in later:
            self._begin(sdk, method, **args)
        self._ticks += 1
        if self._ticks % 10 == 0:
            self._try_listen(sdk)
        if self._wanted() != self._called:                    # the setting was changed
            self._take_name(sdk)
            self._tell_view(sdk)
        now, computers = time.monotonic(), self.settings["computers"]
        for node, known in computers.items():
            if known["address"] and node not in self._dialing and now >= self._due.get(node, (0, 0))[0]:
                self._dialing.add(node)
                try:
                    sdk.threading.start("_dial", {"node": node, "address": known["address"]})
                except sdk.Failed:
                    self._dialing.discard(node)
                    raise
        for conn in list(self._conns.values()):
            if now - conn.heard > SILENT:
                self._hang_up(sdk, conn, "it went silent")
            elif conn.node and conn.node not in computers:
                self._hang_up(sdk, conn, "it was removed")

    def _dial(self, sdk, node, address):
        """One connection to a node that listens, from its opening to its end."""
        began, conn, why = time.monotonic(), None, "the connection ended"
        try:
            stream = self._socket(sdk, address, self.settings["secret_keys"].get(node, ""))
            for item in stream:
                if isinstance(item, (str, bytes)):
                    self._heard(sdk, conn, item)
                elif item.get("status") == 101:
                    conn = self._conns[item["id"]] = Connection(item["id"], node, self._label(node), stream)
                    self._send(sdk, conn, self._hello(sdk))
                elif "status" in item:
                    why = self._refusal(item["status"])
        except sdk.Failed as e:
            why = str(e)
        finally:
            steady = conn is not None and time.monotonic() - began > WAIT
            wait = 1 if steady else min(WAIT, 2 * self._due.get(node, (0, 0.5))[1])
            self._due[node] = (time.monotonic() + wait, wait)
            if conn is None:
                self._why[node] = why
            else:
                self._left(sdk, conn, why)
            self._dialing.discard(node)

    def _handle(self, sdk, request):
        """Our port: a node we know comes with its key, a new one with an invitation, and a person with a browser."""
        if request.get("websocket"):
            key, keys = request["headers"].get("authorization", "").removeprefix("Bearer ").encode(), self.settings["secret_keys"]
            node = next((n for n in self.settings["computers"] if n in keys and secrets.compare_digest(keys[n].encode(), key)), "")
            code = key.decode("latin-1")
            if not node and self._invitations.get(code, 0) < time.monotonic():
                return {"status": 401}
            self._conns[request["id"]] = Connection(request["id"], node, self._label(node) if node else "", code="" if node else code)
            return {"status": 101}
        if "path" in request:
            return {"status": 200, "headers": {"Content-Type": "text/plain; charset=utf-8"}, "body": PAGE}
        conn = self._conns.get(request["id"])
        if conn is None:
            return None
        if "message" in request:
            self._heard(sdk, conn, request["message"])
        elif request.get("closed"):
            self._left(sdk, conn, "the connection ended")
        elif not conn.code:                                   # opened (one with an invitation speaks first)
            self._send(sdk, conn, self._hello(sdk))

    def _met(self, sdk, conn, hello):
        """A node said who it is: it is connected from now on; or it came with an invitation, and gets its key."""
        if hello["speaks"] != SPEAKS:
            return self._hang_up(sdk, conn, "it runs another version of Second Brain: update both")
        if not conn.node:
            if self._invitations.pop(conn.code, 0) < time.monotonic():
                return self._hang_up(sdk, conn, "its invitation was used by another, or is too old")
            key = secrets.token_urlsafe(32)
            again = self._instead(hello["id"])
            name = self._enroll(sdk, hello["name"], "", key, hello["id"])
            self._send(sdk, conn, self._hello(sdk, key=key))  # it comes back with the key, on a connection of its own
            return self._begin(sdk, "_announce", text=f"{name} joined the network: it is connected to {self._name()} now.{again}")
        before, conn.platform = self._at.get(conn.node), hello["platform"]
        self._at[conn.node] = conn
        self._why.pop(conn.node, None)
        if before:
            self._hang_up(sdk, before, "it connected again")
        conn.timer = sdk.timers.every(PING, "_ping", {"id": conn.id})
        sdk.log.info(f"{conn.name} is connected")
        self._stir()
        self._renamed(sdk, conn, hello["name"])
        self._begin(sdk, "_sync", node=conn.node)

    def _ping(self, sdk, id):
        sdk.net.send(id, '{"t": "ping"}')

    def _hang_up(self, sdk, conn, why):
        """End a connection: ours to leave now, whenever its reader notices."""
        self._left(sdk, conn, why)
        if conn.stream is not None:
            conn.stream.close()
        else:
            sdk.net.close(conn.id)

    def _left(self, sdk, conn, why):
        """A connection is over: whoever waits on it hears so, and what we do for it stops. False if that was done."""
        if self._conns.pop(conn.id, None) is None:
            return False
        with self._lock:
            if self._at.get(conn.node) is conn:
                del self._at[conn.node]
            if conn.node and conn.node not in self._at:
                self._why[conn.node] = why
            waiting, conn.calls = list(conn.calls.values()), {}
        for replies in waiting:
            replies.put({"t": "lost"})
        for answer in list(conn.asked.values()):
            answer.put({"passed": True})
        for job in list(conn.jobs.values()):
            self._stop(sdk, job)
        for thread in list(conn.shown.values()):
            self._cancel(sdk, thread)
        if conn.timer:
            sdk.timers.cancel(conn.timer)
        if conn.timer and conn.node not in self._at:          # (it may have connected again before we saw this one end)
            sdk.log.info(f"{conn.name} is away: {why}")
            self._stir()
            if not self._gone.is_set():
                self._begin(sdk, "_sync", node=conn.node, wait=SETTLE)
        return True

    def _announce(self, sdk, text):
        """A notice for the person, on every front end; lost when none can show it."""
        try:
            sdk.conversations.notify("", {"type": "notice", "text": text})
        except sdk.Failed as e:
            sdk.log.info(f"no front end was told ({e}): {text}")

    # --- messages ---------------------------------------------------------------------------------------

    def _send(self, sdk, conn, message):
        """Send a message. Raises when it can't go, or the connection is over."""
        text = messages.pack(message, conn.name)
        # An answer goes as bytes, of which an observer of net.send hears only the size: it may be a secret, and where it is
        # only passed on, the kernel does not know that.
        if not sdk.net.send(conn.id, text.encode() if message["t"] == "answer" else text):
            raise sdk.Failed(f"{conn.name} is not connected", "unreachable", True)

    def _tell(self, sdk, conn, message):
        """Send a message that nobody needs any more once the connection is over."""
        try:
            self._send(sdk, conn, message)
        except sdk.Failed:
            pass

    def _heard(self, sdk, conn, text):
        """A message from another node, on the thread that reads its connection: whatever takes time goes elsewhere."""
        conn.heard = time.monotonic()
        m = messages.unpack(text, conn.name)
        kind, id = m["t"], m.get("id")
        if not conn.node and kind != "hello":                 # it came with an invitation, and may do nothing before it is paired
            return self._hang_up(sdk, conn, "it is not paired")
        if kind in ("result", "stream", "item", "ask"):
            with self._lock:
                if id in conn.calls:
                    return conn.calls[id].put(m)
            if kind == "ask":                                 # the call is over, and the work it began there goes on
                with sdk.scope(goes_on=True, **self._behind.get(id, {})):
                    self._show(sdk, conn, m)
        elif kind == "call":
            job = conn.jobs[id] = Job(m)
            try:
                job.thread = sdk.threading.start("_serve", {"conn": conn.id, "id": id})
            except sdk.Failed:
                conn.jobs.pop(id, None)
                self._tell(sdk, conn, {"t": "result", "id": id, "error": {
                    "message": "it is busy with other computers' calls", "code": "busy", "denied": False, "retryable": True}})
        elif kind == "more" and id in conn.jobs:
            conn.jobs[id].room.release(m["count"])
        elif kind == "cancel" and id in conn.jobs:
            self._stop(sdk, conn.jobs[id])
        elif kind == "answer":
            waiting = conn.asked.pop(m["question"], None)
            if waiting:
                waiting.put(m)
        elif kind == "drop":
            thread = conn.shown.pop(m["question"], None)
            if thread is None:                                # not put here yet: _show will see that it need not be
                conn.shown[m["question"]] = ""
            self._cancel(sdk, thread)
        elif kind == "plugins":
            if any(self._used(name) == conn.node for name in m["names"]):
                self._begin(sdk, "_sync", node=conn.node)
        elif kind == "view":
            conn.view, self._hosts[conn.node] = m, m.get("computer", "")
            self._stir()
            self._renamed(sdk, conn, m["name"])
        elif kind == "removed":
            self._hang_up(sdk, conn, REMOVED)
        elif kind == "hello":
            self._met(sdk, conn, m)

    # --- a call of ours, there --------------------------------------------------------------------------

    def _next(self, sdk, conn, replies):
        """What comes back next for a call. The questions it asks are put here on the way, as part of our own work."""
        while True:
            try:
                m = replies.get(timeout=0.2)
            except Empty:
                if sdk.threading.cancelled():
                    raise sdk.Failed("cancelled", "cancelled") from None
                continue
            if m["t"] == "ask":
                self._show(sdk, conn, m)
            elif m["t"] == "lost":
                raise sdk.Failed(f"the connection to {conn.name} was lost during the call, which may have run", "connection_lost")
            elif "error" in m:
                e = m["error"]
                why = conn.refused.get(m["id"]) if e["code"] == "refused" else ""
                text = f"On {conn.name}: {why or e['message']}"
                raise sdk.Denied(text, e["code"]) if e["denied"] else sdk.Failed(text, e["code"], e["retryable"])
            else:
                return m

    def _items(self, sdk, conn, id, replies):
        """The items of a stream there, for its reader here."""
        taken, over = 0, False
        try:
            yield                                             # taken by call(): from there on, leaving in any way ends it
            when_closed(lambda: replies.put({"t": "lost"}))   # its reader is gone while we wait here
            while True:
                m = self._next(sdk, conn, replies)
                if m["t"] == "result":
                    over = True
                    return
                yield m["item"]
                taken += 1
                if taken % (AHEAD // 2) == 0:
                    self._tell(sdk, conn, {"t": "more", "id": id, "count": AHEAD // 2})
        finally:
            self._done(sdk, conn, id, cancel=not over)

    def _done(self, sdk, conn, id, cancel=False):
        """Nobody waits for this call any more. A question that came with its result is still put."""
        with self._lock:
            replies = conn.calls.pop(id, None)
        conn.refused.pop(id, None)
        while replies and not replies.empty():
            m = replies.get()
            if m["t"] == "ask" and not cancel:
                self._show(sdk, conn, m)
        if cancel:
            self._tell(sdk, conn, {"t": "cancel", "id": id})

    # --- a call from there, here ------------------------------------------------------------------------

    def _serve(self, sdk, conn, id):
        """Run a call for another node, as work that came from there, and send back what it gives."""
        conn = self._conns.get(conn)
        job = conn and conn.jobs.get(id)
        if not job:
            return
        try:
            with sdk.scope(**{**job.call["tags"], "from_node": conn.name, "remote_call": id}):
                value = self._run(sdk, job.call["method"], job.call["args"], job.call["kwargs"])
                if self._streams(value):
                    job.stream = value
                    self._send(sdk, conn, {"t": "stream", "id": id})
                    who = f"the computer {conn.name}"         # what it yields it does as the work of whoever reads it: theirs too
                    while not (read := sdk.plugins.call("stream.next", [value.handle], by=who))["done"]:
                        job.room.acquire()
                        if job.over:
                            break
                        self._send(sdk, conn, {"t": "item", "id": id, "item": read["items"][0]})
                    value = None
            self._send(sdk, conn, {"t": "result", "id": id, "value": value})
        except Exception as e:  # noqa: BLE001 - whatever went wrong, somebody there is waiting to hear it
            self._tell(sdk, conn, {"t": "result", "id": id, "error": {
                "message": str(e), "code": getattr(e, "code", "error"), "denied": isinstance(e, sdk.Denied),
                "retryable": getattr(e, "retryable", False)}})
        finally:
            conn.jobs.pop(id, None)

    def _run(self, sdk, method, args, kwargs):
        """Make a call by its name, judged as any other. To what it calls, the caller is this plugin, so the calls
        that are about the caller itself are refused rather than done to us."""
        if method == "kinds.call":                            # as the member's own call: the kernel takes no kind from us
            given = {**dict(zip(("kind", "name", "args"), args)), **kwargs}
            if not any(m["name"] == given.get("name") for m in sdk.kinds.list(given.get("kind") or "")):
                raise sdk.Failed(f"no {given.get('kind')} is called {given.get('name')!r}: kinds.list(kind) has their names", "not_found")
            method, args, kwargs = given["name"], [], given.get("args") or {}
        about = method.partition(".")[0]
        if about in OURS or method in ("net.listen", "plugins.call"):
            raise sdk.Failed(f"{method} works only for what runs on this computer. A script can run here: "
                             "scripts.run_code(source)", "invalid_argument")
        if about == "plugins" and (args[0] if args else kwargs.get("name")) == self.name and method != "plugins.describe":
            raise sdk.Failed("a computer's network is changed on that computer: this call would end with it", "invalid_argument")
        if about == "config":
            owner, dot, _ = str(args[0] if args else kwargs.get("key") or "").partition(".")
            if not dot or owner == self.name:
                raise sdk.Failed("say whose setting it is, as in config.read(\"agent.max_steps\"). The network's own stay on "
                                 "their computer", "invalid_argument")
        there = sdk.context.get("from_node")
        return sdk.plugins.call(method, args, kwargs, by=f"the computer {there}" if there else "")

    @staticmethod
    def _streams(value):
        return hasattr(value, "handle") and hasattr(value, "close")

    @staticmethod
    def _stop(sdk, job):
        """Nobody waits for this job any more: what it waits in ends, and a stream and its reader are let go."""
        job.over = True
        job.room.release()
        if job.stream is not None:
            job.stream.close()                                # a quiet one as well, which no cancel would wake
        Network._cancel(sdk, job.thread)

    @staticmethod
    def _cancel(sdk, thread):
        try:
            if thread:
                sdk.threading.cancel(thread)
        except sdk.Failed:                                    # it is over already
            pass

    # --- questions --------------------------------------------------------------------------------------

    @capability("network", kind="dialog")
    def ask_there(self, sdk, dialog):
        """A question of the kernel's here. When work from another node raised it, it is that node's to answer (the web app
        and the terminal here leave it alone)."""
        id = dialog["id"]
        if dialog["kind"] == "cancel":
            for conn in list(self._conns.values()):
                if waiting := conn.asked.pop(id, None):
                    waiting.put({"passed": True})
                    self._tell(sdk, conn, {"t": "drop", "question": id})
            return None
        return self._ask_node(sdk, dialog["detail"].get("context") or {}, id, dialog, [])

    def _ask_node(self, sdk, tags, id, dialog, at):
        """The answer of the node that work with these tags came from. 'at' is the way from here to the node that asks."""
        conn = self._at.get(self._find(tags.get("from_node") or ""))
        if conn is None:
            raise sdk.Failed("no other computer's work asks this", "unavailable")
        waiting, answer = Queue(), None
        conn.asked[id] = waiting
        try:
            self._send(sdk, conn, {"t": "ask", "id": tags.get("remote_call"), "question": id, "dialog": dialog, "at": at})
            while answer is None:                             # an answer, or _left, on_unload or a cancel lets go of it
                try:
                    answer = waiting.get(timeout=0.2)
                except Empty:
                    if sdk.threading.cancelled():             # one passed on, which nobody waits for any more
                        self._tell(sdk, conn, {"t": "drop", "question": id})
                        raise sdk.Failed("cancelled", "cancelled") from None
        finally:
            conn.asked.pop(id, None)
        if "passed" in answer:
            raise sdk.Failed(f"nobody could be asked on {conn.name}", "unavailable")
        return answer["answer"]

    def _show(self, sdk, conn, m):
        """Put a question from another node here, on a thread of its own, so that it can be taken down again."""
        question = m["question"]
        if conn.shown.pop(question, None) is not None:        # it was answered there already
            return
        conn.shown[question] = ""
        try:
            thread = sdk.threading.start("_put", {"conn": conn.id, "call": m["id"], "question": question, "dialog": m["dialog"],
                                                    "at": m.get("at") or []})
        except sdk.Failed:
            conn.shown.pop(question, None)
            return self._tell(sdk, conn, {"t": "answer", "question": question, "passed": True})
        if question in conn.shown:                            # (or it is answered already)
            conn.shown[question] = thread

    def _put(self, sdk, conn, call, question, dialog, at):
        """Get a question of another node's answered, on the chain of the work that led to it, and send the answer back.
        It is for the node where the work started alone: when ours came from another node too, it goes on to that one
        as it is, and nothing here answers it. 'at': the nodes between that one and us, the nearest first."""
        conn = self._conns.get(conn)
        if conn is None:
            return
        try:
            if sdk.context.get("from_node"):
                reply = {"answer": self._ask_node(sdk, sdk.context, secrets.token_urlsafe(9), dialog, [conn.name, *at])}
            else:
                reply = {"answer": self._decide(sdk, conn, call, question, dialog, [conn.name, *at])}
        except sdk.Failed:
            reply = {"passed": True}
        finally:
            conn.shown.pop(question, None)
        self._tell(sdk, conn, {"t": "answer", "question": question, **reply})

    def _decide(self, sdk, conn, call, question, dialog, at):
        """The answer to a question that work of ours raised on another node. An approval is the approval mode's to give
        first, as for work here: lockdown refuses it, and yolo or auto (which can read the chat the work came from, as
        the other node can't) may allow it. Then the person's. Why a mode refused is kept for the call's error (_next).
        Raises when nobody could be asked."""
        detail, body, mode, why = dialog["detail"], dialog["body"], "ask", ""
        if dialog["kind"] == "approval":                      # in the words of the work here: there, it says that this computer started it
            body = detail["text"].replace(f"'{self.name}'", f"'{sdk.caller}'", 1)
            mode = "ask" if detail["person"] else sdk.approvals.mode()
        if mode != "ask":
            said, why = ("no", "") if mode == "lockdown" else self._allowed(sdk, "/".join(at), secrets.token_urlsafe(9), body, detail)
            if said == "no":
                conn.refused[call] = f"the approval mode {mode} did not allow it" + (f": {why}" if why else "")
            if said:
                return said
            body += f"\nWhy the approval mode {mode} asks: {why}" if why else ""
        *through, there = at
        where = f"On {there}" + (f", through {' and '.join(through)}" if through else "")
        answer = sdk.dialog.ask(f"{where}: {dialog['title']}"[:200], body, dialog["schema"])
        if answer is None and dialog["kind"] == "approval":   # closed, or nobody is at a screen here: a no is an answer, and this is none
            raise sdk.Failed("nobody answered", "unavailable")
        return answer

    def _allowed(self, sdk, node, question, what, asks):
        """What the approval mode here answers without the person, and why: "once", "no", or None to ask them."""
        work = self._weighing[question] = {"node": node, "asks": asks, "why": ""}
        try:
            with sdk.scope(unattended=True):                  # so a mode that would ask them refuses, and _put asks
                sdk.network.approve(node, what, question)
            return "once", ""
        except sdk.Denied as e:
            return "no" if e.code == "refused" else None, work["why"]
        finally:
            del self._weighing[question]

    # --- plugins used from another node -----------------------------------------------------------------

    @observe("approvals.set_mode")
    def _mode_changed(self, sdk, event):
        """The approval mode here changed: the connected nodes' pages, which show it, read it again."""
        self._tell_view(sdk)

    @observe("plugins")
    def _changed(self, sdk, event):
        """Plugins here started, stopped or were edited: the connected nodes hear which, as they may use them."""
        names = [c["name"] for c in event["changes"]]
        for conn in list(self._at.values()):
            self._tell(sdk, conn, {"t": "plugins", "names": names})
        self._tell_view(sdk)

    def _describe(self, sdk, name, plugin):
        """A plugin on another computer, as describe tells it there."""
        return self.call(sdk, name, "plugins.describe", [plugin])

    def _sync(self, sdk, node, wait=0):
        """Make the stand-ins for a node's plugins fit what runs there now. After a lost connection it waits a
        little first: most come back at once, and what requires them need not stop."""
        if wait and (self._gone.wait(wait) or node in self._at):
            return
        self._tell_view(sdk)
        with self._fitting:
            conn, name = self._at.get(node), self._label(node)
            closed = set()
            if conn:
                conn.running = {p["name"] for p in self.call(sdk, name, "plugins.list") if p["running"]}
                closed = {k["name"] for k in self.call(sdk, name, "kinds.defined") if k.get("closed") or k["definer"] == "kernel"}
            here = {p["name"]: p for p in sdk.plugins.list()}
            for plugin in self.settings["computers"].get(node, {}).get("uses", []):
                runs = plugin in here and here[plugin]["running"] and here[plugin]["tree"] == "workspace"
                try:
                    if conn is None or plugin not in conn.running:
                        if runs:
                            sdk.plugins.reload(plugin)        # it can't load, and its entry then says why
                        continue
                    path = f"{sdk.paths.get('plugins')}/{plugin}.py"
                    text = standin.source(name, self._describe(sdk, name, plugin), closed)
                    if not sdk.fs.exists(path) or sdk.fs.read(path) != text:
                        sdk.fs.write(path, text)              # the kernel sees the new file and loads it
                    elif not runs:
                        sdk.plugins.load(plugin)
                except sdk.Failed as e:
                    sdk.log.warning(f"{plugin}, used from {name}: {e}")
