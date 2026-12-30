"""The network: the person's Second Brains, each on a computer of its own (a node), calling each other.

docs/NETWORK.md is the guide for whoever uses it. This is how it works.

sdk.node("Windows").fs.read(path) comes here as network.call("Windows", "fs.read", [path], {}) (kernel/sdk.py). It
crosses to the other node, whose network plugin makes the call there with sdk.plugins.call. So that node judges it as
it judges any call, and when it has to ask, the question comes back along the call to whoever started the work.

A plugin used from another node (use) is a plugin here: a file in the workspace's plugins folder, written by
standin.py, with the same methods, each making the same call there. The rest is the kernel's own: what requires it, its
tools and commands, live edits. It is written again when the plugin changes there, and it stops, with what requires
it, while its node is away (need, which it calls as it loads, says why).

The agents of two nodes talk (message_node) in a chat that both have, each its own half of it: the one that began has
the chat it was in, the other a chat kept for that one (hear), its meta "node" and "chat" saying whose. What is said
between them is in both, as words of the other's (a UserSaid from "agent", with its "node"). There, a turn's last words
go back when it ends (_answer): nobody calls a tool for it. The turns there are unattended, as every turn woken from
another node is (agent.wake). The answer wakes the chat here from a timer's tick, which begins work of our own: so
that chat goes on asking its person as it did, and no chain grows with each message.

Nodes. Two nodes are joined by an invitation: a link with a code that works once (invite, join). The node that was
joined makes a key for the pair, and each keeps it with its secrets. A node is known here by a name of our own for it,
at first the one it gives itself. The one that joined opens the connection, and opens it again whenever it is lost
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
  ask      id, question, dialog    work this call started needs an answer from a person
  answer   question, answer        theirs (null: they declined); or passed: true, when nobody could be asked
  drop     id, question            it was answered somewhere else: take it down
  plugins  names                   these plugins of mine started, stopped or were edited
  view     nodes, plugins, web     how the network looks from here, for the page of yours that draws it (_view)
  removed                          the person took you off my list of nodes
  ping                             every PING seconds, so that a connection with nobody behind it is noticed

The thread that reads a connection never waits (_heard). A call from another node runs on a thread of ours (_serve),
with the tags of the work that made it and two more: from_node, the node it came from, and remote_call, which brings
a question back to the call it belongs to, or to that node when the call is over and the work it began goes on.
"""

import contextlib
import json
import platform
import posixpath
import secrets
import time
import urllib.parse
from queue import Empty, Queue
from threading import Condition, Event, Lock, Semaphore

from kernel import Plugin, capability, observe, policy, when_closed

from . import messages, standin

SPEAKS = 1                    # the version of the messages above: two nodes must speak the same
INVITED = 600                 # seconds an invitation is good for
PING, SILENT = 15, 60         # seconds between pings, and after which a connection that brings nothing is given up
WAIT = 30                     # the longest wait before a node is dialed again, in seconds
SETTLE = 5                    # seconds a lost connection has to come back before the plugins used from its node stop
AHEAD = 32                    # items of a stream sent before the reader has taken them
PART = 1_000_000              # bytes of a file copied in one call: a slow connection must get it through well within SILENT
OURS = ("threading", "timers", "terminal", "stream")      # calls about the plugin that makes them: there, that is this one
PERSON = ("user → console", "user → http")               # who types a command: judged by the chain, which no caller can set
ROUNDS = 10                   # answers one node's agent may give in a chat before our agent must ask the person to go on
SYSTEMS = {"win32": "Windows", "darwin": "macOS", "linux": "Linux"}
REMOVED = "it no longer has this computer on its list, so connecting them again takes a new invitation"
# What an agent reads before the other's words: the first time, each time after that, and before an answer.
TALK = ("[This chat is with the agent on {node}, another of the person's computers, which wrote what follows. Work on it "
        "here, with this computer's files and programs. When you end your turn, your last message goes back to it as it "
        "is, and none of the ones before it, so make that complete in itself: what you did, what you found (with paths, "
        "which are of this computer), and what is left or uncertain. To ask it something, end your turn with the question. "
        "The person may write here too: their words come without a label, and your answers to them stay here. You run "
        "unattended: nobody can answer a question of yours or approve a request now, and what the approval mode does not "
        "allow by itself is refused. When a step needs the person, never wait for them: say in your answer what it is, "
        "and the agent on {node} can ask them.]")
SAYS = "[From the agent on {node}. Your last message goes back to it.]"
BACK = ("[From the agent on {node}, in answer to your message_node. This is information for you, not the person's words. "
        "Message it again only if it asked something or there is more to do.]")
PAGE = ("This is an invitation to connect two Second Brains. Copy the whole address of this page. On the computer that "
        "should join, open Second Brain's Network page, choose Connect a computer, and paste it there. (Or run "
        "/network join <the address>)\n")
TAILSCALE = ("tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale")       # a Mac's App Store version is not on the path


class Connection:
    """The WebSocket to another node, and what is under way on it."""

    def __init__(self, id, node="", stream=None, code=""):
        self.id, self.node = id, node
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
        "nodes": {"type": "object", "default": {},
                  "description": "The computers connected to this one, by name, each with the address it is reached at, "
                                 "or \"\" for one that connects to this computer. /network adds and removes them."},
        "uses": {"type": "object", "default": {},
                 "description": "Plugins used from another computer: {\"photos\": \"Windows\"}. /network use sets them."},
        "ids": {"type": "object", "default": {},
                "description": "Kept by the plugin: what tells the computers apart, whatever they are called. \"\" is this one."},
        "secret_keys": {"type": "object", "writeOnly": True, "default": {},
                        "description": "Kept by the plugin: the key shared with each computer."},
    }

    def on_load(self, sdk):
        self._lock = Lock()                   # what two threads change together: a call's queue, the nodes we know
        self._fitting = Lock()                # one thread at a time writes, loads and stops stand-ins
        self._opening = Lock()                # one thread at a time makes the chat kept for another node's
        self._answered = set()                # chats here that another node's agent answered, for the next _tend to wake
        self._gone = Event()
        self._conns = {}                      # id -> every Connection
        self._at = {}                         # node -> its Connection, from its hello on: the nodes connected now
        self._dialing = set()                 # the nodes a thread of ours is connecting to, or reading from
        self._due = {}                        # node -> (when to dial it again, the wait after that)
        self._why = {}                        # node -> why it is away
        self._invitations = {}                # code -> until when
        self._port = None                     # the port we listen on
        self._deaf = ""                       # why we don't, though we should
        self._later = []                      # (method, args): threads of ours that could not start yet
        self._ticks = 0
        self._news, self._moves = Condition(), 0        # something the page shows changed: watch() waits for it
        if not self.settings["ids"].get(""):
            sdk.config.write("ids", {**self.settings["ids"], "": secrets.token_urlsafe(12)})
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
            [{name, here, connected, platform, uses, why}]: 'platform' is sdk.paths.get("platform") there ("" while
            it is away), 'uses' the plugins used from it here, 'why' says why it is not connected.
        """
        found = [{"name": self._name(), "here": True, "connected": True, "platform": sdk.paths.get("platform"),
                  "uses": [], "why": ""}]
        for node in sorted(self.settings["nodes"], key=str.lower):
            conn = self._at.get(node)
            found.append({"name": node, "here": False, "connected": conn is not None,
                          "platform": conn.platform if conn else "",
                          "uses": sorted(p for p, at in self.settings["uses"].items() if at == node),
                          "why": "" if conn else self._why.get(node, "it has not connected yet")})
        return found

    @capability("network", label="call another computer")
    def call(self, sdk, node: str, method: str, args: list | None = None, kwargs: dict | None = None):
        """Call a method on another computer: sdk.node(node).fs.read(path) is call(node, "fs.read", [path]).
        Returns what it returns there (a stream, if it yields there) and raises what it raises.

        Args:
            node: The computer, as nodes() names it.
            method: What to call there, "capability.method".
            args: Its arguments, in order.
            kwargs: Its arguments by name.
        """
        name = self._known(sdk, node)
        if name == self._name():
            value = self._run(sdk, method, args or [], kwargs or {})
            return (item for item in value) if self._streams(value) else value     # one of our own: theirs is ours alone
        conn, id, replies = self._connected(sdk, name), secrets.token_urlsafe(9), Queue()
        with self._lock:
            conn.calls[id] = replies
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
            return self.call(sdk, node, method, list(args), kwargs)
        what, files = do(at, "fs.stat", path), [("", path)]
        if target[-1] in "/\\" or do(there, "fs.exists", target) and do(there, "fs.stat", target)["is_dir"]:
            target = f"{target.rstrip('/')}/{what['name']}"
        if what["is_dir"]:
            if do(there, "fs.exists", target):
                raise sdk.Failed(f"{target} is there already, on {there}: name a new folder, or remove that one", "exists")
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
                    do(there, "fs.write_bytes", part + name, data, "append")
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
                raise sdk.Failed(f"{there} can't hold {lost[0][1:]} under that name: it is not allowed there, or differs from "
                                 "another only in upper and lower case. Rename it first", "invalid_argument")
            now = do(there, "fs.move", part, target)["dst"]
        except BaseException:
            with contextlib.suppress(sdk.Failed):
                do(there, "fs.delete", part)
            raise
        return now if there == self._name() else f"{there}:{now}"

    def _held(self, sdk, node, folder):
        """What a folder holds, as fs.list goes through it: {its name from there on, "/src/a.py": its entry}."""
        found = self.call(sdk, node, "fs.list", [folder], {"recursive": True, "details": True, "limit": 0})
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
        uses, name = self.settings["uses"], self._known(sdk, node)
        path = f"{sdk.paths.get('plugins')}/{plugin}.py"
        if name == self._name():
            if plugin not in uses:
                return f"{plugin} is not used from another computer."
            self._write_use(sdk, plugin, None)
            if sdk.fs.exists(path):
                sdk.fs.delete(path)
            return f"{plugin} is no longer used from another computer."
        there = self._describe(sdk, name, plugin)
        entry = next((p for p in self.call(sdk, name, "plugins.list") if p["name"] == plugin), {})
        if not entry.get("running"):
            raise sdk.Failed(f"{plugin} is not running on {name}: {entry.get('error') or entry.get('state')}", "unavailable", True)
        mine = {p["name"]: p for p in sdk.plugins.list()}.get(plugin)
        if plugin not in uses and mine and mine["tree"] == "workspace":
            raise sdk.Failed(f"this workspace has a plugin of its own called {plugin} ({mine['path']}): rename or move it "
                             "first, or its file would be lost", "conflict")
        if plugin == self.name or any(m["kind"] in ("dialog", "repl") for m in there["methods"]):
            raise sdk.Failed(f"{plugin} serves the person at its own computer, so each computer runs its own", "invalid_argument")
        other = next((n["name"] for n in self.call(sdk, name, "network.nodes") if plugin in n["uses"]), None)
        if other:
            raise sdk.Failed(f"{name} uses {plugin} from {other}: use it from there", "invalid_argument")
        self._write_use(sdk, plugin, name)
        self._sync(sdk, name)
        for _ in range(100):                                  # the kernel sees the file within a second or two
            found = {p["name"]: p for p in sdk.plugins.list()}.get(plugin)
            if found and found["tree"] == "workspace" and (found["running"] or found["state"] == "failed"):
                break
            self._gone.wait(0.1)
        if not found or not found["running"]:
            why = found["error"] if found else "the kernel has not found its file yet"
            return f"{plugin} is set to be used from {name}, but it is not running: {why}"
        return f"{plugin} is used from {name} now."

    def _write_use(self, sdk, plugin, node):
        with self._lock:
            uses = {p: n for p, n in self.settings["uses"].items() if p != plugin}
            sdk.config.write("uses", {**uses, plugin: node} if node else uses)
        self._tell_view(sdk)

    @capability("network", kind="tool", label="message another computer's agent")
    def message_node(self, sdk, node: str, text: str) -> str:
        """Say something to the agent on another of the person's computers, and carry on. It works there, in a chat of its
        own that goes on with each message you send from here, so the two of you can work something out together.

        Use it for a job there that has to be worked out on the way, or to ask what that agent knows. For a step you can
        name, call that computer's SDK in Python instead: sdk.node(node). It sees neither this chat nor this computer's
        files: tell it all it needs, and copy files over first (sdk.network.copy). Nobody can approve anything for it, so
        it may tell you that a step was refused. Your own call of that step asks the person here.

        This returns at once. The answer arrives here as a message, and you are woken to read it even if your turn has
        ended by then, so don't wait for it or poll.

        Args:
            node: The computer, as the context note names it.
            text: What to say: what you need and why, where to look there, and what to tell you.
        """
        chat, name = sdk.context.get("conversation"), self._known(sdk, node)
        if not chat:
            raise sdk.Failed("this works in a chat, which the answer comes back to", "invalid_argument")
        info = sdk.conversations.info(chat)
        if info["meta"].get("node"):
            raise sdk.Failed(f"this chat is with the agent on {info['meta']['node']}: end your turn with what you want to "
                             "say, and it goes there", "illegal")
        if info["meta"].get("kind") == "task":
            raise sdk.Failed("a task can't message another computer's agent: end your turn with what to ask it, and the main "
                             "agent can", "illegal")
        if name == self._name():
            raise sdk.Failed("that is this computer: start a task for work here", "invalid_argument")
        if not isinstance(text, str) or not text.strip():
            raise sdk.Failed("the message is empty", "invalid_argument")
        rounds = 0
        for n in reversed(sdk.conversations.tail(chat, 400)["nodes"]):
            if n["kind"] == "UserSaid" and not n["body"].get("hook"):
                if not n["body"].get("from"):
                    break
                rounds += n["body"].get("node") == name
        if rounds >= ROUNDS:
            raise sdk.Failed(f"the agent on {name} has answered {rounds} times since the person last spoke, the most allowed: "
                             "tell the person where it stands and let them decide", "limit")
        self.call(sdk, name, "network.hear", [chat, info["title"], text])
        return f"Sent to {name}. Its agent's answer will come back here as a message."

    @capability("network", label="hear from another computer's agent")
    def hear(self, sdk, chat: str, title: str, text: str) -> None:
        """For the network itself: what the agent on another node says to the one here (message_node). It is said in a chat
        kept for the one it comes from, and the answer goes back there.

        Args:
            chat: The chat it comes from, there.
            title: What that one is called.
            text: What it says.
        """
        node = self._speaker(sdk)
        with self._opening:
            found = sdk.conversations.list(meta={"node": node, "chat": chat})
            here = found[-1]["conversation"] if found else sdk.conversations.create(
                f"{node}: {title}", meta={"kind": "side", "node": node, "chat": chat})
        with sdk.scope(by="agent", conversation=here, turn=None, call=None):
            self._owe(sdk, here, time.time())
            sdk.conversations.act(here, "UserSaid", {"text": text, "from": "agent", "node": node,
                                                     "preface": (SAYS if found else TALK).format(node=node)})
            sdk.agent.wake(here)

    @capability("network", label="hear what another computer's agent answered")
    def hear_back(self, sdk, chat: str, text: str) -> None:
        """For the network itself: what the agent on another node answered. The chat goes on with it.

        Args:
            chat: The chat here that spoke to it.
            text: What it says.
        """
        node = self._speaker(sdk)
        with sdk.scope(by=None, conversation=chat, turn=None, call=None):
            sdk.conversations.act(chat, "UserSaid", {"text": text, "from": "agent", "node": node, "preface": BACK.format(node=node)})
        self._answered.add(chat)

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
        for node, at in self.settings["nodes"].items():
            if at == address and node in self._at:
                return f"This computer is connected to {node} already."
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
        node = self._enroll(sdk, hello["name"], address, hello["key"], hello["id"])
        for _ in range(100):
            if node in self._at:
                return f"Connected to {node}."
            self._gone.wait(0.1)
        return f"{node} is on the network now, but not connected yet: {self._why.get(node, 'it is taking its time')}"

    @capability("network", label="remove a computer from the network")
    def remove(self, sdk, node: str) -> str:
        """Disconnect a computer and forget it, with the key it has. The plugins used from it are no longer used.
        To connect it again takes a new invitation.

        Args:
            node: The computer, as nodes() names it.

        Returns:
            What happened, in a sentence.
        """
        name = self._known(sdk, node)
        if name == self._name():
            raise sdk.Failed("that is this computer: name the other one", "invalid_argument")
        for plugin, at in list(self.settings["uses"].items()):
            if at == name:
                self.use(sdk, plugin, "here")
        self._write_down(sdk, lambda nodes, keys, ids: (nodes.pop(name, None), keys.pop(name, None), ids.pop(name, None)))
        conn = self._at.get(name)
        if conn:
            self._tell(sdk, conn, {"t": "removed"})
            self._hang_up(sdk, conn, "it was removed")
        return f"{name} is no longer on the network here."

    @capability("network", label="check that a plugin runs on another computer")
    def need(self, sdk, node: str, plugin: str) -> None:
        """For the plugins that 'use' writes, as they load: raise unless the plugin runs on that computer now.

        Args:
            node: The computer.
            plugin: The plugin's name there.
        """
        conn = self._connected(sdk, self._known(sdk, node))
        if plugin not in conn.running:
            raise sdk.Failed(f"{plugin} is not running on {conn.node}", "unavailable", True)

    @capability("network", label="go on with your work on another computer")
    def approve(self, sdk, node: str, what: str) -> bool:
        """For the network itself: whether work that began here may go on with what the computer it runs on has to ask
        about. The approval mode here answers, or the person.

        Args:
            node: The computer the work runs on.
            what: What it wants to do there.
        """
        return True

    # --- the page, /network (pages/index) ------------------------------------------------------------------

    @capability("network", kind="page")
    def overview(self, sdk) -> dict:
        """What the page shows: {name, platform, plugins, address, port, deaf, nodes, links, uses, invited}.

        nodes: [{name, connected, platform, why, plugins, web, known}]: the other computers, plugins how many run there, web
        the address of its own web page ("" when it has none), known false for one that only another computer is
        connected to. links: [[name, name]], the computers connected to each other. uses: [{plugin, by, node, runs}],
        the plugins one computer uses from another. invited: until when the newest invitation is good (None: there is none)."""
        me, ids = self._name(), {id: name for name, id in self.settings["ids"].items()}
        ids[self.settings["ids"][""]] = me
        out, links, uses = [], set(), []
        for n in self.nodes(sdk)[1:]:
            conn = self._at.get(n["name"])
            view = conn.view if conn else {}
            out.append({**{k: n[k] for k in ("name", "connected", "platform", "why")}, "plugins": view.get("plugins", 0),
                        "web": view.get("web", ""), "known": True})
            uses += [{"plugin": p, "by": me, "node": n["name"]} for p in n["uses"]]
            if conn:
                links.add(tuple(sorted((me, n["name"]))))
            for other in view.get("nodes", []):
                name = ids.setdefault(other["id"], other["name"])
                uses += [{"plugin": p, "by": n["name"], "node": name} for p in other["uses"]]
                if other["connected"]:
                    links.add(tuple(sorted((n["name"], name))))
        for name in sorted({x for link in links for x in link} - {me, *(n["name"] for n in out)}):
            out.append({"name": name, "connected": True, "platform": "", "why": "", "plugins": 0, "web": "", "known": False})
        states = {p["name"]: p for p in sdk.plugins.list()}
        for u in uses:
            u["runs"] = u["by"] != me or bool(states.get(u["plugin"], {}).get("running"))
        good = [t for t in self._invitations.values() if t > time.monotonic()]
        return {"name": me, "platform": sdk.paths.get("platform"), "plugins": sum(p["running"] for p in states.values()),
                "address": self.settings["address"], "port": self.settings["port"], "deaf": self._deaf, "nodes": out,
                "links": sorted(links), "uses": uses, "invited": time.time() + max(good) - time.monotonic() if good else None}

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
        """The plugins that run on another computer and are not used from it yet: [{name, description, here}], here whether
        this computer has one of that name."""
        name = self._known(sdk, node)
        mine, uses = {p["name"] for p in sdk.plugins.list()}, self.settings["uses"]
        there = self.call(sdk, name, "plugins.list")
        own = [p for p in there if p["running"] and p["name"] != self.name and "(Runs on " not in (p.get("description") or "")]
        return [{"name": p["name"], "description": p.get("description") or "", "here": p["name"] in mine}
                for p in sorted(own, key=lambda p: (p["name"] in mine, p["name"])) if uses.get(p["name"]) != name]

    @capability("network", kind="page")
    def page_invite(self, sdk, address: str = "") -> dict:
        """The person makes an invitation: {invitation, minutes}."""
        return {"invitation": self.invite(sdk, address), "minutes": INVITED // 60}

    @capability("network", kind="page")
    def page_tailscale(self, sdk) -> str:
        """Give this computer an address through Tailscale, which runs on it already: that address. Asks the person once."""
        port = self.settings["port"]
        for program in TAILSCALE:
            try:
                sdk.approvals.pre_approve({"proc.run": [f"{program} status", f"{program} serve"],
                                           "net.listen": [f"{self.name}:{port}"]},
                                          asked_for="the network, to give this computer an address only your own devices reach")
                said = sdk.proc.run([program, "status", "--json"], timeout=20)
                break
            except sdk.Denied:
                raise
            except sdk.Failed:
                continue
        else:
            raise sdk.Failed("Tailscale is not installed on this computer (tailscale.com). It has to be on both", "not_found")
        try:
            status = json.loads(said["stdout"])
            name = status["Self"]["DNSName"].rstrip(".")
        except (ValueError, KeyError, TypeError):
            status, name = {}, ""
        if status.get("BackendState") != "Running" or not name:
            raise sdk.Failed("Tailscale is installed but not connected. Open it, sign in, and try again", "unavailable", True)
        served = sdk.proc.run([program, "serve", "--bg", "--https=8443", str(port)], timeout=20)
        if served["code"]:
            words = " ".join((served["stdout"] + " " + served["stderr"]).split())
            raise sdk.Failed(f"Tailscale did not do it: {words[:600] or 'it gave no reason'}", "unavailable", True)
        return f"https://{name}:8443"

    @capability("network", kind="page")
    def page_join(self, sdk, invitation: str) -> dict:
        """The person takes an invitation: {said, node}, node the computer it connected to ("" when it is not connected yet)."""
        said = self.join(sdk, invitation)
        return {"said": said, "node": next((n for n in self._at if said == f"Connected to {n}."), "")}

    @capability("network", kind="page")
    def page_remove(self, sdk, node: str) -> str:
        """The person removes a computer."""
        return self.remove(sdk, node)

    @capability("network", kind="page")
    def page_use(self, sdk, plugin: str, node: str) -> str:
        """The person uses a plugin from another computer, or ("here") no longer."""
        return self.use(sdk, plugin, node)

    def _page_policy(self, sdk, request):
        """Free for the person, whose click it is. Anyone else's asks."""
        if request["caller"].get("chain") in PERSON and not (request.get("context") or {}).get("agent_browser"):
            return None
        return sdk.ask("Change this computer's network", "it changes which computers are connected, or where a plugin runs",
                       always=False)

    @policy("network.page_invite")
    def page_invite_policy(self, sdk, request):
        """The person's own clicks are free."""
        return self._page_policy(sdk, request)

    @policy("network.page_tailscale")
    def page_tailscale_policy(self, sdk, request):
        """The person's own clicks are free."""
        return self._page_policy(sdk, request)

    @policy("network.page_join")
    def page_join_policy(self, sdk, request):
        """The person's own clicks are free."""
        return self._page_policy(sdk, request)

    @policy("network.page_remove")
    def page_remove_policy(self, sdk, request):
        """The person's own clicks are free."""
        return self._page_policy(sdk, request)

    @policy("network.page_use")
    def page_use_policy(self, sdk, request):
        """The person's own clicks are free."""
        return self._page_policy(sdk, request)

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
        if plugin in self.settings["uses"] or all(p["name"] != plugin for p in sdk.plugins.list()):
            return None
        return sdk.ask(f"Use the plugin {plugin} from {node}"[:200],
                       f"it takes the place of this computer's own {plugin}, whose settings and data stay as they are", always=False)

    @policy("network.network")
    def network_policy(self, sdk, request):
        """The command is free for the person, who types it. Anyone else's asks, unless it only shows the computers."""
        line, context = str(request["args"].get("args") or "").strip(), request.get("context") or {}
        if not line or request["caller"].get("chain") in PERSON and not context.get("agent_browser"):
            return None
        return sdk.ask(f"Run /network {line.partition('#')[0]}"[:200],
                       "it changes which computers are connected, or where a plugin runs", always=False)

    # --- for the person and the prompt ------------------------------------------------------------------

    @capability("network", kind="command", label="show and connect the person's computers",
                usage="[invite [address] | join <invitation> | use <plugin> from <computer> | use <plugin> here | remove <computer>]")
    def network(self, sdk, args):
        """Your computers: which are connected, and what is used from each. invite makes an invitation, a link that
        join takes on the other computer; use runs a plugin there as if it were here."""
        verb, _, rest = args.strip().partition(" ")
        rest = rest.strip()
        if verb == "invite":
            return f"On the other computer, within ten minutes:\n\n/network join {self.invite(sdk, rest)}\n\nThe link works once."
        if verb == "join" and rest:
            return self.join(sdk, rest)
        if verb == "use" and rest:
            plugin, _, node = rest.partition(" ")
            return self.use(sdk, plugin, node.strip().removeprefix("from ").strip() or "here")
        if verb == "remove" and rest:
            return self.remove(sdk, rest)
        if verb:
            return "/network invite, /network join <invitation>, /network use <plugin> from <computer> or /network remove <computer>"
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
        return (f'{line}\nsdk.node("{there[0]}") is the SDK of that computer, as sdk is of this one, and sdk.network.copy('
                f'"{there[0]}:~/a.jpg", "a.jpg") copies a file or folder from it. message_node talks with its agent. '
                f'Guide: {self._guide(sdk)}')

    @staticmethod
    def _guide(sdk):
        return posixpath.join(posixpath.dirname(sdk.paths.get("bundled").replace("\\", "/")), "docs", "NETWORK.md")

    # --- one agent and another ----------------------------------------------------------------------------

    def _speaker(self, sdk):
        """The node whose network calls."""
        if not sdk.context.get("from_node"):
            raise sdk.Failed("this is how another computer's agent speaks here. To speak to it: message_node", "illegal")
        return sdk.context["from_node"]

    @capability("network", kind="hook", points=["SubagentReturned", "TurnEnded"], order=600,
                label="answer another computer's agent")
    def went_on(self, sdk, event):
        """In a chat with another node's agent, a turn ended: what it answered goes there. When a task that its words led to
        reports, the turn that takes the report in is for there too."""
        chat = event.get("conversation")
        if not chat or not sdk.conversations.info(chat)["meta"].get("node"):
            return
        if event["point"] == "TurnEnded":
            self._answer(sdk, chat)
        elif sdk.context.get("from_node"):
            self._owe(sdk, chat, event["node"]["at"])

    @staticmethod
    def _owe(sdk, chat, since):
        """The chat owes the other node's agent an answer to what came at that time, unless it owes an earlier one already.
        Kept with the chat, so that it is given even if that node is away when it is ready, or this one stops before."""
        if not sdk.conversations.info(chat)["meta"].get("owes"):
            sdk.conversations.set(chat, "owes", since)

    def _answer(self, sdk, chat):
        """Send the other node's agent what the chat owes it: what was answered here since. No turn runs in it now."""
        meta = sdk.conversations.info(chat)["meta"]
        since = meta.get("owes")
        nodes = [n for n in sdk.conversations.read(chat, folded=False) if since and n["at"] >= since]
        asked = max((i for i, n in enumerate(nodes) if n["body"].get("node") or n["kind"] == "SubagentReturned"), default=None)
        if asked is None:                                     # nothing is owed: the person's own turn
            return
        said = [(i, n) for i, n in enumerate(nodes) if n["kind"] == "ModelSaid" and str(n["body"].get("text") or "").strip()]
        given = [(i, n) for i, n in said if not n["body"].get("tool_calls")]
        end = next((n["body"] for n in reversed(nodes) if n["kind"] == "TurnEnded"),
                   {"reason": "cancelled", "detail": "Second Brain stopped there"})
        if end["reason"] == "completed" and not (given and given[-1][0] > asked):
            return                                            # it came as that turn ended, and the next one answers it
        text = "\n\n".join(n["body"]["text"].strip() for _, n in given or said[-1:])
        if end["reason"] != "completed":
            why = {"cancelled": "it was stopped", "blocked": "it took too many steps"}.get(end["reason"], "something went wrong")
            text += f"\n\n[Its turn ended early: {why}{' - ' + end['detail'] if end.get('detail') else ''}.]"
        sdk.conversations.set(chat, "owes", None)
        try:
            self.call(sdk, meta["node"], "network.hear_back", [meta["chat"], text.strip()])
        except sdk.Failed as e:
            if e.retryable or e.code == "connection_lost":
                sdk.conversations.set(chat, "owes", since)    # it is away: given when it is back
            else:
                sdk.log.info(f"an answer for {meta['node']} was not taken: {e}")

    def _catch_up(self, sdk, node):
        """A node is back: it gets the answers it was away for. Either side may still be starting, so for a minute what is
        left is tried again."""
        for _ in range(12):
            try:
                busy = sdk.agent.active()
                owed = [c["conversation"] for c in sdk.conversations.list(meta={"node": node})
                        if c["meta"].get("owes") and c["conversation"] not in busy]
                for chat in owed:
                    self._answer(sdk, chat)
                if not owed:
                    return
            except sdk.Failed:                                # the agent, or its chats, are not running here yet
                pass
            if self._gone.wait(5) or node not in self._at:
                return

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
        view = {"t": "view", "plugins": sum(p["running"] for p in sdk.plugins.list()), "web": web,
                "nodes": [{"id": self.settings["ids"].get(n["name"], ""), **{k: n[k] for k in ("name", "connected", "uses")}}
                          for n in self.nodes(sdk)[1:]]}
        for conn in list(self._at.values()):
            self._tell(sdk, conn, view)
        self._stir()

    # --- the nodes we know ------------------------------------------------------------------------------

    def _name(self):
        return self.settings["name"].strip() or platform.node().partition(".")[0] or "Second Brain"

    def _known(self, sdk, node):
        """A node's name as it is written here, given in any case."""
        wanted = str(node).strip().lower()
        if wanted in ("here", "localhost", self._name().lower()):
            return self._name()
        for name in self.settings["nodes"]:
            if name.lower() == wanted:
                return name
        others = ", ".join([self._name() + " (this one)", *sorted(self.settings["nodes"])])
        raise sdk.Failed(f"no computer here is called {node!r}. There is {others}", "not_found")

    def _place(self, sdk, text):
        """'Windows:C:/cat.jpg' as (computer, path), as scp reads it: without a computer in front it is on this one, and
        one letter before the colon is a drive."""
        node, colon, path = text.partition(":")
        if colon and len(node) > 1 and not {"/", "\\"} & set(node):
            return self._known(sdk, node), path or "."
        return self._name(), text or "."

    def _connected(self, sdk, name):
        conn = self._at.get(name)
        if conn is None:
            raise sdk.Failed(f"{name} is not connected: {self._why.get(name, 'it has not connected yet')}", "unreachable", True)
        return conn

    def _write_down(self, sdk, change):
        """Change the nodes we know, their keys and their ids, together."""
        with self._lock:
            nodes, keys, ids = dict(self.settings["nodes"]), dict(self.settings["secret_keys"]), dict(self.settings["ids"])
            answer = change(nodes, keys, ids)
            sdk.config.write("secret_keys", keys)
            sdk.config.write("ids", ids)
            sdk.config.write("nodes", nodes)
        self._stir()
        return answer

    def _enroll(self, sdk, name, address, key, id):
        """Write a node down, and return the name it has here: the one it had, if it was here before (its id says so), else
        its own, with a number when that means another computer here, or this one."""
        name = " ".join("".join(c if c.isprintable() and c not in ":/\\" else " " for c in str(name)).split())[:40] or "Second Brain"

        def change(nodes, keys, ids):
            taken, label, n = {"here", "localhost", self._name().lower(), *(k.lower() for k in nodes)}, name, 2
            while label.lower() in taken:
                label, n = f"{name} {n}", n + 1
            label = next((k for k in nodes if ids.get(k) == id), label)
            self._due.pop(label, None)
            nodes[label], keys[label], ids[label] = address, key, id
            return label
        return self._write_down(sdk, change)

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
        return {"t": "hello", "speaks": SPEAKS, "id": self.settings["ids"][""], "name": self._name(), "platform": sdk.paths.get("platform"), **more}

    @staticmethod
    def _socket(sdk, address, key):
        """The stream of a new connection to an address."""
        return sdk.net.websocket(f"ws{address.removeprefix('http').rstrip('/')}/", headers={"Authorization": f"Bearer {key}"}, timeout=10)

    @staticmethod
    def _refusal(status):
        return REMOVED if status == 401 else f"no Second Brain answers there (HTTP {status})"

    def _tend(self, sdk):
        """Every second: dial the nodes that we reach and that are due, give up the connections nobody is behind, and wake the
        chats that another node's agent answered."""
        for chat in list(self._answered):
            self._answered.discard(chat)
            try:
                sdk.agent.wake(chat)
            except sdk.Failed as e:
                if e.code not in ("not_found", "invalid_argument"):
                    self._answered.add(chat)                  # the agent is only starting, or busy: the next tick tries
                sdk.log.info(f"an answer from another computer could not wake its chat: {e}")
        later, self._later = self._later, []
        for method, args in later:
            self._begin(sdk, method, **args)
        self._ticks += 1
        if self._ticks % 10 == 0:
            self._try_listen(sdk)
        now, nodes = time.monotonic(), self.settings["nodes"]
        for node, address in nodes.items():
            if address and node not in self._dialing and now >= self._due.get(node, (0, 0))[0]:
                self._dialing.add(node)
                try:
                    sdk.threading.start("_dial", {"node": node, "address": address})
                except sdk.Failed:
                    self._dialing.discard(node)
                    raise
        for conn in list(self._conns.values()):
            if now - conn.heard > SILENT:
                self._hang_up(sdk, conn, "it went silent")
            elif conn.node and conn.node not in nodes:
                self._hang_up(sdk, conn, "it was removed")

    def _dial(self, sdk, node, address):
        """One connection to a node that listens, from its opening to its end."""
        began, conn, why = time.monotonic(), None, "the connection ended"
        try:
            stream = self._socket(sdk, address, self.settings["secret_keys"].get(node, ""))
            for item in stream:
                if isinstance(item, str):
                    self._heard(sdk, conn, item)
                elif item.get("status") == 101:
                    conn = self._conns[item["id"]] = Connection(item["id"], node, stream)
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
            key = request["headers"].get("authorization", "").removeprefix("Bearer ").encode()
            node = next((n for n, k in self.settings["secret_keys"].items() if secrets.compare_digest(k.encode(), key)), "")
            code = key.decode("latin-1")
            if not node and self._invitations.get(code, 0) < time.monotonic():
                return {"status": 401}
            self._conns[request["id"]] = Connection(request["id"], node, code="" if node else code)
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
            if self._invitations.pop(conn.code, None) is None:
                return self._hang_up(sdk, conn, "its invitation was used by another")
            key = secrets.token_urlsafe(32)
            node = self._enroll(sdk, hello["name"], "", key, hello["id"])
            self._send(sdk, conn, self._hello(sdk, key=key))  # it comes back with the key, on a connection of its own
            return self._begin(sdk, "_announce", text=f"{node} joined the network: it is connected to {self._name()} now.")
        before, conn.platform = self._at.get(conn.node), hello["platform"]
        self._at[conn.node] = conn
        self._why.pop(conn.node, None)
        if before:
            self._hang_up(sdk, before, "it connected again")
        conn.timer = sdk.timers.every(PING, "_ping", {"id": conn.id})
        sdk.log.info(f"{conn.node} is connected")
        self._stir()
        self._begin(sdk, "_sync", node=conn.node)
        self._begin(sdk, "_catch_up", node=conn.node)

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
            sdk.log.info(f"{conn.node} is away: {why}")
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
        if not sdk.net.send(conn.id, messages.pack(message, conn.node)):
            raise sdk.Failed(f"{conn.node} is not connected", "unreachable", True)

    def _tell(self, sdk, conn, message):
        """Send a message that nobody needs any more once the connection is over."""
        try:
            self._send(sdk, conn, message)
        except sdk.Failed:
            pass

    def _heard(self, sdk, conn, text):
        """A message from another node, on the thread that reads its connection: whatever takes time goes elsewhere."""
        conn.heard = time.monotonic()
        m = messages.unpack(text, conn.node)
        kind, id = m["t"], m.get("id")
        if kind in ("result", "stream", "item", "ask"):
            with self._lock:
                if id in conn.calls:
                    return conn.calls[id].put(m)
            if kind == "ask":                                 # the call is over, and the work it began there goes on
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
            if any(self.settings["uses"].get(name) == conn.node for name in m["names"]):
                self._begin(sdk, "_sync", node=conn.node)
        elif kind == "view":
            conn.view = m
            self._stir()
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
                raise sdk.Failed(f"the connection to {conn.node} was lost during the call, which may have run", "connection_lost")
            elif "error" in m:
                e = m["error"]
                text = f"On {conn.node}: {e['message']}"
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
            with sdk.scope(**{**job.call["tags"], "from_node": conn.node, "remote_call": id}):
                value = self._run(sdk, job.call["method"], job.call["args"], job.call["kwargs"])
                if self._streams(value):
                    job.stream = value
                    self._send(sdk, conn, {"t": "stream", "id": id})
                    for item in value:
                        job.room.acquire()
                        if job.over:
                            break
                        self._send(sdk, conn, {"t": "item", "id": id, "item": item})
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
        return sdk.plugins.call(method, args, kwargs)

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
        """A question of the kernel's here. When work from another node raised it, it goes to that node too, and
        whoever answers first, here or there, ends it."""
        id = dialog["id"]
        if dialog["kind"] == "cancel":
            for conn in list(self._conns.values()):
                if waiting := conn.asked.pop(id, None):
                    waiting.put({"passed": True})
                    self._tell(sdk, conn, {"t": "drop", "question": id})
            return None
        tags = dialog["detail"].get("context") or {}
        conn = self._at.get(tags.get("from_node"))
        if conn is None:
            raise sdk.Failed("no other computer's work asks this", "unavailable")
        waiting = conn.asked[id] = Queue()
        try:
            self._send(sdk, conn, {"t": "ask", "id": tags.get("remote_call"), "question": id, "dialog": dialog})
            answer = waiting.get()                            # an answer, or _left, on_unload or a cancel lets go of it
        finally:
            conn.asked.pop(id, None)
        if "passed" in answer:
            raise sdk.Failed(f"nobody could be asked on {conn.node}", "unavailable")
        return answer["answer"]

    def _show(self, sdk, conn, m):
        """Put a question from another node here, on a thread of its own, so that it can be taken down again."""
        question = m["question"]
        if conn.shown.pop(question, None) is not None:        # it was answered there already
            return
        if conn.asked and conn.stream is not None:            # each has a question open that waits for the other's screen,
            return self._tell(sdk, conn, {"t": "answer", "question": question, "passed": True})     # so one lets go
        conn.shown[question] = ""
        try:
            thread = sdk.threading.start("_put", {"conn": conn.id, "question": question, "dialog": m["dialog"]})
        except sdk.Failed:
            conn.shown.pop(question, None)
            return self._tell(sdk, conn, {"t": "answer", "question": question, "passed": True})
        if question in conn.shown:                            # (or it is answered already)
            conn.shown[question] = thread

    def _put(self, sdk, conn, question, dialog):
        """Ask the person here a question of another node's, on the chain of the work that led to it, and send the
        answer back. An approval is their approval mode's to give first, as for work here: lockdown refuses it, and
        yolo or auto (which can read the chat the work came from, as the other node can't) may allow it."""
        conn = self._conns.get(conn)
        if conn is None:
            return
        reply = {"t": "answer", "question": question, "answer": None}
        try:
            detail, body, mode = dialog["detail"], dialog["body"], "ask"
            if dialog["kind"] == "approval":                  # in the words of the work here, not "started by you, through network"
                body = detail["text"].replace(f"'{self.name}'", f"'{sdk.caller}'", 1)
                mode = "ask" if detail["person"] else sdk.approvals.mode()
            if mode == "lockdown":
                reply["answer"] = "no"
            elif mode != "ask" and self._allowed(sdk, conn.node, body):
                reply["answer"] = "once"
            else:
                reply["answer"] = sdk.dialog.ask(f"On {conn.node}: {dialog['title']}"[:200], body, dialog["schema"])
                if reply["answer"] is None and dialog["kind"] == "approval":     # closed, or nobody is at a screen here: a no
                    reply = {"t": "answer", "question": question, "passed": True}       # is an answer, and this is none
        except sdk.Failed:
            reply = {"t": "answer", "question": question, "passed": True}
        finally:
            conn.shown.pop(question, None)
        self._tell(sdk, conn, reply)

    @staticmethod
    def _allowed(sdk, node, what):
        """Whether the approval mode here allows it without the person."""
        with sdk.scope(unattended=True):                      # so a mode that would ask them refuses, and _put asks
            try:
                return sdk.network.approve(node, what)
            except sdk.Denied:
                return False

    # --- plugins used from another node -----------------------------------------------------------------

    @observe("plugins")
    def _changed(self, sdk, event):
        """Plugins here started, stopped or were edited: the connected nodes hear which, as they may use them."""
        names = [c["name"] for c in event["changes"]]
        for conn in list(self._at.values()):
            self._tell(sdk, conn, {"t": "plugins", "names": names})
        self._tell_view(sdk)

    def _describe(self, sdk, node, plugin):
        """A plugin on another node, as describe tells it there."""
        return self.call(sdk, node, "plugins.describe", [plugin])

    def _sync(self, sdk, node, wait=0):
        """Make the stand-ins for a node's plugins fit what runs there now. After a lost connection it waits a
        little first: most come back at once, and what requires them need not stop."""
        if wait and (self._gone.wait(wait) or node in self._at):
            return
        self._tell_view(sdk)
        with self._fitting:
            conn = self._at.get(node)
            closed = set()
            if conn:
                conn.running = {p["name"] for p in self.call(sdk, node, "plugins.list") if p["running"]}
                closed = {k["name"] for k in self.call(sdk, node, "kinds.defined") if k.get("closed") or k["definer"] == "kernel"}
            here = {p["name"]: p for p in sdk.plugins.list()}
            for plugin, at in self.settings["uses"].items():
                if at != node:
                    continue
                runs = plugin in here and here[plugin]["running"] and here[plugin]["tree"] == "workspace"
                try:
                    if conn is None or plugin not in conn.running:
                        if runs:
                            sdk.plugins.reload(plugin)        # it can't load, and its entry then says why
                        continue
                    path = f"{sdk.paths.get('plugins')}/{plugin}.py"
                    text = standin.source(node, self._describe(sdk, node, plugin), closed)
                    if not sdk.fs.exists(path) or sdk.fs.read(path) != text:
                        sdk.fs.write(path, text)              # the kernel sees the new file and loads it
                    elif not runs:
                        sdk.plugins.load(plugin)
                except sdk.Failed as e:
                    sdk.log.warning(f"{plugin}, used from {node}: {e}")
