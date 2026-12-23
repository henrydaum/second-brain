"""The HTTP front end: Second Brain's web shell, its event stream and the kernel's own calls, over a port on this computer.

It requires nothing and knows no other plugin by name (only /chat, as the favorite a new setup starts with): it is
the root of the web front end. docs/HTTP.md is the map of it as built, with the page author's reference.
The kernel listens on 127.0.0.1 (sdk.net.listen) and calls _request for each request; everything here is routing.

The shell, which holds no secrets and needs no token:

    GET  /                          the shell (web/index.html); so is any other path outside /api, /shell and /kit,
                                    so a deep link or a reload lands in the shell, which routes it
    GET  /shell/<file>              the shell's own scripts and styles (web/shell/), checked with an ETag
    GET  /kit/v1/<file>             the kit pages use (web/kit/v1/): dom.js (h, which puts text in as text), form.js
                                    (fields drawn from a schema, as the dialogs and the settings page draw them),
                                    base.css. Versioned; checked with an ETag
    GET  /sw.js, /manifest.webmanifest, /favicon.ico, /icon.png     the service worker, and what makes the site
                                    installable: the logo is one icon for every page
    GET  /shell/frame.html          the document every page runs in: sandboxed (an opaque origin), with no network;
                                    at ?w=<the shell's stamp> it is cached as never changing
The shell's HTML carries the stamp of the shell's files (<meta name="sb-web">), which the shell compares with the
one in every "hello" to know its copy on the device is old.

Pages. A plugin's page is a folder of plain files in its own folder, pages/<page>/ with an index.html, and the person
opens it at /<plugin>/<page>. The shell runs it in a frame and hands it sb.js (web/shell/sb.js), the page's only way
out: sb.call reaches the plugin's methods marked kind="page" and nothing else. A frame holds no token; the shell asks
for a key instead (POST /api/frames), good for that one page's files only:

    GET  /pages/<key>/<plugin>/<page>/<file>    a file of the page's folder (index.html, its scripts, styles, images)
    GET  /pages/<key>/<plugin>/<page>/~url/<id>   the bytes a page member gives, at an address sb.url made (below);
                                                a Range header asks for part of them (video, a big file)

The API, JSON in and JSON out:

    GET  /api/health                            {ok, name}; HEAD too
    GET  /api/events                            the one event stream: see below
    GET  /api/snapshot                          the stream's snapshot event, with its "id": a browser tab that joins
                                                the stream another tab holds starts from it
    GET  /api/dialogs                           the questions waiting for an answer
    POST /api/dialogs/<id>        {answer}      answer one: for a choice, one of its options' "const"
    POST /api/dialogs/<id>    {dismiss: true}   the person closed it (the X): no answer, closed everywhere
    POST /api/ask   {title, body?, schema?, approve?}   202: put a question to the person (sdk.dialog.ask, or
                                                dialog.approve), to try the dialogs; the answer goes to the log
    GET  /api/pages                             every page of every plugin on disk, running or not:
                                                [{plugin, page, path, title, hidden, favorite, running, state, error}];
                                                favorite: its place among the person's favorites (1 to 4), else 0
                                                hidden: its index.html says <meta name="robots" content="noindex">,
                                                so Home and the palette leave it out (it still opens at its address)
    GET  /api/pages/<plugin>/<page>             {stamp}: changes whenever one of the page's files does, however it
                                                changed (the shell asks when it comes back into view)
    POST /api/frames  {plugin, page}            a page, ready to open in one request: {key (to its files), base,
                                                stamp, title, html (its index.html), modules (its own module scripts,
                                                found by their imports)}; 409 if its plugin is not running
    POST /api/urls    {plugin, page, method, args}   an address for the bytes a method of the plugin's marked
                                                kind="page" returns (sb.url): {url}. The member returns bytes, or
                                                {data: bytes, type, size, save_as (a download of that name)}; one that also takes offset and length is
                                                asked for a window at a time. One that yields is a reply left open:
                                                its first item {type} says what it is, and each later one (bytes)
                                                is written as it comes, until it ends or the reader goes (a live
                                                picture: multipart/x-mixed-replace). The same member and arguments
                                                get the same address, which lasts an hour since it was last read
    POST /api/call    {plugin, method, args}    call a plugin's method marked kind="page": {"value": ...}. The shell
                                                names the plugin of the page that asked, so a page reaches its own only
    POST /api/pages/<plugin>/<page>/error  {message}   an error in the page's script, to the log
    POST /api/streams {plugin, method, args, connection, member}    open a page's stream (sb.stream): a method of
                                                the plugin's marked kind="page" that yields. {id, n}: its items come on
                                                the event stream named 'connection' (its "hello"), from item n on. A
                                                member marked shared=True (a "follow": news from now on, the same for
                                                every reader) is read once however many open it: a second open joins
                                                the first and gets its items from then on
    POST /api/streams/<id>/leave {member}       stop reading; a stream nobody reads is closed (the generator's finally
                                                runs)
    POST /api/streams/claim {connection, members: {member: {id, next}}}    after a reconnect: the streams' items come
                                                on this connection now, starting with what was sent from item 'next'
                                                on while the device was away (the last 1,000 of each stream are kept),
                                                and its end if it ended meanwhile. {streams: {member: true, or false if
                                                it is gone or went past what is kept}}
    POST /api/sockets {plugin, method, args, receiver}    a page's socket (sb.socket), first step: the members are
                                                checked, and a ticket comes back, {ticket}, good for 30 s
    GET  /api/sockets/<ticket>   (a WebSocket)  the socket itself, which the shell opens on its own origin (a frame has
                                                no network) and passes on both ways. Once it is open, the method
                                                starts, and yields what goes to the page (bytes
                                                as binary, anything else as JSON) and is given socket=<its id>; each
                                                message from the page (JSON, or binary as bytes) is one call of the
                                                receiver, a method of the same plugin marked kind="page" that does not
                                                yield, with the args, socket and message. Its end goes last, as the
                                                text {"sb/end": {error, code}} ({} when it just ended)

The bridge is one SDK call per request, for the kernel's own calls a client needs. Always a POST, even for a call
that takes nothing: a GET never acts (an <img> or a link could send one):

    POST /api/<capability>/<method>      {arguments by name}   {"value": ...}

It offers exactly these (the code names each, so the kernel grants them; anything else is 404 "not offered"):
    config      read {key?}, write {key, value}
    approvals   mode, modes, set_mode {name}
    plugins     list, describe {name}, enable {name}, disable {name}
    kinds       defined, list {kind}
    commands    run {name, args}   (a member of the kind "command", by its full name, given the text after
                its name: what the command bar runs, as the terminal runs "/name args"; the text it answers)
    info        list, describe {name}
    fs          list {path, ...} (the path picker)
    paths       get {name}
    app         restart, shutdown
A POST may carry an "Idempotency-Key" header (the shell sends one with each call, the same when it tries again): a
repeat of a key it saw in the last 10 minutes is not done again, and gets the first one's answer; the same key with
another body is refused.
A call that fails answers {"error": message, "code": code} with a fitting status: 400 for bad arguments, 403 when
the kernel refused it, 404 for what is not there, 409 busy, 503 unavailable. Every request counts as the person's own
work (the kernel roots it at "user"): what needs approval asks through the stream.

The event stream. Every event is one "id:" line and one "data:" line of JSON with a "type":
    snapshot      {"type": "snapshot", "dialogs": [...]}: what is open now; forget what you held
    dialog        {"type": "dialog", "dialog": {id, kind, title, body, schema, detail}}: draw it from its schema
                  (kernel/values.py), with an X
    dialog_closed {"type": "dialog_closed", "id"}: answered or closed, on this device or another
    notice        {"type": "notice", ...}: something for the person's attention, kept in Notifications (a new page:
                  "New page: [its title](/plugin/page)"); the count says it came, with no toast. One about a plugin or
                  a page also has "plugin", "change" ("new", "edited" or "removed"), and "page" (its address) and
                  "title" for a page: the shell shows those in a card, or on Home's map
    pages         {"type": "pages"}: a plugin or a page came, went or changed state: read GET /api/pages again
    page_changed  {"type": "page_changed", "plugin", "page"}: a file of that page changed (page "": any of the
                  plugin's pages); heard from fs.write, write_bytes, delete, move and proc.run's 'changed'
    used          {"type": "used", "plugin"}: the plugin was used in a way that may change what its pages show (it
                  wrote a file or a setting, or one of its kind members was called): its open pages read again
    web_changed   {"type": "web_changed", "web"}: the shell's own files changed; "web" is what they are now (a stamp,
                  also in every "hello"): a device fetches them and offers a reload
    mode          {"type": "mode", "mode"}: the approval mode was changed, here or elsewhere (the terminal's /mode)
Live events have no id and "live": true; they are not kept, so a reconnect never replays them:
    hello        {"type": "hello", "connection", "web"}: the first on every connection; streams are opened and claimed for it
    stream        {"type": "stream", "id", "n", "items"}: a stream's next items, n being the first one's number; only
                  to the connections reading it
    work          {"type": "work", "plugins": {name: busy}}: the plugins at work in the last half second, told while there
                  are any (Home's map shows them); busy: another plugin was working for it, so it is in the middle of
                  something
    stopping      {"type": "stopping", "restart": bool}: Second Brain is about to stop, or to start again
    stream_end    {"type": "stream_end", "id", "error"?, "code"?}: it ended (with an error, if it failed). A device
                  that lost its connection for over 30 seconds stops reading its streams, and they are closed
A line starting with ":" is a keep-alive. Ids are "<series>.<n>": a client that reconnects with the last one it saw
(the Last-Event-ID header, or ?after=) is sent what it missed, if the last 2,000 events still hold it, and a snapshot
otherwise. The series changes when the plugin loads, so a device always takes a snapshot then.

Who may call: any program on this computer, and pages served from localhost or 127.0.0.1 on a port http listens on (or an
origin in the setting allowed_origins); a page from anywhere else is refused, so a site you visit cannot drive Second Brain. /api answers
scripts only: a request a browser says an image, a script, a style or a frame made (Sec-Fetch-Dest) is refused, unless
the person typed it. Nobody else may put the shell in a frame (frame-ancestors). A request must name this computer as
its Host (127.0.0.1 or localhost). A page's frame has no origin of its own ("null"): it may fetch its own files under
/pages, and nothing under /api. An agent's browser (the browser plugin marks it with the cookie second_brain_agent) is
not the person: it may look at every page and use it, but not answer a question nor use the person's controls
(PERSON_ONLY). Everything such a request calls carries the tag agent_browser=True, so a plugin's own control of the
person's (a @policy reading request["context"]) can refuse it too.

Kind defined here (open):
  page      a method a plugin's own pages may call through sb.call(name, args); any parameters, JSON in and out.
            One that yields is read with sb.stream(name, args) instead, item by item; shared=True on it lets every
            page that opens it with the same arguments share one reading. Without the http plugin it is an ordinary
            method.

Its own page: /http/settings (also /settings), every plugin's settings drawn from their schemas, through the methods
all_settings and change_setting below. And /http/permissions: the person's standing answers (each "Always allow" and
"Always deny" they gave), each one taken back with a button, through permissions and take_back below.

Through a proxy (tailscale serve, Caddy): set http.public_url to the address the proxy answers at, such as
https://mini.tailnet.ts.net. Its host then passes the Host check and its origin the Origin check. Every /api request
whose Host is not this computer's came through the proxy and must carry the token, http.secret_token, as
"Authorization: Bearer <token>" or "?token=<token>" (a browser's EventSource cannot send headers); with no token set,
proxied /api requests are refused, since the plugin cannot tell a device on the tailnet from the person. A local
request needs the token only if one is set. Never publish the port to the open internet (tailscale funnel).

It listens on http://localhost:8765 from the start (the setting http.port; 0 turns it off). The first time it listens
on a port the kernel asks the person ("listen for connections on this computer"), and "always" settles it; at
startup nobody is there yet, so it waits, pending, and the console asks as soon as it runs. A new port is listened
on as soon as the setting names it (no reload needed). A port it no longer uses (the setting moved, or went to 0)
refuses every request until a reload or restart frees it.
"""

import hashlib
import hmac
import html
import json
import mimetypes
import posixpath
import re
import secrets
import time
from collections import deque
from contextlib import nullcontext
from threading import Event, Lock
from urllib.parse import parse_qs, quote, unquote, urlsplit

from kernel import Plugin, capability, observe, policy

LOCAL = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
STATUS = {"not_found": 404, "invalid_argument": 400, "illegal": 409, "busy": 409, "unavailable": 503, "too_many": 503}
HERE = ("127.0.0.1", "localhost", "[::1]")       # the Host names that mean this computer
AGENT = re.compile(r"(?:^|;)\s*second_brain_agent=")   # the cookie an agent's browser carries (the browser plugin)
PERSON_ONLY = {"config.write", "approvals.set_mode", "plugins.enable", "plugins.disable", "commands.run", "app.restart",
               "app.shutdown", "http.change_setting", "http.take_back"}   # the person's controls, besides answering
BEAT = 15                        # seconds between keep-alives, which is also how soon a closed tab is noticed
WEB_CHECK = 2                    # seconds between looks at the shell's own files (an editor's edit is not heard)
STAND_CHECK = 60                 # seconds between tries to have listening allowed for good, while nobody is there
RING = 2000                      # events kept for a device that reconnects
MAX_FILE = 2 * 1024 * 1024       # bytes of one served file
SEGMENT = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")      # one part of a file's path: no "..", nothing hidden
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".json": "application/json",
         ".webmanifest": "application/manifest+json", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
AT_ROOT = ("sw.js", "manifest.webmanifest", "favicon.ico", "icon.png")     # files served at / itself (a service worker's scope is its folder)
SHELL_CSP = ("default-src 'self'; img-src 'self' data: blob:; frame-src 'self'; object-src 'none'; base-uri 'none'; "
             "form-action 'none'; frame-ancestors 'self'")
# A page's frame (and a page file opened on its own): an opaque origin, its own folder and the shell's sb.js to load
# from, and no network at all: everything goes through sb.js, to the shell, to the kernel.
FRAME_CSP = ("sandbox allow-scripts allow-forms allow-downloads; default-src 'none'; script-src 'self' 'unsafe-inline'; "
             "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; "
             "font-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'self'; form-action 'none'; "
             "frame-ancestors 'self'")
KEY_LIFE = 3600                  # seconds a frame key lasts since it was last used
USED_GAP = 0.2                   # seconds "used" events are collected for, so a burst of writes is one per plugin
WORK_GAP = 0.5                   # seconds between two "work" events
QUIET = 120                      # seconds a turn may wait on a silent stream (a model thinking) and still count as at work
ONCE = 1000                      # Idempotency-Keys remembered (a device's call ids), the oldest forgotten first
ONCE_LIFE = 600                  # seconds one is remembered
ONCE_WAIT = 330                  # seconds a repeat waits for the first, still running (a call may run 300), before
                                 # it answers "busy"
MAX_FLOWS = 16                   # pages' streams open at once: each is read on a thread of this plugin's (32 at most)
MAX_SOCKETS = 10                 # pages' sockets open at once: each is written from a thread of this plugin's too
TICKET_LIFE = 30                 # seconds a socket's ticket waits for its WebSocket (sb.socket)
LOST_GRACE = 30                  # seconds a stream waits for a device that lost its connection to claim it again
FLOW_RING = 1000                 # a stream's last items kept, for a device whose connection changed to be sent again
MAX_KEYS = 64                    # frame keys kept at once; the oldest goes first
MAX_URLS = 256                   # sb.url addresses kept at once; the one read longest ago goes first
WINDOW = 4 * 1024 * 1024         # bytes asked of a member that reads in windows, for one range of a request
MAX_WHOLE = 64 * 1024 * 1024     # bytes sent for a request with no range (a player always asks for ranges)
RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
SCRIPTED = ("text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml")   # sandboxed when served
TITLE = re.compile(r"<title[^>]*>([^<]*)</title>", re.IGNORECASE)
DESCRIPTION = re.compile(r"<meta(?=[^>]*\bname\s*=\s*[\"']?description\b)[^>]*\bcontent\s*=\s*(?:\"([^\"]*)\"|'([^']*)')",
                         re.IGNORECASE)    # what a page is for, in a line: the info tool shows it, and its search finds it
MODULE_TAG = re.compile(r"<script\b(?=[^>]*\btype\s*=\s*[\"']?module\b)[^>]*\bsrc\s*=\s*[\"']?([^\"'\s>]+)", re.IGNORECASE)
IMPORT = re.compile(r"""\b(?:import|export)\s*(?:[\w*{}\s,$]*?\bfrom\s*)?["'](\.{1,2}/[^"']+)["']""")
MAX_MODULES = 32                 # a page's own modules found and named for the shell to fetch at once (POST /api/frames)
FAVORITES = 4                    # pages the person may star on Home: kept loaded on every device
NOINDEX = re.compile(r"<meta(?=[^>]*\bname\s*=\s*[\"']?robots\b)(?=[^>]*\bnoindex\b)[^>]*>", re.IGNORECASE)   # a page kept off Home


class Refused(Exception):
    def __init__(self, status, text, code="refused"):
        self.status, self.text, self.code = status, text, code


class Http(Plugin):
    name = "http"
    description = "The web front end: the shell, the kernel's dialogs on every device, and the kernel's own calls, on 127.0.0.1."
    requires = []
    kinds = {
        "page": {
            "description": "A method a plugin's own web pages may call: sb.call(\"name\", {args}) in the page runs "
                           "def name(self, sdk, ...) with the args by name; JSON in, JSON out. One that yields is read "
                           "with sb.stream(\"name\", {args}), item by item; shared=True makes it one reading for every "
                           "page that opens it with the same arguments (for news from now on, a follow). Nothing else "
                           "on the plugin is reachable from its pages. The pages are folders: pages/<page>/index.html.",
            "meta": {"shared": False},
        },
    }
    settings = {
        "port": {"type": "integer", "minimum": 0, "maximum": 65535, "default": 8765, "description": "The port on 127.0.0.1 to listen on; 0 is off. A new port is listened on at once (asking you first); the old one answers until then, and is freed at the next reload or restart."},
        "allowed_origins": {"type": "string", "default": "", "description": "Web origins besides localhost whose pages may call it, comma-separated (https://app.example.com)."},
        "public_url": {"type": "string", "default": "", "description": "The address a proxy in front answers at (https://mini.tailnet.ts.net): its host and origin are let in, with the token."},
        "favorites": {"type": "array", "items": {"type": "string"}, "default": ["/chat"], "description": "The pages starred on Home (their addresses, such as /chat), first on Home and kept loaded on every device; the first 4 count."},
        "secret_token": {"type": "string", "writeOnly": True, "default": "", "description": "Required on every /api request that came through a proxy; if set, on local ones too: 'Authorization: Bearer <token>' or ?token=<token>."},
    }

    def on_load(self, sdk):
        self._lock = Lock()                  # guards _dialogs and _keys
        self._keys = {}                      # frame key -> {"plugin", "page", "folder", "until"}: one page's files
        self._urls = {}                      # sb.url id -> {"same", "plugin", "page", "name", "args", "windowed", "stream", "until"}
        self._writing = {}                   # request id -> the stream an open sb.url reply is written from (_url_pump)
        self._streams = Lock()               # guards _subs, _seq and _ring, and keeps the events in order on every stream
        self._dialogs = {}                   # dialog id -> {"dialog", "done", "answer"}: asked here, not yet answered
        self._subs = {}                      # the replies left open as event streams: id -> {"q": frames waiting
                                             # to be sent, "busy": a thread is sending to it, "since", "agent",
                                             # "host": when, by which browser and at which address (for /web)}
        self._series = secrets.token_hex(4)  # a new series each load: a device holding an id from another takes a snapshot
        self._seq = 0
        self._ring = deque(maxlen=RING)      # (n, frame) of the last events
        self._ports = set()                  # the ports listened on since loading (a listener stays until the plugin unloads)
        self._standing = {}                  # port -> the timer asking for listening there to be allowed for good
        self._asking = set()                 # the ports whose question is open now: a tick meanwhile asks nothing
        self._folders = {}                   # plugin name -> its folder, lower case with "/": whose pages a path is in
        self._owners = {}                    # capability -> the plugin that provides it
        self._paged = set()                  # the plugins with a pages/ folder: the only ones whose use is told
        self._found = None                   # the pages on disk as last read (_pages), None: read them again
        self._due, self._flushing = set(), False     # plugins used and not yet told; whether _flush is on its way
        self._work, self._telling = {}, False        # plugins at work and not yet told -> whether another worked for it
        self._waits = {}                     # (turn, chain) -> (its plugins, until): work in a turn that waits on a stream it opened
        self._done = {}                      # "path key" -> {"at", "done", "reply"}: POSTs with an Idempotency-Key
        self._flows = {}                     # stream id -> {"key", "name", "shared", "stream", "n", "members", "ring",
                                             # "state", "end"}: pages' streams being read; members: {member: {"conn",
                                             # "lost"}}; state: starting, open, closing (nobody reads it), ended (kept
                                             # LOST_GRACE, with its "end", for a reader whose connection died)
        self._tickets = {}                   # sb.socket ticket -> {"plugin", "name", "receiver", "args", "until"}
        self._live = {}                      # a page's socket open now, by its id -> its ticket's entry, with "agent",
                                             # and "stream" (its member, once the socket opened)
        self._web = self._web_stamp(sdk)     # what the shell's files are now: devices are told when they change
        self._know_plugins(sdk)
        self._files = {p["name"]: self._plugin_stamp(sdk, p.get("path")) for p in sdk.plugins.list()}   # see _plugin_news
        self._known = {(p["plugin"], p["page"]) for p in self._pages(sdk)}    # the pages there: a new one is a notice
        if self.settings.get("port"):        # 0: off
            self._listen(sdk, self.settings["port"])

    @observe("settings")
    def heard(self, sdk, event):
        """Another plugin changed one of http's settings (the terminal's /config). Its own writes (Settings, the
        bridge) are not told here: _heard hears those."""
        if event["setting"] == "port":
            self._port_moved(sdk)
        elif event["setting"] == "favorites":
            self._emit(sdk, {"type": "pages"})

    def _port_moved(self, sdk):
        """http.port changed: listen on the new port, on a thread of ours, since the kernel may ask the person first.
        The old port answers until the new one is listened on (_check), so a browser on it can give that answer."""
        port = self.settings.get("port")
        if port and port not in self._ports:
            sdk.threading.start("_move_to", {"port": port})
        else:
            sdk.log.info(f"http: port {'off' if not port else port}; a port no longer used is freed at the next reload or restart")

    def _move_to(self, sdk, port):
        try:
            self._listen(sdk, port)
        except (sdk.Failed, sdk.Denied) as exc:
            sdk.log.warning(f"http: could not listen on port {port}: {exc}")

    def _listen(self, sdk, port):
        sdk.net.listen(port, "_request")
        if not self._ports:
            sdk.timers.every(BEAT, "_beat")
            sdk.timers.every(WEB_CHECK, "_check_web")
        self._ports.add(port)
        with self._lock:
            if port not in self._standing:
                self._standing[port] = sdk.timers.every(STAND_CHECK, "_stand", {"port": port})
        sdk.threading.start("_stand", {"port": port})          # off the loading thread: a question may wait

    def _stand(self, sdk, port):
        """Have listening on this port allowed for good, by the person, once. An approval mode (auto, yolo) may let
        it through today, but a stricter one chosen later (one click on the mode picker) would leave the web page
        shut at the next start nobody watches, with no page left to choose the mode again: it happened. So ask the
        person, as for any standing answer. Once it stands this is free. Nobody there (the timer's first ticks at startup):
        the next tick tries again. Any other answer, the person's no among them, ends the asking."""
        with self._lock:
            if port in self._asking or port not in self._standing:
                return
            self._asking.add(port)
        try:
            sdk.approvals.pre_approve({"net.listen": [f"http:{port}"]},
                                      asked_for="the web page, so it opens after a restart whatever the approval mode")
        except sdk.Denied as exc:
            if exc.code == "unattended":
                with self._lock:
                    self._asking.discard(port)
                return
            sdk.log.info(f"http: listening on port {port} is not allowed for good ({exc}); a stricter approval mode "
                         f"would keep the web page shut at the next unattended start")
        except sdk.Failed as exc:
            sdk.log.warning(f"http: could not ask to allow listening on port {port} for good: {exc}")
        with self._lock:
            self._asking.discard(port)
            timer = self._standing.pop(port, None)
        if timer:
            sdk.timers.cancel(timer)
        sdk.log.info(f"the HTTP front end listens on http://127.0.0.1:{port}")

    def on_unload(self, sdk):
        with self._lock:
            waiting, self._dialogs = list(self._dialogs.values()), {}
        for entry in waiting:
            entry["gone"] = True             # not answered here, and nobody can now: the kernel passes us over
            entry["done"].set()
        with self._lock:
            live, self._live = list(self._live.values()), {}
        for entry in live:                   # the kernel ends the sockets themselves
            if entry["stream"] is not None:
                entry["stream"].close()

    # --- one request ------------------------------------------------------------------------------

    def _request(self, sdk, request):
        if "message" in request or request.get("opened") or request.get("closed"):   # a page's socket: opened, what
                                                                                       # it sent, or its end
            return self._socket_heard(sdk, request)
        if AGENT.search(request["headers"].get("cookie", "")):     # an agent's browser: what it calls is tagged so
            with sdk.scope(agent_browser=True):
                return self._serve(sdk, request)
        return self._serve(sdk, request)

    def _serve(self, sdk, request):
        origin, public = request["headers"].get("origin", ""), urlsplit(str(self.settings.get("public_url") or "").strip())
        allowed = [o.strip().rstrip("/") for o in str(self.settings.get("allowed_origins") or "").split(",") if o.strip()]
        if public.scheme and public.netloc:
            allowed.append(f"{public.scheme}://{public.netloc}")
        welcome = self._ours(origin) or origin.lower() in [a.lower() for a in allowed]
        cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                "Access-Control-Allow-Headers": "Content-Type, Authorization, Last-Event-ID, Idempotency-Key",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Max-Age": "600"} if welcome else {}
        api = request["path"] == "/api" or request["path"].startswith("/api/")
        # A frame's module scripts send it, and some browsers (Chrome in Incognito) its plain sb.js too.
        framed = origin == "null" and (request["path"].startswith(("/pages/", "/kit/")) or request["path"] == "/shell/sb.js")
        try:
            if origin and not welcome and not framed:
                raise Refused(403, f"pages from {origin} may not call Second Brain; the setting http.allowed_origins names who may")
            dest = request["headers"].get("sec-fetch-dest", "")
            socket = api and bool(request.get("websocket"))
            if api and dest not in ("", "empty", "websocket" if socket else "") and request["headers"].get("sec-fetch-site") != "none":
                raise Refused(403, f"the API answers scripts (fetch, EventSource, WebSocket), not a {dest} that names it")
            self._check(request, public.hostname or "", api)
            if request["method"] == "OPTIONS":
                return {"status": 204, "headers": cors}
            if socket:
                return self._socket_open(request)
            if not api:
                return self._file(sdk, request)
        except (Refused, sdk.Denied, sdk.Failed) as exc:
            status, answer = self._failed(sdk, exc)
        else:
            status, answer = self._once(sdk, request)
        if isinstance(answer, bytes):        # a stream's first frames: the reply stays open
            return {"status": 200, "stream": True, "body": answer,
                    "headers": {**cors, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"}}
        return {"status": status, "headers": {**cors, "Content-Type": "application/json"}, "body": json.dumps(answer)}

    def _ours(self, origin):
        """Whether a page's origin is this computer on a port http listens on. Another local port is another program
        (a dev server the agent runs, say), and its fetch carries no cookie, so the agent's-browser mark would miss it:
        it needs allowed_origins like any other site."""
        local = LOCAL.match(origin)
        if not local:
            return False
        port = int(local.group(2)[1:]) if local.group(2) else (443 if origin.lower().startswith("https") else 80)
        return port in self._ports

    @staticmethod
    def _failed(sdk, exc):
        """(status, answer) for a call that failed."""
        if isinstance(exc, Refused):
            return exc.status, {"error": exc.text, "code": exc.code}
        if isinstance(exc, sdk.Denied):
            return 403, {"error": str(exc), "code": exc.code}
        return STATUS.get(exc.code, 500), {"error": str(exc), "code": exc.code}

    def _answered(self, sdk, request):
        try:
            return self._route(sdk, request)
        except (Refused, sdk.Denied, sdk.Failed) as exc:
            return self._failed(sdk, exc)

    def _once(self, sdk, request):
        """A POST carrying an Idempotency-Key (the shell makes one per call) is done once: a repeat, which is a device
        trying again after an answer it never got, is given the first one's answer, after it if it is still running."""
        key = request["headers"].get("idempotency-key", "")
        if request["method"] != "POST" or not key:
            return self._answered(sdk, request)
        key, now = f"{request['path']} {key[:100]}", time.monotonic()
        body = hashlib.sha1(request["body"] or b"").hexdigest()
        with self._lock:
            finished = [k for k, e in self._done.items() if e["done"].is_set()]    # one still running is kept
            for old in [k for k in finished if self._done[k]["at"] < now - ONCE_LIFE] + finished[:max(0, len(self._done) - ONCE + 1)]:
                self._done.pop(old, None)                                  # the stale, then the oldest past ONCE
            entry = self._done.get(key)
            first = entry is None
            if first:
                entry = self._done[key] = {"at": now, "done": Event(), "reply": None, "body": body}
        if not first:
            if entry["body"] != body:
                return 400, {"error": "this Idempotency-Key was sent with another call; make one per call", "code": "invalid_argument"}
            entry["done"].wait(ONCE_WAIT)
            return entry["reply"] or (409, {"error": "the same call is still running; ask again later", "code": "busy"})
        try:
            entry["reply"] = self._answered(sdk, request)
        finally:
            if entry["reply"] is None:                # it broke in a way nobody foresaw: a repeat may run it again
                with self._lock:
                    self._done.pop(key, None)
            entry["done"].set()
        return entry["reply"]

    def _check(self, request, public, api):
        """Refuse a Host that is neither this computer's nor the proxy's (a site that points its own name here); an /api
        request through the proxy must carry the token, a local one only if there is one. The shell's files are public."""
        host, _, port = request["headers"].get("host", "").rpartition(":")
        if not host or "]" in port:                       # no port in it ([::1] alone)
            host, port = request["headers"].get("host", ""), ""
        local = host.lower() in HERE
        if not local and host.lower() != public.lower():
            raise Refused(403, "call Second Brain as 127.0.0.1 or localhost, or as the address in the setting http.public_url")
        now = self.settings.get("port")
        # A port it used to listen on, kept until a reload frees it: refused once the new one is listened on.
        if local and port.isdigit() and int(port) != now and (not now or now in self._ports):
            raise Refused(503, f"Second Brain's HTTP front end is on port {now} now" if now else
                          "Second Brain's HTTP front end is turned off (the setting http.port is 0)", "unavailable")
        token = self.settings.get("secret_token") or ""
        forwarded = any(request["headers"].get(h) for h in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
        if request["method"] == "OPTIONS" or not api or (local and not forwarded and not token):   # a proxy that
            return                                                  # rewrote Host to 127.0.0.1 is still a proxy
        if not token:
            raise Refused(401, "requests through the proxy need a token, and none is set: set http.secret_token", "unauthorized")
        auth = request["headers"].get("authorization", "")
        given = [parse_qs(request["query"]).get("token", [""])[0], auth[7:] if auth[:7].lower() == "bearer " else ""]
        if not any(hmac.compare_digest(g.encode(), token.encode()) for g in given):
            raise Refused(401, "this needs the token: send 'Authorization: Bearer <token>'", "unauthorized")

    def _route(self, sdk, request):
        method, parts = request["method"], [unquote(p) for p in request["path"].strip("/").split("/")][1:]
        if method not in ("GET", "HEAD", "POST"):
            raise Refused(405, f"{method} is not used here; GET reads and POST acts", "invalid_argument")
        get = method != "POST"
        if not get and AGENT.search(request["headers"].get("cookie", "")) and self._persons(parts, request):
            raise Refused(403, "the agent's browser can look at Second Brain's pages, but not answer your questions or "
                               "change your settings")
        if not parts and get:
            return 200, {"name": "Second Brain", "see": ["/api/health", "/api/events", "/api/dialogs"]}
        if parts == ["health"] and get:
            return 200, {"ok": True, "name": "Second Brain"}
        if parts == ["events"] and get:
            return 200, self._open(sdk, request)
        if parts == ["snapshot"] and get:
            with self._streams:
                return 200, self._snapshot()
        if parts == ["dialogs"] and get:
            with self._lock:
                return 200, [entry["dialog"] for entry in self._dialogs.values()]
        if len(parts) == 2 and parts[0] == "dialogs" and not get:
            return 200, self._answer(sdk, parts[1], self._body(request))
        if parts == ["ask"] and not get:
            return 202, self._try(sdk, self._body(request))
        if parts == ["pages"] and get:
            return 200, self._pages(sdk)
        if len(parts) == 3 and parts[0] == "pages" and get:
            return 200, {"stamp": self._stamp(sdk, self._page_folder(sdk, parts[1], parts[2])[1], parts[2])}
        if len(parts) == 4 and parts[0] == "pages" and parts[3] == "error" and not get:
            return 200, self._page_error(sdk, parts[1], parts[2], self._body(request))
        if parts == ["frames"] and not get:
            return 200, self._frame_key(sdk, self._body(request))
        if parts == ["urls"] and not get:
            return 200, self._url_open(sdk, self._body(request))
        if parts == ["call"] and not get:
            return 200, {"value": self._call(sdk, self._body(request))}
        if parts == ["streams"] and not get:
            return 200, self._flow_open(sdk, self._body(request))
        if parts == ["streams", "claim"] and not get:
            return 200, self._flow_claim(sdk, self._body(request))
        if len(parts) == 3 and parts[0] == "streams" and parts[2] == "leave" and not get:
            return 200, self._flow_leave(parts[1], self._body(request).get("member"))
        if parts == ["sockets"] and not get:
            return 200, self._socket_ticket(sdk, self._body(request))
        if len(parts) == 2 and f"{parts[0]}.{parts[1]}" in self._offered(sdk):
            if get:
                raise Refused(405, f"{parts[0]}.{parts[1]} is a POST, with its arguments as JSON ({{}} for none): a GET "
                                   "never acts", "invalid_argument")
            return 200, {"value": self._bridge(sdk, f"{parts[0]}.{parts[1]}", self._body(request))}
        if len(parts) == 2:
            raise Refused(404, f"{parts[0]}.{parts[1]} is not offered over HTTP; the http plugin's description lists what is "
                               "(sdk.plugins.describe('http'))", "not_found")
        raise Refused(404, f"there is no {method} {request['path']} here; the routes are in the http plugin's description "
                           "(sdk.plugins.describe('http'))", "not_found")

    def _persons(self, parts, request):
        """Whether a POST is one of the person's own controls: answering a question, or a call in PERSON_ONLY."""
        if len(parts) == 2 and parts[0] == "dialogs":
            return True
        body = self._body(request) if parts == ["call"] else {}
        name = f"{body.get('plugin')}.{body.get('method')}" if parts == ["call"] else ".".join(parts)
        return name in PERSON_ONLY

    # --- the shell's files -------------------------------------------------------------------------

    def _file(self, sdk, request):
        """One of the shell's files; any path that names none is the shell itself, which routes it in the browser."""
        if request["method"] not in ("GET", "HEAD"):
            raise Refused(405, f"{request['method']} is not used here; the API is under /api", "invalid_argument")
        parts, forever, extra, stamp = [unquote(p) for p in request["path"].split("/")[1:]], False, {}, ""
        web = f"{sdk.paths.get('self')}/web"
        if parts[0] == "pages" and len(parts) > 4:            # a page's own file, by the key its frame was given
            folder, rest = self._keyed(parts[1], parts[2], parts[3]), parts[4:]
            if len(rest) == 2 and rest[0] == "~url":           # "~" is in no file's name (SEGMENT): no page file is hidden
                return self._url_bytes(sdk, request, parts[2], parts[3], rest[1])
            extra = {"Content-Security-Policy": FRAME_CSP, "Access-Control-Allow-Origin": "*"}
        elif parts[0] == "shell" and len(parts) > 1:
            folder, rest = f"{web}/shell", parts[1:]
            if rest == ["frame.html"]:                     # at the address with the shell's stamp, never changed:
                extra = {"Content-Security-Policy": FRAME_CSP}  # every page's frame is drawn from the browser's copy
                forever = parse_qs(request["query"]).get("w", [""])[0] == self._web
        elif parts[:2] == ["kit", "v1"] and len(parts) > 2:
            folder, rest, extra = f"{web}/kit/v1", parts[2:], {"Access-Control-Allow-Origin": "*"}
        elif parts[0] in ("shell", "kit", "pages"):
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        elif len(parts) == 1 and parts[0] in AT_ROOT:
            folder, rest = web, parts
        else:                                                 # the shell itself, which routes the path, stamped
            folder, rest, extra, stamp = web, ["index.html"], {"Content-Security-Policy": SHELL_CSP}, self._web
        kind = TYPES.get(posixpath.splitext(rest[-1])[1].lower())
        if not kind or not all(SEGMENT.match(p) for p in rest):
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        path = f"{folder}/{'/'.join(rest)}"
        try:
            info = sdk.fs.stat(path)
        except sdk.Failed as exc:
            if exc.code != "not_found":
                raise
            info = {"is_file": False}
        if not info["is_file"] or info["size"] > MAX_FILE:
            raise Refused(404, f"there is no {request['path']} here", "not_found")
        tag = f'"{info["mtime"]:x}-{info["size"]:x}{stamp and "-" + stamp}"'
        headers = {"ETag": tag, "X-Content-Type-Options": "nosniff",
                   "Cache-Control": "public, max-age=31536000, immutable" if forever else "no-cache", **extra}
        if request["headers"].get("if-none-match") == tag:
            return {"status": 304, "headers": headers}
        body = sdk.fs.read_bytes(path)
        if stamp:                            # what the shell's files are, as this copy of it was served (main.js compares)
            body = body.replace(b"<head>", f'<head>\n<meta name="sb-web" content="{stamp}">'.encode(), 1)
        return {"status": 200, "headers": {**headers, "Content-Type": kind}, "body": body}

    # --- plugins' pages ------------------------------------------------------------------------------

    def _pages(self, sdk):
        """Every page on disk: a folder pages/<page>/ holding index.html, in a plugin's folder, running or not. The
        folders are read again only when a plugin changes or a page is written (self._found is then None)."""
        starred = [str(f) for f in self.settings.get("favorites") or []][:FAVORITES]
        found = self._found if self._found is not None else self._read_pages(sdk)
        self._found = found
        return [{**p, "favorite": starred.index(p["path"]) + 1 if p["path"] in starred else 0} for p in found]

    def _read_pages(self, sdk):
        found = []
        for p in sdk.plugins.list():
            folder = p.get("path") or ""
            if not SEGMENT.match(p["name"]) or not sdk.fs.exists(f"{folder}/pages"):   # a one-file plugin has none
                continue
            for entry in sdk.fs.list(f"{folder}/pages")["entries"]:
                page = entry.replace("\\", "/").rsplit("/", 1)[-1]
                index = f"{folder}/pages/{page}/index.html"
                if not SEGMENT.match(page) or not sdk.fs.exists(index):
                    continue
                head = sdk.fs.read_bytes(index, 0, 8192).decode("utf-8", "replace")
                title, said = TITLE.search(head), DESCRIPTION.search(head)
                path = f"/{p['name']}" if page == "index" else f"/{p['name']}/{page}"
                found.append({"plugin": p["name"], "page": page, "path": path,
                              "title": title.group(1).strip() if title and title.group(1).strip() else page,
                              "description": html.unescape((said.group(1) or said.group(2) or "").strip()) if said else "",
                              "hidden": bool(NOINDEX.search(head)),
                              "running": p["state"] == "active", "state": p["state"], "error": p.get("error") or ""})
        return found

    @capability("http", label="list the web app's pages")
    def pages(self, sdk) -> list:
        """Every plugin's pages, running or not, and where they open: [{plugin, page, path (the address in the web
        app, "/models": a link to it in the chat opens it), title, description (what it is for, from its
        <meta name="description">), hidden (kept off Home: for developers), favorite (its place among the person's
        favorites, 1 to 4, or 0), running, state, error}]."""
        return self._pages(sdk)

    def _know_plugins(self, sdk):
        listed = sdk.plugins.list()
        self._folders = {p["name"]: (p.get("path") or "").replace("\\", "/").rstrip("/").lower() for p in listed
                         if p.get("path")}
        self._owners = {cap: p["name"] for p in listed for cap in p.get("provides") or []}
        self._paged = {p["name"] for p in listed if p.get("path") and sdk.fs.exists(f"{p['path']}/pages")}

    @observe("plugins")
    def _plugins_changed(self, sdk, event):
        """A plugin was added, removed, or changed state: Home's index shows it, and the open pages of one that runs
        (again: a reload is a fresh instance) read again. A plugin that stopped is not told: the shell covers its pages."""
        self._know_plugins(sdk)
        self._found = None
        self._emit(sdk, {"type": "pages"})
        self._new_pages(sdk)
        self._plugin_news(sdk, [c for c in event.get("changes") or [] if isinstance(c, dict)])
        self._used(sdk, {c.get("name") for c in event.get("changes") or [] if isinstance(c, dict) and c.get("state") == "active"})

    def _plugin_news(self, sdk, changes):
        """A plugin added, removed or edited is a notice to every device. Edited means its files changed: a
        plugin reloaded along with one it needs, restarted, or turned off and on is not news. The plugins there when
        http loaded (Second Brain starting) are known already, so a start says nothing."""
        listed = {p["name"]: p for p in sdk.plugins.list()}
        for change in changes:
            name = str(change.get("name") or "")
            if change.get("state") == "disposed" or name not in listed:
                if self._files.pop(name, None) is not None:
                    self._emit(sdk, {"type": "notice", "text": f"Plugin deleted: {name}", "plugin": name, "change": "removed"})
                continue
            p = listed[name]
            stamp, before = self._plugin_stamp(sdk, p.get("path")), self._files.get(name)
            self._files[name] = stamp
            if before == stamp:
                continue
            text = f"New plugin: {name}" if before is None else f"Plugin edited: {name}"
            if p["state"] != "active":
                text += f"; it is not running ({p.get('error') or p['state']})"
            self._emit(sdk, {"type": "notice", "text": text, "plugin": name, "change": "new" if before is None else "edited"})

    @observe("approvals.set_mode")
    def _mode_changed(self, sdk, event):
        """The approval mode changed: every device's Home shows the new one."""
        if event.get("ok"):
            self._emit(sdk, {"type": "mode", "mode": event.get("result")})

    @observe("app.shutdown", "app.restart")
    def _stopping(self, sdk, event):
        """The person said yes to shutting down or restarting: every device's Home shows it, whoever asked. A last word:
        it may not get out before this plugin is unloaded too."""
        if event.get("ok"):
            frame = f"data: {json.dumps({'type': 'stopping', 'restart': event['observed'] == 'app.restart', 'live': True})}\n\n"
            with self._streams:
                conns = list(self._subs)
                for conn in conns:
                    self._queue(conn, frame)
            self._drain(sdk, conns)

    @observe("fs.write", "fs.write_bytes", "fs.delete", "fs.move", "fs.mkdir", "proc.run", "config.write", "kinds.call")
    def _heard(self, sdk, event):
        """What may change what a plugin's pages show, and its pages' own files changing.

        A plugin is "used" (its open pages read again, on every device) when it writes a file or a setting, when a
        command it runs changed files, when another writes one of its settings, and when one of its members of a
        kind is called (an agent's tool, say). A page's own calls are not a use: a read would echo back as a change
        and read again, for ever; what a page's call writes is heard as the write. Not heard: what a plugin keeps in
        another plugin's store (a database), and a command that changes files its command line did not name.

        Files in a plugin's pages/ refresh Home's index too, and a device showing that page is told ("page_changed";
        page "" is every page of the plugin). What changes outside Second Brain (an editor) is not heard."""
        if not event.get("ok"):
            return
        call, args, caller = event["observed"], event.get("args") or {}, (event.get("caller") or {}).get("name", "")
        result = event.get("result") if isinstance(event.get("result"), dict) else {}
        if call == "kinds.call":
            if args.get("kind") not in ("page", "prompt", "hook"):     # those two run on every turn and change nothing
                self._used(sdk, {self._owners.get(str(args.get("name") or "").partition(".")[0])})
            return
        if call == "config.write":
            key = str(args.get("key") or "")
            if caller == self.name and key == f"{self.name}.port":     # its own write: the observer above is not told
                self._port_moved(sdk)
            if caller == self.name and key == f"{self.name}.favorites":
                self._emit(sdk, {"type": "pages"})
            self._used(sdk, {caller, key.partition(".")[0] if "." in key else caller})
            return
        if call == "proc.run":
            paths = [c.get("path") for c in result.get("changed") or [] if isinstance(c, dict)]
        else:
            paths = [result.get("path"), result.get("src"), result.get("dst")]
        if call != "proc.run" or paths:
            self._used(sdk, {caller})
        hit = {self._page_of(p) for p in paths if isinstance(p, str)} - {None}
        self._paged |= {plugin for plugin, _ in hit}
        for plugin, page in sorted(hit):
            self._emit(sdk, {"type": "page_changed", "plugin": plugin, "page": page})
        if hit:
            self._found = None
            self._emit(sdk, {"type": "pages"})
            self._new_pages(sdk)

    @observe("kinds.call", "net.http", "proc.run", "threading.join")
    def _at_work(self, sdk, event):
        """A call ended: the plugins it passed through are at work, and so is the one that answered it. A call is only
        heard once it is over, but a long one makes others, and each of those says who waits for it.

        These few of the kernel's calls name everyone in a turn: its tools, hooks and models are kinds.call, and the
        agent looks at a long tool once a second (threading.join). Hearing every call ("*") would say little more, and
        made each call of every plugin slower, all day.

        Only what one plugin does for another: a page asking its own plugin for news, and a plugin's timer looking at
        the clock, go on all day and say nothing. A turn that opened a stream (a model's reply) is at work until it
        goes on elsewhere, though it hears nothing from a model that thinks. Not this plugin, which every page's call
        passes through. Told to the devices twice a second at most, and only while there are any."""
        if not self._subs:
            return
        path = str((event.get("caller") or {}).get("chain") or "")
        root, *chain = path.split(" \u2192 ")
        member = str((event.get("args") or {}).get("name") or "") if event["observed"] == "kinds.call" else ""
        owner = self._owners.get(member.partition(".")[0])                     # the plugin that answered, if one did
        line = [n for n in [*chain, owner] if n in self._folders and n != self.name]
        if len(set(line)) < 2 or (root == "plugin" and len(chain) < 2):
            return
        with self._lock:
            turn = str((event.get("context") or {}).get("turn") or "")
            if turn:
                for waiting in [w for w in self._waits if w[0] == turn and not path.startswith(w[1])]:   # it goes on
                    del self._waits[waiting]
                if event.get("result") == "(a stream)":
                    self._waits[turn, path] = (set(line), time.monotonic() + QUIET)
            for i, name in enumerate(line):
                self._work[name] = self._work.get(name, False) or any(n != name for n in line[i + 1:])
            if self._telling:
                return
            self._telling = True
        try:
            sdk.threading.start("_tell_work")
        except sdk.Failed:                            # too many threads at once: the next call tries again
            with self._lock:
                self._telling = False

    def _tell_work(self, sdk):
        """Tell the devices who is at work until nobody is. One still being sent to goes without: it is news of the moment."""
        while True:
            with self._lock:
                work, self._work, now = self._work, {}, time.monotonic()
                self._waits = {key: wait for key, wait in self._waits.items() if wait[1] > now}
                for names, _ in self._waits.values():
                    work.update(dict.fromkeys(names, True))
                if not work:
                    self._telling = False
                    return
            frame = f"data: {json.dumps({'type': 'work', 'plugins': work, 'live': True})}\n\n"
            with self._streams:
                conns = [conn for conn, out in self._subs.items() if not out["busy"]]
                for conn in conns:
                    self._queue(conn, frame)
            self._drain(sdk, conns)
            time.sleep(WORK_GAP)

    def _new_pages(self, sdk):
        """A page that was not there before (an agent wrote one, a plugin with pages came) is a notice to every device,
        linking to it."""
        found = {(p["plugin"], p["page"]): p for p in self._pages(sdk)}
        with self._lock:
            new, self._known = [found[k] for k in found if k not in self._known], set(found)
        for p in (p for p in new if not p["hidden"]):
            title = p["title"].replace("[", "(").replace("]", ")")
            self._emit(sdk, {"type": "notice", "text": f"New page: [{title}]({p['path']})", "plugin": p["plugin"], "change": "new",
                             "page": p["path"], "title": p["title"]})

    def _used(self, sdk, names):
        """Tell every device these plugins were used, so their open pages read again (sb.on("changed")); collected
        for USED_GAP first, so a burst of writes is one event per plugin."""
        names = {n for n in names if n in self._paged}
        if not names:
            return
        with self._lock:
            self._due |= names
            if self._flushing:
                return
            self._flushing = True
        try:
            sdk.threading.start("_flush")
        except sdk.Failed:                            # too many threads at once: the next use tries again
            with self._lock:
                self._flushing = False

    def _flush(self, sdk):
        while True:
            time.sleep(USED_GAP)
            with self._lock:
                due, self._due = sorted(self._due), set()
                if not due:
                    self._flushing = False
                    return
            for name in due:
                self._emit(sdk, {"type": "used", "plugin": name})

    def _page_of(self, path):
        """(plugin, page) for a path in a plugin's pages/<page>/; (plugin, "") for its folder or its pages/ itself."""
        path = path.replace("\\", "/").rstrip("/")
        low = path.lower()
        for plugin, folder in self._folders.items():
            if low in (folder, f"{folder}/pages"):
                return plugin, ""
            if low.startswith(f"{folder}/pages/"):
                page = path[len(folder) + 7:].split("/")[0]
                return (plugin, page) if SEGMENT.match(page) else None
        return None

    def _frame_key(self, sdk, body):
        """A page, ready to open in one request: a key for its files, for the frames the shell opens of it (one per page:
        every frame of it shares it, so opening many never pushes another page's out), its index.html and title, and its
        own modules; refused if its plugin is not running."""
        plugin, page = body.get("plugin"), body.get("page")
        entry, folder = self._page_folder(sdk, plugin, page)
        if entry["state"] != "active":
            why = entry.get("error") or entry["state"]
            raise Refused(409, f"the plugin '{plugin}' is not running: {why}", "not_running")
        now = time.monotonic()
        with self._lock:
            for old in [k for k, v in self._keys.items() if v["until"] < now]:
                del self._keys[old]
            key = next((k for k, v in self._keys.items() if (v["plugin"], v["page"], v["folder"]) == (plugin, page, folder)), "")
            while not key and len(self._keys) >= MAX_KEYS:
                del self._keys[min(self._keys, key=lambda k: self._keys[k]["until"])]
            key = key or secrets.token_urlsafe(12)
            self._keys[key] = {"plugin": plugin, "page": page, "folder": folder, "until": now + KEY_LIFE}
        index = sdk.fs.read_bytes(f"{folder}/pages/{page}/index.html").decode("utf-8", "replace")
        title = TITLE.search(index)
        return {"key": key, "base": f"/pages/{key}/{plugin}/{page}/", "stamp": self._stamp(sdk, folder, page),
                "title": title.group(1).strip() if title and title.group(1).strip() else page, "html": index,
                "modules": self._modules(sdk, f"{folder}/pages/{page}", index)}

    @staticmethod
    def _modules(sdk, folder, index):
        """The page's own module scripts, as paths in its folder: those index.html names, and what they import from
        the folder, and so on (a regex's reading: an import it misses is only fetched later). The shell has the frame
        fetch them all at once, where each level of imports would otherwise be another round trip."""
        found, todo = [], [(m, "") for m in MODULE_TAG.findall(index)]
        while todo and len(found) < MAX_MODULES:
            src, at = todo.pop(0)
            path = posixpath.normpath(posixpath.join(at, src.split("?")[0].split("#")[0]))
            if path in found or path.startswith(("..", "/")) or "://" in src or not all(SEGMENT.match(p) for p in path.split("/")):
                continue
            found.append(path)
            try:
                text = sdk.fs.read_bytes(f"{folder}/{path}", 0, MAX_FILE).decode("utf-8", "replace")
            except sdk.Failed:
                continue
            todo += [(m, posixpath.dirname(path)) for m in IMPORT.findall(text)]
        return found

    @staticmethod
    def _page_folder(sdk, plugin, page):
        """(the plugin's entry in plugins.list, its folder) for a page that is there."""
        if not isinstance(plugin, str) or not isinstance(page, str) or not SEGMENT.match(plugin) or not SEGMENT.match(page):
            raise Refused(400, 'send {"plugin": "...", "page": "..."}', "invalid_argument")
        entry = next((p for p in sdk.plugins.list() if p["name"] == plugin), None)
        if entry is None:
            raise Refused(404, f"there is no plugin named '{plugin}'", "not_found")
        folder = entry.get("path") or ""
        if not sdk.fs.exists(f"{folder}/pages/{page}/index.html"):
            raise Refused(404, f"the plugin '{plugin}' has no page '{page}'", "not_found")
        return entry, folder

    @staticmethod
    def _web_stamp(sdk):
        """What the shell's own files (web/) are now, in a few characters; any change changes it."""
        files = sdk.fs.list(f"{sdk.paths.get('self')}/web", recursive=True, files_only=True, details=True, limit=2000)["entries"]
        return hashlib.sha1("|".join(sorted(f"{e['path']}|{e['size']}|{e['mtime']}" for e in files)).encode("utf-8")).hexdigest()[:16]

    def _check_web(self, sdk):
        """The shell's files changed (an edit, here or in an editor): tell every device ("web_changed"), whose shell has
        its service worker fetch them and then offers a reload. Looked at every WEB_CHECK seconds."""
        stamp = self._web_stamp(sdk)
        if stamp != self._web:
            self._web = stamp
            self._emit(sdk, {"type": "web_changed", "web": stamp})

    @staticmethod
    def _plugin_stamp(sdk, path):
        """What a plugin's files are now, in a few characters (its compiled caches left out): any edit changes it."""
        try:
            if not path or sdk.fs.stat(path)["is_file"]:
                files = [sdk.fs.stat(path)] if path else []
            else:
                files = sdk.fs.list(path, recursive=True, files_only=True, details=True, limit=2000)["entries"]
        except sdk.Failed:                                # gone, or not to be read
            return ""
        shown = sorted(f"{e['path']}|{e['size']}|{e['mtime']}" for e in files
                       if "__pycache__" not in str(e["path"]).replace("\\", "/").split("/"))
        return hashlib.sha1("|".join(shown).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _stamp(sdk, folder, page):
        """What the page's files are now (names, sizes, times), in a few characters; any change changes it. Read from
        the disk, so it sees an edit made anywhere, VS Code included."""
        files = sdk.fs.list(f"{folder}/pages/{page}", recursive=True, files_only=True, details=True, limit=2000)["entries"]
        seen = sorted(f"{e['path']}|{e['size']}|{e['mtime']}" for e in files)
        return hashlib.sha1("|".join(seen).encode("utf-8")).hexdigest()[:16]

    def _page_error(self, sdk, plugin, page, body):
        """An error in a page's script, which the shell reports: to the log, where the person and the agent who wrote
        the page can read it."""
        if not SEGMENT.match(plugin) or not SEGMENT.match(page):
            raise Refused(400, "name the plugin and the page", "invalid_argument")
        message = " ".join(str(body.get("message") or "(no message)").split())[:500]     # one line: none forged after it
        sdk.log.warning(f"the page /{plugin}/{page} failed: {message}")
        return {}

    def _keyed(self, key, plugin, page):
        """The folder of the page a frame key was given for, if the path names that page; using a key keeps it."""
        now = time.monotonic()
        with self._lock:
            entry = self._keys.get(key)
            if not entry or entry["until"] < now or (entry["plugin"], entry["page"]) != (plugin, page):
                raise Refused(404, "this page's key is not known (any more); open the page again", "not_found")
            entry["until"] = now + KEY_LIFE
            return f"{entry['folder']}/pages/{page}"

    def _call(self, sdk, body):
        """A page's sb.call: a method of the page's own plugin (the shell names it) marked kind="page"."""
        member, args = self._member(sdk, body)
        if member.get("stream"):
            raise Refused(400, f"{member['name']} yields: read it with sb.stream", "invalid_argument")
        return self._plain(member["name"], sdk.kinds.call("page", member["name"], args))

    # --- bytes for a page (sb.url) ---------------------------------------------------------------------

    def _url_open(self, sdk, body):
        """A page's sb.url: an address, under the page's key, for the bytes a member of its own plugin marked
        kind="page" returns (the shell names the plugin and the page). The member reads them, with its own rights:
        http only passes them on. The same member and arguments keep one address, so a browser's cache serves a
        repeat. A member that yields gives a reply left open (_url_pump)."""
        member, args = self._member(sdk, body)
        base = self._frame_key(sdk, body)["base"]
        stream = bool(member.get("stream"))
        windowed = not stream and {"offset", "length"} <= {p.get("name") for p in member.get("params") or []}
        same = json.dumps([body["plugin"], body["page"], member["name"], args], sort_keys=True, default=str)
        now = time.monotonic()
        with self._lock:
            for old in [k for k, v in self._urls.items() if v["until"] < now]:
                del self._urls[old]
            uid = next((k for k, v in self._urls.items() if v["same"] == same), "")
            while not uid and len(self._urls) >= MAX_URLS:
                del self._urls[min(self._urls, key=lambda k: self._urls[k]["until"])]
            uid = uid or secrets.token_urlsafe(12)
            self._urls[uid] = {"same": same, "plugin": body["plugin"], "page": body["page"], "name": member["name"],
                               "args": args, "windowed": windowed, "stream": stream, "until": now + KEY_LIFE}
        return {"url": f"{base}~url/{uid}"}

    def _url_stream(self, sdk, request, entry):
        """An sb.url reply from a member that yields: its first item {type} gives the head, and _url_pump writes the
        rest as it comes. Never cached, and no ranges."""
        stream = sdk.kinds.call("page", entry["name"], entry["args"])
        items = iter(stream)                     # one reading throughout: a second iter() would start another
        try:
            head = next(items, None)
            kind = str(head.get("type") or "") if isinstance(head, dict) else ""
            if not kind:
                raise Refused(400, f"{entry['name']} should yield {{'type': ...}} first, then bytes, for sb.url",
                              "invalid_argument")
            with self._lock:
                self._writing[request["id"]] = (stream, items)
            sdk.threading.start("_url_pump", {"rid": request["id"]})
        except BaseException:
            stream.close()
            raise
        # No nosniff here: a page's frame is another origin, and the browser lets a nosniff reply through to an <img>
        # only with an image's own type, which a live picture (multipart/x-mixed-replace) is not.
        headers = {"Content-Type": kind, "Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"}
        if kind.split(";")[0].strip().lower() in SCRIPTED:
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
        return {"status": 200, "headers": headers, "stream": True}

    def _url_pump(self, sdk, rid):
        """Write an open sb.url reply from its stream, a chunk an item, until the stream ends or the reader goes. A
        write waits while the reader is slow, so a member that yields its newest picture each time never runs ahead."""
        with self._lock:
            stream, items = self._writing.pop(rid, (None, None))
        if stream is None:
            return
        try:
            for chunk in items:
                if not isinstance(chunk, (bytes, bytearray)):
                    sdk.log.warning(f"an sb.url stream yielded {type(chunk).__name__}, not bytes: it was ended")
                    break
                if not sdk.net.push(rid, bytes(chunk)):
                    break
        except (sdk.Denied, sdk.Failed) as exc:
            sdk.log.info(f"an sb.url stream ended: {exc}")
        finally:
            stream.close()
            sdk.net.close(rid)

    def _url_bytes(self, sdk, request, plugin, page, uid):
        """The bytes at an sb.url address: the member called now (a file read now is the file as it is now), all of
        them or the range asked for. A member that takes offset and length is asked for one window at a time."""
        now = time.monotonic()
        with self._lock:
            entry = self._urls.get(uid)
            if not entry or entry["until"] < now or (entry["plugin"], entry["page"]) != (plugin, page):
                raise Refused(404, "this address is not known (any more): ask sb.url again", "not_found")
            entry["until"] = now + KEY_LIFE
        if entry["stream"]:
            return self._url_stream(sdk, request, entry)

        def take(**window):
            return _bytes_of(entry["name"], sdk.kinds.call("page", entry["name"], {**entry["args"], **window}), entry["args"])

        match = RANGE.match(request["headers"].get("range", "").strip())
        if match and not match.group(1) and not match.group(2):
            match = None
        if entry["windowed"]:
            if match and not match.group(1):                  # the last n bytes: the size first
                size = take(offset=0, length=1)[2]
                start = max(0, (size or 0) - int(match.group(2)))
            else:
                start = int(match.group(1)) if match else 0
            end = int(match.group(2)) if match and match.group(1) and match.group(2) else None
            data, kind, size, save_as = take(offset=start, length=WINDOW if end is None else max(1, min(end - start + 1, WINDOW)))
            if not match:                                     # all of it, window by window
                if size is not None and size > MAX_WHOLE:
                    raise Refused(413, f"{size} bytes is too many for one request; ask for a range", "too_many")
                chunks, at = [data], len(data)
                while data and (size is None or at < size) and at < MAX_WHOLE:
                    data = take(offset=at, length=WINDOW)[0]
                    chunks.append(data)
                    at += len(data)
                data = b"".join(chunks)
        else:
            data, kind, _, save_as = take()
            size = len(data)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                    end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
                else:
                    start, end = max(0, size - int(match.group(2))), size - 1
                data = data[start:end + 1]
        headers = {"Content-Type": kind, "Accept-Ranges": "bytes", "Cache-Control": "private, max-age=60",
                   "X-Content-Type-Options": "nosniff", "Access-Control-Allow-Origin": "*"}
        if save_as:                                           # a page's link can't say "download" across origins
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(save_as, safe='')}"
        if kind.split(";")[0].strip().lower() in SCRIPTED:    # opened on its own, it would run as the shell's origin
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
        if not match:
            return {"status": 200, "headers": headers, "body": data}
        if not data and size is not None and start >= size:
            return {"status": 416, "headers": {**headers, "Content-Range": f"bytes */{size}"}, "body": b""}
        headers["Content-Range"] = f"bytes {start}-{start + max(len(data), 1) - 1}/{size if size is not None else '*'}"
        return {"status": 206, "headers": headers, "body": data}

    @staticmethod
    def _member(sdk, body):
        """(the page member a page asks for, its arguments)."""
        plugin, method, args = body.get("plugin"), body.get("method"), body.get("args", {})
        if not isinstance(plugin, str) or not isinstance(method, str) or not isinstance(args, dict):
            raise Refused(400, 'send {"plugin": "...", "method": "...", "args": {...}}', "invalid_argument")
        found = [m for m in sdk.kinds.list("page") if m["plugin"] == plugin and m["method"] == method]
        if not found:
            raise Refused(404, f"the plugin '{plugin}' has no method '{method}' its pages may call (a method marked "
                               "kind=\"page\")", "not_found")
        return found[0], args

    # --- pages' streams (sb.stream) ----------------------------------------------------------------------

    def _flow_open(self, sdk, body):
        """Open a page's stream, or join the shared one being read; read on a thread of ours (_pump)."""
        conn, member_id = body.get("connection"), body.get("member")
        if not isinstance(member_id, str) or not member_id:
            raise Refused(400, 'send {"plugin", "method", "args", "connection", "member"}', "invalid_argument")
        member, args = self._member(sdk, body)
        if not member.get("stream"):
            raise Refused(400, f"{member['name']} does not yield: call it with sb.call", "invalid_argument")
        shared, key = bool((member.get("meta") or {}).get("shared")), json.dumps([member["name"], args], sort_keys=True)
        with self._streams, self._lock:             # the connection is still there as the member joins it (_lost)
            if conn not in self._subs:
                raise Refused(409, "that event stream is not connected (any more): open the stream again once it is",
                              "not_connected")
            for sid, flow in self._flows.items():
                if shared and flow["shared"] and flow["key"] == key and flow["state"] == "open":
                    flow["members"][member_id] = {"conn": conn, "lost": None}
                    return {"id": sid, "n": flow["n"]}
            if sum(f["state"] != "ended" for f in self._flows.values()) >= MAX_FLOWS:
                raise Refused(503, f"pages have {MAX_FLOWS} streams open already; close one first", "busy")
            sid = secrets.token_urlsafe(9)
            flow = self._flows[sid] = {"key": key, "name": member["name"], "shared": shared, "stream": None, "n": 0,
                                       "members": {member_id: {"conn": conn, "lost": None}},
                                       "ring": deque(maxlen=FLOW_RING), "state": "starting", "end": None}
        try:
            flow["stream"] = sdk.kinds.call("page", member["name"], args)
            sdk.threading.start("_pump", {"sid": sid})
        except BaseException:
            with self._lock:
                self._flows.pop(sid, None)
            if flow["stream"] is not None:
                flow["stream"].close()
            raise
        with self._lock:
            closing = flow["state"] == "closing"        # its reader left while it started
            if flow["state"] == "starting":
                flow["state"] = "open"
        if closing:
            flow["stream"].close()
        return {"id": sid, "n": 0}

    def _pump(self, sdk, sid):
        """Read one stream to its end (or until nobody reads it, and it is closed), sending its items as they come."""
        flow, end = self._flows[sid], {"type": "stream_end", "id": sid}
        try:
            for item in flow["stream"]:
                try:
                    json.dumps(item)
                except (TypeError, ValueError):
                    raise Refused(400, f"{flow['name']} yielded something that cannot be sent as JSON", "invalid_argument") from None
                with self._lock:
                    n, flow["n"] = flow["n"], flow["n"] + 1
                    flow["ring"].append((n, item))
                self._tell(sdk, flow, {"type": "stream", "id": sid, "n": n, "items": [item]})
        except (Refused, sdk.Denied, sdk.Failed) as exc:
            end.update(self._failed(sdk, exc)[1])
        except Exception as exc:  # noqa: BLE001 - a bug here must still end the stream for its readers
            end.update({"error": f"reading {flow['name']} failed: {exc}", "code": "error"})
            raise
        finally:
            flow["stream"].close()
            with self._lock:                            # kept LOST_GRACE for a reader whose connection died unnoticed,
                flow["state"], flow["end"], flow["ended"] = "ended", end, time.monotonic()    # to claim it (_sweep)
            self._tell(sdk, flow, end)

    # --- pages' sockets (sb.socket) ------------------------------------------------------------------------

    def _socket_ticket(self, sdk, body):
        """A page's sb.socket, first step: its method (one that yields) and receiver (one that does not), both its own
        plugin's and marked kind="page", are checked here, where a refusal can say why; the WebSocket opened with the
        ticket (_socket_open) carries no body."""
        member, args = self._member(sdk, body)
        if not member.get("stream"):
            raise Refused(400, f"{member['name']} does not yield: a socket's method yields what goes to the page",
                          "invalid_argument")
        receiver = body.get("receiver") or ""
        if receiver:
            found = self._member(sdk, {**body, "method": receiver})[0]
            if found.get("stream"):
                raise Refused(400, f"{found['name']} yields: a socket's receiver takes one message and returns",
                              "invalid_argument")
            receiver = found["name"]
        now = time.monotonic()
        with self._lock:
            for old in [k for k, t in self._tickets.items() if t["until"] < now]:
                del self._tickets[old]
            if len(self._tickets) >= MAX_KEYS:
                raise Refused(503, "too many sockets are being opened at once; try again", "busy")
            ticket = secrets.token_urlsafe(12)
            self._tickets[ticket] = {"plugin": body["plugin"], "name": member["name"], "receiver": receiver,
                                     "args": args, "until": now + TICKET_LIFE}
        return {"ticket": ticket}

    def _socket_open(self, request):
        """The WebSocket of a ticket: taken (101) while fewer than MAX_SOCKETS are open. Its method starts once the
        kernel says it is open (_socket_heard): only then can it be written to."""
        parts = request["path"].strip("/").split("/")
        with self._lock:
            entry = self._tickets.pop(parts[2], None) if len(parts) == 3 and parts[1] == "sockets" else None
            if entry is None or entry["until"] < time.monotonic():
                raise Refused(404, "this socket's ticket is not known (any more): open the socket again", "not_found")
            if len(self._live) >= MAX_SOCKETS:
                raise Refused(503, f"pages have {MAX_SOCKETS} sockets open already; close one first", "busy")
            self._live[request["id"]] = {**entry, "agent": bool(AGENT.search(request["headers"].get("cookie", ""))),
                                         "stream": None}
        return {"status": 101}

    def _socket_heard(self, sdk, request):
        """A page's socket opened, a message on it, or its end. The kernel brings them one at a time, in order. Its
        opening starts the method; each message is a call of the receiver."""
        sid = request["id"]
        with self._lock:
            entry = self._live.pop(sid, None) if request.get("closed") else self._live.get(sid)
        if entry is None:
            return None
        if request.get("closed"):
            if entry["stream"] is not None:
                entry["stream"].close()             # the method's finally runs, and the pump ends
            return None
        with sdk.scope(agent_browser=True) if entry["agent"] else nullcontext():   # the agent's browser stays its own
            if request.get("opened"):
                try:
                    entry["stream"] = sdk.kinds.call("page", entry["name"], {**entry["args"], "socket": sid})
                    sdk.threading.start("_socket_pump", {"sid": sid})
                except (sdk.Denied, sdk.Failed) as exc:
                    if entry["stream"] is not None:
                        entry["stream"].close()
                    sdk.net.send(sid, json.dumps({"sb/end": self._failed(sdk, exc)[1]}))
                    sdk.net.close(sid)
                return None
            message = request["message"]
            if isinstance(message, str):
                try:
                    message = json.loads(message)
                except ValueError:
                    sdk.log.warning(f"a page's socket to {entry['name']} sent a message that is not JSON")
                    return None
            if entry["receiver"]:
                try:
                    sdk.kinds.call("page", entry["receiver"], {**entry["args"], "socket": sid, "message": message})
                except (sdk.Denied, sdk.Failed) as exc:
                    sdk.log.info(f"a page's message to {entry['receiver']} failed: {exc}")
        return None

    def _socket_pump(self, sdk, sid):
        """Write a page's socket from its method, a message an item (bytes as binary, anything else as JSON), until the
        method ends or the socket does. A write waits while the page is slow to take it. The end goes last, with why
        when it failed."""
        with self._lock:
            entry = self._live.get(sid)
        if entry is None or entry["stream"] is None:
            return
        end = {}
        try:
            for item in entry["stream"]:
                data = bytes(item) if isinstance(item, (bytes, bytearray)) else json.dumps(item)
                if not sdk.net.send(sid, data):
                    return
        except (Refused, sdk.Denied, sdk.Failed) as exc:
            end = self._failed(sdk, exc)[1]
        except (TypeError, ValueError):
            end = {"error": f"{entry['name']} yielded something that is neither bytes nor JSON", "code": "invalid_argument"}
        finally:
            entry["stream"].close()
        sdk.net.send(sid, json.dumps({"sb/end": end}))
        sdk.net.close(sid)

    def _tell(self, sdk, flow, item):
        """A live event (no id, not kept) to the connections reading this stream now."""
        frame = f"data: {json.dumps({**item, 'live': True})}\n\n"
        with self._streams:
            with self._lock:
                conns = {m["conn"] for m in flow["members"].values() if m["lost"] is None}
            for conn in conns:
                self._queue(conn, frame)
        self._drain(sdk, conns)

    def _flow_leave(self, sid, member):
        with self._lock:
            flow = self._flows.get(sid)
            if not flow:
                return {}
            flow["members"].pop(member, None)
            stop = not flow["members"] and flow["state"] in ("starting", "open")
            if stop:
                flow["state"] = "closing"               # nobody joins it now: it ends at its next yield
            elif not flow["members"] and flow["state"] == "ended":
                self._flows.pop(sid, None)
        if stop and flow["stream"] is not None:         # _pump's read ends, and it says so to nobody
            flow["stream"].close()
        return {}

    def _flow_claim(self, sdk, body):
        """A device's streams come on its new connection: first what was sent from 'next' on, and the end if it came."""
        conn, members = body.get("connection"), body.get("members")
        if not isinstance(members, dict) or not all(isinstance(m, dict) for m in members.values()):
            raise Refused(400, 'send {"connection", "members": {member: {"id", "next"}}}', "invalid_argument")
        found = {}
        with self._streams:
            if conn not in self._subs:
                raise Refused(409, "that event stream is not connected (any more)", "not_connected")
            with self._lock:
                for member, seen in members.items():
                    sid, after = seen.get("id"), seen.get("next")
                    flow = self._flows.get(sid) if isinstance(sid, str) else None
                    missed = [(n, item) for n, item in flow["ring"] if n >= after] if flow and type(after) is int else []
                    if (not flow or member not in flow["members"] or type(after) is not int
                            or (after < flow["n"] and (not missed or missed[0][0] != after))):
                        found[member] = False           # gone, or past what is kept
                        continue
                    if missed:
                        self._queue(conn, f"data: {json.dumps({'type': 'stream', 'id': sid, 'n': after, 'items': [i for _, i in missed], 'live': True})}\n\n")
                    if flow["state"] == "ended":
                        self._queue(conn, f"data: {json.dumps({**flow['end'], 'live': True})}\n\n")
                        del flow["members"][member]
                        if not flow["members"]:
                            self._flows.pop(sid, None)
                    else:
                        flow["members"][member] = {"conn": conn, "lost": None}
                    found[member] = True
        self._drain(sdk, [conn])
        return {"streams": found}

    def _lost(self, conns):
        """These connections are gone: their streams wait LOST_GRACE for their devices to claim them again."""
        if not conns:
            return
        now = time.monotonic()
        with self._lock:
            for flow in self._flows.values():
                for m in flow["members"].values():
                    if m["conn"] in conns and m["lost"] is None:
                        m["lost"] = now

    def _sweep(self):
        """Forget the readers whose connections were lost over LOST_GRACE ago, and a stream ended that long ago; a stream
        left with no readers is closed."""
        now, stop = time.monotonic(), []
        with self._lock:
            for sid, flow in list(self._flows.items()):
                if flow["state"] == "ended" and now - flow["ended"] > LOST_GRACE:
                    self._flows.pop(sid, None)          # who read it to the end has it; who was away has had time
                    continue
                for member in [k for k, m in flow["members"].items() if m["lost"] and now - m["lost"] > LOST_GRACE]:
                    del flow["members"][member]
                if not flow["members"] and flow["state"] in ("starting", "open"):
                    flow["state"] = "closing"
                    if flow["stream"] is not None:
                        stop.append(flow["stream"])
        for stream in stop:
            stream.close()

    @staticmethod
    def _plain(name, value):
        """The value, if it can be sent as JSON."""
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            if hasattr(value, "close"):
                value.close()
            raise Refused(400, f"{name} answers a stream or a handle, which cannot be sent as JSON", "invalid_argument") from None
        return value

    # --- the bridge: one SDK call per request --------------------------------------------------------

    @staticmethod
    def _offered(sdk):
        """Every call the bridge offers, each written out so the kernel sees it and the person's approval of
        the plugin covers it. A call the person has not allowed still asks them, as any plugin's would."""
        return {
            "config.read": lambda **kw: sdk.config.read(**kw),
            "config.write": lambda **kw: sdk.config.write(**kw),
            "approvals.mode": lambda **kw: sdk.approvals.mode(**kw),
            "approvals.modes": lambda **kw: sdk.approvals.modes(**kw),
            "approvals.set_mode": lambda **kw: sdk.approvals.set_mode(**kw),
            "plugins.list": lambda **kw: sdk.plugins.list(**kw),
            "plugins.describe": lambda **kw: sdk.plugins.describe(**kw),
            "plugins.enable": lambda **kw: sdk.plugins.enable(**kw),
            "plugins.disable": lambda **kw: sdk.plugins.disable(**kw),
            "kinds.defined": lambda **kw: sdk.kinds.defined(**kw),
            "kinds.list": lambda **kw: sdk.kinds.list(**kw),
            "commands.run": lambda name, args="": sdk.kinds.call("command", name, {"args": str(args)}),
            "info.list": lambda **kw: sdk.info.list(**kw),
            "info.describe": lambda **kw: sdk.info.describe(**kw),
            "fs.list": lambda **kw: sdk.fs.list(**kw),
            "paths.get": lambda **kw: sdk.paths.get(**kw),
            "app.restart": lambda **kw: sdk.app.restart(**kw),
            "app.shutdown": lambda **kw: sdk.app.shutdown(**kw),
        }

    def _bridge(self, sdk, name, kw):
        """Make the call 'name' with the arguments 'kw', as the person's own work in this front end."""
        try:
            value = self._offered(sdk)[name](**kw)
        except TypeError as exc:                      # the lambda took the arguments: the names did not fit
            raise Refused(400, f"{name} does not take these arguments: {exc}", "invalid_argument")
        return self._plain(name, value)

    @staticmethod
    def _body(request):
        try:
            body = json.loads(request["body"] or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise Refused(400, "the body must be a JSON object, like {\"answer\": \"yes\"}", "invalid_argument")
        return body

    # --- the command /web ------------------------------------------------------------------------------

    @capability("http", kind="command")
    def web(self, sdk, args):
        """Where the web front end is, and the browsers connected to it now."""
        port, public = self.settings.get("port"), str(self.settings.get("public_url") or "").strip().rstrip("/")
        if not port:
            where = "off (the setting http.port is 0)"
        elif port in self._ports:
            where = f"http://localhost:{port}"
        else:
            where = (f"not on port {port} yet: it waits for your yes, or you said no (/restart asks again); "
                     "the old port answers until then")
        lines = ["The web front end:", f"  on this computer   {where}",
                 f"  proxy address      {public}" if public else
                 "  proxy address      not set up: put the address a proxy (tailscale serve) answers at in http.public_url"]
        if self.settings.get("secret_token"):
            lines.append("  a token is set: a new device asks for it once (the setting http.secret_token)")
        with self._streams:
            browsers = [dict(sub) for sub in self._subs.values()]
        now = time.monotonic()
        lines.append(f"  pages open         {len(browsers) or 'none'}")
        public_host = urlsplit(public).netloc.lower() if public else ""
        for b in sorted(browsers, key=lambda b: b["since"]):
            host = b["host"].lower()
            if public_host and host == public_host:
                through = "through the proxy"
            elif (urlsplit("//" + host).hostname or "") in ("localhost", "127.0.0.1", "::1"):
                through = "on this computer"
            else:
                through = f"at {host}"
            lines.append(f"    {_browser(b['agent'])}, {through}, {_since(now - b['since'])}")
        return "\n".join(lines)

    # --- trying the dialogs ----------------------------------------------------------------------------

    def _try(self, sdk, body):
        """Put a question to the person on a thread of ours, so the request does not wait for the answer."""
        title, schema = body.get("title"), body.get("schema")
        if not isinstance(title, str) or not title.strip() or (schema is not None and not isinstance(schema, dict)):
            raise Refused(400, 'send {"title": "...", "body"?: "...", "schema"?: {...}, "approve"?: true}', "invalid_argument")
        try:
            sdk.threading.start("_put", {"title": title, "body": str(body.get("body") or ""), "schema": schema,
                                         "approve": body.get("approve") is True})
        except sdk.Failed as exc:
            if exc.code != "too_many":
                raise
            raise Refused(503, "too many questions are waiting; answer one first", "busy") from None
        return {"asked": True}

    def _put(self, sdk, title, body, schema, approve):
        try:
            answer = sdk.dialog.approve(title) if approve else sdk.dialog.ask(title, body, schema)
        except sdk.Failed as exc:
            sdk.log.info(f"http: the question {title!r} could not be asked: {exc}")
            return
        shown = "(a secret)" if _has_secret(schema or {}) and answer is not None else repr(answer)
        sdk.log.info(f"http: the question {title!r} was answered {shown}")

    # --- the event stream -------------------------------------------------------------------------------

    def _open(self, sdk, request):
        """Leave this request's reply open as the event stream; the first frames (as bytes) are what it missed, or a
        snapshot. Registered and built under the lock _emit holds, so no event falls between the two."""
        # The header first: EventSource sends it on its own reconnects, newer than the ?after= it was opened with.
        after = request["headers"].get("last-event-id", "") or parse_qs(request["query"]).get("after", [""])[0]
        series, _, n = after.partition(".")
        with self._streams:
            self._subs[request["id"]] = {"q": [], "busy": False, "since": time.monotonic(),
                                         "agent": request["headers"].get("user-agent", ""),
                                         "host": request["headers"].get("host", "")}
            oldest = self._ring[0][0] if self._ring else self._seq + 1
            if series == self._series and n.isdigit() and oldest - 1 <= int(n) <= self._seq:
                first = [frame for seq, frame in self._ring if seq > int(n)]
            else:
                snapshot = self._snapshot()
                first = [_frame(snapshot.pop("id"), snapshot)]
        hello = f"data: {json.dumps({'type': 'hello', 'connection': request['id'], 'web': self._web, 'live': True})}\n\n"
        return (": connected\n\n" + hello + "".join(first)).encode("utf-8")

    def _snapshot(self):
        """What is open now, as of the last event's id: a stream's first event, or a tab's start (GET /api/snapshot).
        The caller holds _streams, so no event is numbered meanwhile."""
        with self._lock:
            dialogs = [entry["dialog"] for entry in self._dialogs.values()]
        return {"type": "snapshot", "dialogs": dialogs, "id": f"{self._series}.{self._seq}"}

    def _emit(self, sdk, item):
        """Number an event, keep it for devices that reconnect, and send it to every stream; those gone are forgotten."""
        with self._streams:
            self._seq += 1
            frame = _frame(f"{self._series}.{self._seq}", item)
            self._ring.append((self._seq, frame))
            for conn in self._subs:
                self._queue(conn, frame)
            conns = list(self._subs)
        self._drain(sdk, conns)

    def _beat(self, sdk):
        """A keep-alive to every stream, which is how one whose client has gone is noticed; and the pages' streams
        nobody has claimed back are closed."""
        with self._streams:
            for conn in self._subs:
                self._queue(conn, ": still here\n\n")
            conns = list(self._subs)
        self._drain(sdk, conns)
        self._sweep()

    def _queue(self, conn, frame):
        """Put a frame in line for a connection. The caller holds _streams, and calls _drain once it lets it go: the
        order frames are queued in, under the lock, is the order each connection receives them."""
        out = self._subs.get(conn)
        if out is not None:
            out["q"].append(frame)

    def _drain(self, sdk, conns):
        """Send these connections what waits for them, outside the lock. One thread sends to a connection at a time
        (another that finds it busy leaves its frames to that one), so a client that stops reading (a phone asleep:
        the kernel waits up to 30 s on it) holds up only the thread sending to it, never every device. A connection
        found gone is dropped, and its pages' streams wait for it to be claimed (_lost)."""
        gone = []
        for conn in conns:
            while True:
                with self._streams:
                    out = self._subs.get(conn)
                    if not out or out["busy"] or not out["q"]:
                        break
                    out["busy"], data = True, "".join(out["q"])
                    out["q"].clear()
                sent = sdk.net.push(conn, data)
                with self._streams:
                    out["busy"] = False
                    if not sent:
                        self._subs.pop(conn, None)
                        gone.append(conn)
                        break
        self._lost(gone)

    # --- the kernel's dialogs, and notices ----------------------------------------------------------

    @capability("http", kind="dialog")
    def ask(self, sdk, dialog):
        """Put a question from the kernel (an approval, a plugin's question) on every stream, and wait for POST /dialogs/<id>."""
        if dialog.get("kind") == "cancel":
            with self._lock:
                entry = self._dialogs.pop(dialog.get("id"), None)
            if entry:
                entry["done"].set()
                self._emit(sdk, {"type": "dialog_closed", "id": dialog.get("id")})
            return None
        with self._streams:
            connected = bool(self._subs)
        if not connected:                                 # nobody is connected: leave it to the other front ends
            raise sdk.Failed("no browser is connected", "unavailable")
        entry = {"dialog": dialog, "done": Event(), "answer": None}
        with self._lock:
            self._dialogs[dialog["id"]] = entry
        self._emit(sdk, {"type": "dialog", "dialog": dialog})
        entry["done"].wait()
        if entry.get("gone"):
            raise sdk.Failed("the HTTP front end stopped before it was answered", "unavailable")
        return entry["answer"]                            # None: the person closed it

    def _answer(self, sdk, id, body):
        with self._lock:
            entry = self._dialogs.get(id)
            dialog, answer = (entry or {}).get("dialog"), body.get("answer")
            if entry is None:
                raise Refused(404, "that question is not open (any more); GET /api/dialogs lists the open ones", "not_found")
            if body.get("dismiss") is True:                # the X: declined
                answer = None
            elif "answer" not in body:
                raise Refused(400, 'send {"answer": ...}, or {"dismiss": true} for the X', "invalid_argument")
            elif sdk.dialog.check(dialog, answer):        # the kernel's own check: what fits, it takes
                raise Refused(400, f"that answer does not fit: {sdk.dialog.check(dialog, answer)}", "invalid_argument")
            del self._dialogs[id]
            entry["answer"] = answer
        entry["done"].set()
        self._emit(sdk, {"type": "dialog_closed", "id": id})
        return {"answered": body.get("dismiss") is not True}

    # --- its own pages: diagnostic, settings -------------------------------------------------------------

    @capability("http", kind="page")
    def ping(self, sdk, text: str = "") -> dict:
        """For the diagnostic page: the text back, and when, so a page sees a call reach Python and return."""
        return {"echo": str(text)[:200], "time": time.strftime("%H:%M:%S")}


    @capability("http", kind="page")
    def picture(self, sdk, offset: int = 0, length: int = 0) -> dict:
        """For the diagnostic page: the logo's bytes, a window at a time, so a page sees sb.url bring an image."""
        path = f"{sdk.paths.get('self')}/web/icon.png"
        return {"type": "image/png", "size": sdk.fs.stat(path)["size"], "data": sdk.fs.read_bytes(path, offset, length)}

    @capability("http", kind="page")
    def count(self, sdk, to: int = 5):
        """For the diagnostic page: 1 to 'to' (at most 20), one every 0.3 s, so a page sees a stream arrive in pieces."""
        for i in range(1, min(int(to), 20) + 1):
            time.sleep(0.3)
            yield {"n": i, "time": time.strftime("%H:%M:%S")}

    @capability("http", kind="page")
    def try_question(self, sdk, title: str, body: str = "", schema=None, approve: bool = False) -> dict:
        """For the diagnostic page: put a sample question to the person, so every kind of dialog can be tried, and
        wait for the answer: {answer}, None if it was dismissed, and a secret's only as "(a secret)"."""
        if not isinstance(title, str) or not title.strip() or (schema is not None and not isinstance(schema, dict)):
            raise sdk.Failed("give a title, and maybe a body and a schema", "invalid_argument")
        answer = sdk.dialog.approve(title) if approve is True else sdk.dialog.ask(title, str(body or ""), schema)
        secret = _has_secret(schema or {}) and answer is not None
        return {"answer": "(a secret)" if secret else answer}

    @capability("http", kind="page")
    def all_settings(self, sdk) -> list:
        """Every plugin's settings, in the order declared: [{plugin, description, running, settings: [{name, schema,
        value, set}]}]. A secret's value is never sent: 'set' says whether it has one."""
        found = []
        for p in sorted(sdk.plugins.list(), key=lambda p: p["name"]):
            try:
                declared = (sdk.plugins.describe(p["name"]).get("settings") or {}).get("properties") or {}
            except sdk.Failed:                            # gone since it was listed, or unreadable
                continue
            if declared:
                found.append({"plugin": p["name"], "description": p.get("description") or "",
                              "running": p["state"] == "active",
                              "settings": [self._setting(sdk, p["name"], name, spec) for name, spec in declared.items()]})
        return found

    @capability("http", kind="page")
    def change_setting(self, sdk, plugin: str, name: str, value=None) -> dict:
        """Store one setting (another plugin's asks the person first, as any config.write does); the setting as it
        now reads."""
        if not isinstance(plugin, str) or not isinstance(name, str):
            raise sdk.Failed("name the plugin and the setting", "invalid_argument")
        declared = (sdk.plugins.describe(plugin).get("settings") or {}).get("properties") or {}
        if name not in declared:
            raise sdk.Failed(f"{plugin} has no setting '{name}'", "not_found")
        sdk.config.write(f"{plugin}.{name}", value)
        return self._setting(sdk, plugin, name, declared[name])

    # change_setting and take_back write as http, so http's own settings would be free to whoever calls them, and a
    # standing "always deny" could be taken back unseen. They are the person's, on a page: model code that calls
    # them (a script, the agent's browser) is refused, and config.write is the way that asks.

    @policy("http.change_setting")
    def change_setting_policy(self, sdk, request):
        return _persons_only(sdk, request, "change a setting")

    @policy("http.take_back")
    def take_back_policy(self, sdk, request):
        return _persons_only(sdk, request, "take back a standing answer")

    @capability("http", kind="page")
    def permissions(self, sdk) -> list:
        """The person's standing answers, for the page /http/permissions: [{key, entry, allow, label}], where label is
        for people: the method's own ("reach a website", "call a tool on an MCP server"), else its name."""
        table = sdk.config.read("kernel.standing") or {}
        out = []
        for key in sorted(table if isinstance(table, dict) else {}):
            held = table[key] if isinstance(table[key], dict) else {}
            label = _label(sdk, key)
            for kind in ("allow", "deny"):
                for entry in held.get(kind) or []:
                    out.append({"key": key, "entry": str(entry), "allow": kind == "allow", "label": label})
        return out

    @capability("http", kind="page")
    def take_back(self, sdk, key: str, entry: str) -> bool:
        """Take back one standing answer, so it is asked again; the kernel asks the person first, as it does for the
        terminal's /permissions remove. True if it was there."""
        return sdk.approvals.forget(key, entry)

    @capability("http", kind="page")
    def pre_approvals(self, sdk) -> dict:
        """For the page /http/permissions: what plugins and scripts ask to be always allowed ahead of time (their
        pre_approve) that is not yet, {"asked": [{who, what, calls, lines}]}."""
        table = sdk.config.read("kernel.standing") or {}
        asked = []
        for entry in sdk.plugins.list():
            calls = _unapproved(table, (sdk.plugins.describe(entry["name"]) or {}).get("pre_approve") or {})
            if calls:
                asked.append({"who": entry["name"], "what": "plugin", "calls": calls})
        for script in sdk.scripts.list():
            if script.get("unapproved"):
                asked.append({"who": script["name"], "what": "script", "calls": script["unapproved"]})
        for one in asked:
            one["lines"] = [{"label": _label(sdk, key), "entries": entries} for key, entries in one["calls"].items()]
        return {"asked": asked}

    @capability("http", kind="page")
    def pre_approve(self, sdk, calls: dict, asked_for: str = "") -> dict:
        """Always allow these calls: {key: [entries]}, a plugin's or script's pre_approve or one typed in. The kernel
        asks the person first, and only they may answer. What was added."""
        return sdk.approvals.pre_approve(calls, asked_for=asked_for)

    @staticmethod
    def _setting(sdk, plugin, name, spec):
        try:
            value = sdk.config.read(f"{plugin}.{name}")
        except sdk.Failed:
            value = spec.get("default")
        if spec.get("writeOnly"):                         # our own reads in the clear: it never leaves here
            return {"name": name, "schema": spec, "value": None, "set": bool(value)}
        return {"name": name, "schema": spec, "value": value, "set": value != spec.get("default")}

    @capability("http", kind="frontend", display_name="HTTP", supports_streams=True)
    def show(self, sdk, event):
        """A notice for the person (a turn that ended unseen, say): to every device, as an event of the type "notice".
        Its text may link with markdown, "[agent.api_key](/settings?key=agent.api_key)" (docs/HTTP.md section 10)."""
        self._emit(sdk, {**(event if isinstance(event, dict) else {"text": str(event)}), "type": "notice"})
        return None


def _has_secret(schema):
    """Whether any part of a question is writeOnly: all of it, or a field or the items within."""
    parts = [schema.get("items"), schema.get("additionalProperties"), *(schema.get("properties") or {}).values()]
    return schema.get("writeOnly") is True or any(_has_secret(p) for p in parts if isinstance(p, dict))


def _bytes_of(name, got, args):
    """(bytes, content type, total size or None, name to save as or "") from what a member gave sb.url: bytes, text,
    or {data, type, size, save_as}. With no type, one is guessed from an argument "name" or "path". save_as makes it
    a download of that name rather than something the browser shows."""
    kind, size, save_as = "", None, ""
    if isinstance(got, dict):
        kind, size, save_as, got = str(got.get("type") or ""), got.get("size"), str(got.get("save_as") or ""), got.get("data")
    if isinstance(got, str):
        got, kind = got.encode("utf-8"), kind or "text/plain; charset=utf-8"
    if not isinstance(got, (bytes, bytearray)):
        raise Refused(400, f"{name} should return bytes, or {{'data': bytes, 'type': ..., 'size': ...}}, for sb.url",
                      "invalid_argument")
    named = str(args.get("name") or args.get("path") or "")
    kind = kind or mimetypes.guess_type(named)[0] or "application/octet-stream"
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        size = None
    return bytes(got), kind, size, save_as


STANDING_WORDS = {"code": "run code that uses", "pip": "install Python packages"}   # keys that are not methods


def _unapproved(table, calls):
    """Of a pre_approve, what the person has answered neither "always allow" nor "always deny" to (as the kernel
    judges it: by exact entry)."""
    out = {}
    for key, entries in calls.items():
        held = (table.get(key) or {}) if isinstance(table, dict) else {}
        answered = (held.get("allow") or []) + (held.get("deny") or [])
        if "*" not in answered and (rest := [e for e in entries if e not in answered]):
            out[key] = rest
    return out


def _label(sdk, key):
    """What a standing answer's key is about, for the person: the method's label, else its name."""
    if key in STANDING_WORDS:
        return STANDING_WORDS[key]
    try:
        found = sdk.info.describe(key)
    except sdk.Failed:                                    # a plugin that is not running now
        return key
    return next((m["label"] for m in found if m["name"] == key and m.get("label")), key)


def _browser(agent):
    """A browser named for a person from its User-Agent: "Safari on iPhone", "Edge on Windows"."""
    system = next((name for mark, name in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                                           ("Windows", "Windows"), ("Macintosh", "a Mac"), ("Linux", "Linux"))
                   if mark in agent), "")
    browser = next((name for mark, name in (("Edg", "Edge"), ("Firefox", "Firefox"), ("FxiOS", "Firefox"),
                                            ("CriOS", "Chrome"), ("Chrome", "Chrome"), ("Safari", "Safari"))
                    if mark in agent), "A browser")
    return f"{browser} on {system}" if system else browser


def _since(seconds):
    """How long ago, for a person: "for 12 min"."""
    minutes = int(seconds // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"for {minutes} min"
    return f"for {minutes // 60} h {minutes % 60} min" if minutes < 1440 else f"for {minutes // 1440} days"


def _frame(id, item):
    """One server-sent event, with its id, so a client that reconnects is sent what it missed."""
    return f"id: {id}\ndata: {json.dumps(item)}\n\n"


def _persons_only(sdk, request, what):
    """None for the person on one of http's pages; never for anyone else."""
    caller = request["caller"]
    if caller["name"] == "http" and caller.get("tree") == "bundled" and not (request.get("context") or {}).get("agent_browser"):
        return None
    return sdk.never(f"only the person, on the Settings or Permissions page, may {what} here; a script uses config.write, "
                     "which asks them")
