# The Second Brain SDK

*How to write plugins and scripts for Second Brain. Read this before writing
one; then copy `docs/templates/plugin.py` or `docs/templates/script.py`.*

## The model, in one paragraph

Your code cannot act on the world directly. It **asks**: every file it
reads, every request it sends, every command it runs is a call on `sdk`,
and the kernel (Second Brain's kernel) decides whether to allow it, does the
work, and hands back the answer — or raises. Everything else — arithmetic,
text handling, your own logic, the pure standard library — runs normally and
costs nothing. Calls on `sdk` are ordinary blocking function calls: no
async, no callbacks.

## What to write

| you need                                            | write                     | where                                                        |
| --------------------------------------------------- | ------------------------- | ------------------------------------------------------------ |
| a capability other plugins (and the agent) can call | a **plugin**        | `<workspace>/plugins/<name>.py`                            |
| a plugin with helper files                          | a plugin **folder** | `<workspace>/plugins/<name>/plugin.py` + helpers beside it |
| a one-off or reusable routine                       | a **script**        | `<workspace>/scripts/<name>.py`                            |
| a script with helper files                          | a script **folder** | `<workspace>/scripts/<name>/main.py` + helpers beside it   |

`sdk.paths.get("plugins")` and `sdk.paths.get("scripts")` tell you the
folders.

### A script

```python
def main(sdk, path):
    """Count the lines and words in a file."""
    text = sdk.fs.read(path)
    return {"lines": len(text.splitlines()), "words": len(text.split())}
```

Any module-level function whose first parameter is `sdk` can be an entry;
`main` is the default. Run it with `sdk.scripts.run("count.py", path="notes.md")`
— keyword arguments go to the function, and what comes back is
`{"value": its return value, "printed": what it printed}`.
Every script runs in a fresh process. Prefer a script to a shell command:
everything a script does is an SDK call the kernel can judge one by one.

A script that needs helpers is a folder, like a plugin: `scripts/count/main.py`
is the entry, and the other `.py` files in the folder are imported as
`from .helper import words`. A single file imports no siblings. Run a folder
script by its name: `sdk.scripts.run("count", path="notes.md")` (also
`"count/"` or `"count/main.py"`).

A script also imports the scripts beside it, as plain Python:
`from scripts.browser import find` (or `import scripts.browser`) loads
`scripts/browser.py` into the same process, and `from scripts.count.words
import split` reaches a helper of a folder script. `from scripts.count import
main` gives a folder script's `main.py`, so call it as `main.main(sdk)`. The kernel reads, hashes and
validates every script it imports, as if it were the importer's own file, so
an edit to one is picked up by every script that imports it. This is how scripts
build on each other: write a small step once, as a function taking `sdk`, and
import it wherever it is needed. A script reaches only the scripts in its own
folder, and a plugin can't import scripts (it runs one with `sdk.scripts.run`).

A run may take 60 seconds and 4096 MB of memory. A script that needs something
else says so at module level, as plain numbers:

```python
timeout = 300        # seconds one run may take (at most 3600)
memory_mb = 512      # its memory ceiling (64 to 16384)
```

A script that will run with nobody there (scheduled) may also say which
standing answers it relies on, so the person can allow them ahead of time,
once (docs/POLICY.md §4). Optional: without it, each call asks as it happens.

```python
pre_approve = {"mcp.mcp_call": ["gmail/get_thread", "gmail/create_draft"]}   # methods it calls; never "*"
```

### A plugin

```python
from kernel import Plugin, capability, observe


class Notes(Plugin):
    name = "notes"                       # lowercase letters, digits, _
    description = "Search the user's notes."
    requires = []                        # capabilities this can't run without, e.g. ["db"]
    pip = []                             # pip packages it needs, e.g. ["rapidfuzz>=3"]
    settings = {                         # each a schema (see "Settings and secrets") with a "default"
        "folder": {"type": "string", "format": "folder", "default": "", "description": "Where the notes live."},
    }
    # optional, shown with their defaults:
    # subprocess = False                 # True: always its own process, even if it ships with the app
    # timeout = 300                      # seconds one call into it may run (at most 3600); on_load gets 60, or this
    #                                      if declared and longer (up to 600);
    #                                      a call over it fails "timeout", and the plugin is stopped only if it runs on 2 s more
    # memory_mb = 4096                   # its memory ceiling in its own process (64 to 16384)
    # storage = False                    # True: a folder of its own, sdk.paths.get("storage"), made at install
    #                                      and deleted with everything in it at uninstall
    # pre_approve = {}                   # the standing answers its work relies on, to allow ahead of time:
    #                                      {"net.http": ["mail.example.com"]} (methods it calls; never "*").
    #                                      Granted only by the person (docs/POLICY.md §4)

    def on_load(self, sdk):              # optional: runs when everything in requires is available
        sdk.log.info("notes ready")

    def on_unload(self, sdk):            # optional: release threads or sockets you started
        pass

    @observe("settings")                 # optional: hear about something after the fact ("Observing")
    def heard(self, sdk, event):         # here, a setting changed from outside (/config, another plugin)
        pass                             # self.settings already holds event["value"]

    @capability("notes")                 # provides notes.search
    def search(self, sdk, query: str, limit: int = 10) -> list:
        """Find notes mentioning the query."""
        hits = sdk.fs.search(query, path=self.settings["folder"] or ".", mode="files", limit=limit)
        return hits["results"]
```

- **`@capability("notes")`** puts the method into the capability `notes`;
  other plugins call it as `sdk.notes.search("tax", limit=5)`. One plugin may
  provide several capabilities. The capability name is not the plugin name.
  Mark methods on the plugin class itself: a `@capability` on a mixin or
  other base class is ignored without a word.
- **`label="search the notes"`** (optional, on `@capability`) says what the
  method does in a few plain words. The user sees it in approval questions
  instead of `notes.search` ("'agent' wants to search the notes: …"), and
  approval modes and front ends receive it too. One line, at most 80
  characters.
- **`kind="tool"`** (optional, on `@capability`) says what the method is
  for, so whoever cares about tools can find and call it. See "Kinds".
- Every method that may use the SDK receives it as its **`sdk`** argument:
  hooks are `(self, sdk)`, provided methods `(self, sdk, ...)`. There is no
  `self.sdk`. Hand it to helper functions as an argument: `save(sdk, row)`.
- **`self.settings`** holds this plugin's settings: declared defaults, with
  any value the user stored on top. It is kept current: when a setting is
  written with `sdk.config.write` (by you, the person or another plugin),
  `self.settings` has the new value at once, without a reload.
- Declarations are plain literals (the kernel reads them without running your
  code). Don't write `provides` or `grants` — the kernel works them out.
- Arguments and return values cross between processes as JSON: text,
  numbers, booleans, None, lists, dicts with text keys, and bytes. Return a
  file **path** for anything big.

### A folder plugin

```
plugins/notes/
  plugin.py          the entry: the Plugin class
  search.py          from .search import rank
  parse/split.py     from .parse.split import words
```

Relative imports reach the plugin's own files and nothing else. Anything
shared between plugins should be a capability, not a shared file.

## Using the SDK

```python
text = sdk.fs.read("notes/today.md")      # returns the value
sdk.fs.write("out/report.md", text)        # or just does it
sdk.notes.search("tax")                    # another plugin's capability, the same way
```

**A call returns its value or raises.** Two exceptions, both on `sdk`:

- `sdk.Failed` — it could not be done: `exc.error` is the message,
  `exc.code` a short reason (`not_found`, `invalid_argument`, `too_large`,
  `timeout`, `unavailable`, `cancelled`…), `exc.retryable` whether trying
  again later could work. Every code is in "Error codes", below.
- `sdk.Denied` — it may not be done: the person, a standing answer, the
  approval mode or the kernel's own rules said no. It is a kind of
  `Failed`, so `except sdk.Failed` catches both; catch `Denied` first to
  tell them apart. Never retry a `Denied`.

Catch a failure only when you can do something about it. **Optional
capabilities** are just try/except — if nothing provides `charts` right now,
the call raises `Failed` with code `unavailable`:

```python
try:
    chart = sdk.charts.draw(rows=rows)
except sdk.Failed:
    chart = ""
```

### Error codes

Every code the kernel raises, and nothing else, is in this table; a test
holds the kernel to it (tests/kernel/test_error_codes.py). **As** is the exception
it comes as. **Retry** is the `exc.retryable` it carries: yes, no, or
depending on the case (the row says when).

| code                 | as     | retry   | what it means                                                                                                                                                                          |
| -------------------- | ------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bad_response`     | Failed | no      | a server's reply could not be read: not the JSON asked for, corrupt, or redirected in a loop                                                                                           |
| `box_exited`       | Failed | no      | the plugin's process ended while the call was in it                                                                                                                                    |
| `busy`             | Failed | yes     | the plugin cannot take the call now: it is running as many as it may (128), has too many waiting, or is out of threads; or an install or uninstall cannot run while its plugin is busy |
| `cancelled`        | Failed | no      | the work was stopped: /stop, a cancelled thread, or the plugin stopping                                                                                                                |
| `changed`          | Failed | no      | a plugin's file changed after the kernel read it                                                                                                                                       |
| `closed`           | Denied | no      | a member of a closed kind, which only the kind's definer may list or call                                                                                                              |
| `conflict`         | Failed | no      | the name is taken: a capability, a kind, an approval mode or a running plugin; or what an update would do changed while the person was asked                                                                                                          |
| `denied`           | Denied | no      | a `Denied` raised without a code (the kernel always gives one)                                                                                                                       |
| `ended`            | Failed | no      | the terminal's input has ended, or Second Brain is stopping                                                                                                                            |
| `error`            | Failed | no      | an exception that was not a `Failed`: a bug, in a plugin or the kernel; the message names the exception                                                                              |
| `exists`           | Failed | no      | the path is already there                                                                                                                                                              |
| `failed`           | Failed | no      | a `Failed` raised without a code (the kernel always gives one)                                                                                                                       |
| `in_use`           | Failed | yes     | an earlier read, of the stream or at the terminal, is still under way                                                                                                                  |
| `invalid`          | Failed | no      | a plugin or script refused as written: by the validator, its manifest, the kind it claims, or because it must run in a process                                                         |
| `invalid_argument` | Failed | no      | an argument is missing, of the wrong type, or out of range; the message says which                                                                                                     |
| `io_error`         | Failed | depends | the operating system failed a file, pipe or socket operation; yes when the cause passes (a busy or locked file)                                                                        |
| `lockdown`         | Denied | no      | it needs approval, and your lockdown mode refuses without asking                                                                                                                       |
| `mismatch`         | Failed | no      | a plugin's code does not match what the kernel read of it (its class, methods or policies)                                                                                             |
| `never`            | Denied | no      | the policy never allows this call                                                                                                                                                      |
| `not_crossable`    | Failed | no      | a value cannot cross between plugins as JSON                                                                                                                                           |
| `not_found`        | Failed | no      | what was named is not there: a file, plugin, setting, kind, timer, thread or process                                                                                                   |
| `pip_failed`       | Failed | no      | installing the plugin's pip packages failed                                                                                                                                            |
| `protected`        | Denied | no      | reading or copying one of Second Brain's own files: settings.json, which holds the secrets, and its other records (changing one is `never`)                                          |
| `read_only`        | Denied | no      | a policy may only read, and this call would do more                                                                                                                                    |
| `refused`          | Denied | no      | you said no, a standing "always deny" covers it, or the approval mode refused it                                                                                                       |
| `timeout`          | Failed | depends | the call, command or request ran over its time limit; yes for a request that got no reply, or a call given up on and left running                                                      |
| `too_deep`         | Failed | no      | plugins calling plugins more than 16 deep                                                                                                                                              |
| `too_large`        | Failed | no      | a file, body, message or value is over its size limit                                                                                                                                  |
| `too_many`         | Failed | depends | the plugin holds as many as it may: threads (32; yes, they end by themselves), timers (32), ports (4), handles and streams (1,000)                                                     |
| `unattended`       | Denied | no      | it needs the person, and nobody can answer: the kernel's own work, work marked unattended (`sdk.scope(unattended=True)`), or nobody there                                            |
| `unavailable`      | Failed | depends | the method or plugin is not there now: not loaded, stopped or not provided; yes when it is coming back (a port in use)                                                                 |
| `undeclared`       | Denied | no      | the caller's code does not show this call written out as `sdk.<capability>.<method>(...)`                                                                                            |
| `unknown_handle`   | Failed | no      | the handle is unknown or expired: its owner stopped, or it was never given to you                                                                                                      |
| `unreachable`      | Failed | yes     | the server could not be reached                                                                                                                                                        |
| `unsupported`      | Failed | no      | the server sent something the kernel cannot handle                                                                                                                                     |

`failed` and `error` are not the same: `failed` is a plugin that raised
`Failed` and gave no reason, `error` one that crashed.

Your own plugin may raise any code. Reuse one of these where it fits, so
that callers can branch on it, and give `retryable=True` only when the same
call could work later. A kind may name the codes its members raise: the
model backends (the kind `llm_backend`) raise `auth`, `rate_limited`,
`context_limit`, `bad_request`, `unreachable`, `timeout` or `unavailable`.

List a capability in `requires` only if the plugin can't work at all
without it; the kernel then loads the plugin only once it is available.

**Write every call out** as `sdk.<capability>.<method>(...)`. The kernel reads your code
to learn which calls it makes, and that list is what approval covers; a call it
can't see is refused. So don't store `sdk` or parts of it in variables, and
don't build method names at run time.

**Another computer.** `sdk.node("Windows")` is the same SDK on another Second
Brain of the person's: `sdk.node("Windows").fs.read("notes.md")` reads the file
there. It is the one part of `sdk` you may keep in a variable (`win =
sdk.node("Windows")`), since the kernel records every call on it as
`network.call`, and the other computer judges what is called there. Read
docs/NETWORK.md before you use it.

## Who called, and for what

Every call carries two facts the kernel keeps for you, so you never pass them
by hand.

```python
sdk.caller       # "agent": the plugin that called the method now running
sdk.context      # {"conversation": "c12", "turn": 12}: the tags on this call, a copy
```

`sdk.caller` is the kernel's word, not the caller's: a plugin cannot pretend
to be another. When the call came straight from the root of the chain it is
the root's word — `"user"`, `"plugin"` (a timer's tick: work nobody started) or
`"kernel"` (as in `on_load`). In a script it is the plugin that ran it.

**Tags** say what work a call belongs to. Whoever starts the work sets them
for a block, and every call made inside the block carries them, as do the
calls *those* calls make, all the way down:

```python
from kernel import Plugin, capability


class Assistant(Plugin):
    name = "assistant"

    @capability("assistant")
    def turn(self, sdk, conversation: str, text: str) -> str:
        """Run one turn of a conversation."""
        with sdk.scope(conversation=conversation):
            return sdk.notes.add(text=text)          # notes sees {"conversation": ...}


class Notes(Plugin):
    name = "notes"

    def on_load(self, sdk):
        self.rows = []

    @capability("notes")
    def add(self, sdk, text: str) -> str:
        """Keep a note for the conversation this call belongs to."""
        self.rows.append({"by": sdk.caller, "conversation": sdk.context.get("conversation"), "text": text})
        return f"noted for {sdk.context.get('conversation')}"
```

(Two plugins, shown together; each goes in its own file.)

The rules keep tags small and honest:

- Tags last for the `with` block. When it ends they are gone; nothing is left
  behind on the plugin, on another thread, or on a later call.
- A scope may add a tag or shadow one for what is beneath it. It cannot
  remove a tag set above it.
- A key is a plain name; a value is a string, a number, a boolean or None.
  At most 16 tags on a chain, 1024 bytes as JSON. Anything bigger belongs in
  a database row the tag points at.
- Tags ride every kind of call: `sdk.kinds.call`, `sdk.scripts.run`, the SDK
  calls a stream's generator makes, and a thread started with
  `sdk.threading` (it keeps its starter's). A timer's tick starts with none.
- The kernel reads one tag, `unattended` (below), and no other. It does not
  know what a conversation is.

**Unattended work.** Work nobody is there for (a scheduled job, a task in the
background) says so with one tag, `True` or `False`:

```python
with sdk.scope(unattended=True):
    sdk.agent.wake(task)            # the turns it starts, and all they call, are unattended
```

The person's approval mode still answers each request, as it would for them:
yolo allows, lockdown refuses, a plugin's mode (auto) judges. But nothing
reaches the person: what the mode would put to them is refused (`sdk.Denied`,
code `unattended`), and so is `sdk.dialog.ask`. What is free stays free, and
the person's "Always allow" still runs. Once set it stays set beneath: a later
`scope(unattended=False)` does not put the person back. Marking work
unattended only ever takes the person away, so any plugin may.

A `@policy` method and an approval mode get the tags as data:
`request["context"]` and `question["context"]`.

## The built-in calls (syscalls)

Relative paths are in the agent workspace.

### Files — `sdk.fs`

```python
sdk.fs.read(path) -> str                     # UTF-8, undecodable bytes replaced; up to 10 MB
sdk.fs.read_bytes(path, offset=0, length=0) -> bytes   # anything not text; windows for big files
sdk.fs.write(path, data, mode="overwrite") -> {path, bytes}   # text or bytes; or mode="append"; makes missing folders
sdk.fs.stat(path) -> {path, name, is_file, is_dir, is_symlink, size, mtime (ns)}   # raises not_found
sdk.fs.exists(path) -> bool
sdk.fs.list(path=".", glob="*", recursive=False, files_only=False, details=False,
            sort="name", limit=1000) -> {root, entries, truncated, scan_truncated}
sdk.fs.search(pattern, path=".", glob="", regex=False, mode="content",
              case_insensitive=False, multiline=False, context_lines=0, limit=100)
             -> {root, mode, results, truncated, scan_truncated, skipped_binary, skipped_large}
sdk.fs.move(src, dst, copy=False) -> {src, dst}   # to exactly dst; replaces a file there, refuses a folder
sdk.fs.delete(path) -> {path}                # a file, or a folder and everything in it; a link, not its target
sdk.fs.mkdir(path, exist_ok=True) -> {path}  # only for a folder that must exist while empty
sdk.fs.temp(directory=False, suffix="") -> str   # a fresh scratch file or folder, always allowed
```

Symlinks are followed: a path is judged and acted on where it really leads.
`glob` filters file paths, `pattern` is the text to find. Globs: `*.py` is top level only, `**/*.py` any depth. Recursive walks skip
`.git`, `node_modules` and similar, and never follow links. Search modes:
`content` gives `"rel:line: text"` hits, `files` gives paths, `count` gives
`[path, n]`; newest files first.

### The network — `sdk.net`

```python
sdk.net.http(url, method="GET", headers=None, body=None, params=None, json=None,
             parse=None, to_file=None, max_bytes=None, stream=False, timeout=None)
    -> {status, body, headers, truncated}
```

An HTTP error status (404, 429…) is an answer, not a failure — check
`status`. Only "no reply at all" raises (`timeout`, `unreachable`; both
retryable). `json=` sends a JSON body; `parse="json"` decodes the reply
into `body`. Redirects come back as answers (`headers["location"]`): call
again to follow one. **Downloads**: `to_file=path` streams the reply to disk
(any size up to the user's limit) and answers `{status, path, bytes, content_type, final_url, ...}`; redirects within the same host are followed.
Credentials: put your own secret setting's value in a header, the query or
the body. `headers` may not set Host, Content-Length or Transfer-Encoding.
A request says `User-Agent: SecondBrain/1.0` unless `headers` names
another (Cloudflare refuses Python's own).

**Waiting**: `timeout=` is the seconds to wait for the reply, and between
reads: 30 unless you say, at most 600. **Streaming**: `stream=True` answers a
stream instead of a dict. Its first item is `{status, headers}`; then each
line of the body arrives as text, with its newline, the moment the server
sends it (the last line may lack one). That suits server-sent events, NDJSON
and a model's tokens:

```python
def main(sdk, url):
    """Print a model's tokens as they come."""
    for item in sdk.net.http(url, stream=True, timeout=120):
        if isinstance(item, dict):            # the first item: {"status": 200, "headers": {...}}
            if item["status"] != 200:
                return item["status"]
        elif item.startswith("data:"):        # then each line, as it arrives
            sdk.log.info(item[5:].strip())
    return "done"
```

The request is sent when the first item is asked for. An error status streams
too: a 404's body comes as lines. Breaking out of the loop closes the
connection. `parse=` and `to_file=` cannot be combined with `stream=True`
(`invalid_argument`). A line over 1 MB ends the stream with `Failed`, code
`too_large`. The body as a whole has no limit, so a long model reply or a feed
left open runs as long as it lasts; pass `max_bytes` to end it with
`too_large` past that many bytes.

### Live connections — `sdk.net.websocket`

```python
sdk.net.websocket(url, headers=None, timeout=None)   # a stream: {id, status, headers}, then each message
sdk.net.send(id, message) -> bool                     # send on it, from any thread; False once it is over
```

A WebSocket keeps one connection open both ways: a chat service's live
feed, a home hub's events, a browser's DevTools, a voice model. `url` is
`ws://` or `wss://`. The connection is made when the first item is asked
for, and the stream's first item says how it went: `{"id", "status": 101,
"headers"}` when it is open. Then each message arrives as the server sends
it, text as `str` and binary as `bytes`. When the server closes the
connection, the last item is `{"closed": code, "reason": text}` (code 1000
is a normal close) and the stream ends. A connection that drops without a
close raises `unreachable`, so a stream that was cut never looks finished.

```python
from json import dumps, loads
from kernel import Plugin, capability


class Feed(Plugin):
    name = "feed"
    settings = {"secret_token": {"type": "string", "default": "", "description": "The service's API token."}}

    @capability("feed")
    def follow(self, sdk, channel: str):
        """Yield a channel's messages as they arrive."""
        for item in sdk.net.websocket("wss://chat.example.com/live",
                                      headers={"Authorization": "Bearer " + self.settings["secret_token"]}):
            if isinstance(item, (str, bytes)):
                yield loads(item)
            elif item.get("status") == 101:                 # the first item: open, so subscribe
                sdk.net.send(item["id"], dumps({"subscribe": channel}))
            elif "status" in item:                          # refused: 401 says the token is wrong
                sdk.log.warning(f"the feed answered {item['status']}")
```

- **An answer other than 101** (a 401 for a wrong token, a 404) is an
  answer, as with `net.http`: the first item is `{"status", "headers"}`, with
  no `id`, and the stream ends there.
- **Sending.** `send(id, message)` sends text as a text message and bytes as
  binary. Any thread of yours may send while another reads, as a sender
  started with `sdk.threading.start` does, and two sends never mix. Only the
  plugin that opened the connection may send on it. `send` answers False
  once the connection is over, or for an id that is not yours.
- **Keep reading.** Pings are answered as they are read, so a connection
  nobody reads stops answering them, and a server may then close it.
  Messages wait in the connection meanwhile, not in memory.
- **Closing.** Breaking out of the loop, or closing the stream from another
  thread (`sdk.stream.close`), closes the connection. So does your plugin
  stopping. A read has no time limit: a quiet connection waits for as long
  as it is quiet, until `sdk.threading.cancel` or a closed stream ends it.
- **Who may connect** is the same as for `net.http`: a site you always
  allowed for either is free, any other asks, and one you always denied for
  either is refused.
- `timeout=` is the seconds to connect: 30 unless you say, at most 600.
  `headers` may not set Host or the handshake's own (Upgrade, Connection,
  Sec-WebSocket-Key, -Version and -Extensions), nor hold a line break: strip
  a token read from a file. Sec-WebSocket-Protocol, Origin and the rest are
  yours to set.
  A message may be 10 MB at most (`too_large` ends the stream). Messages are
  not compressed, and no proxy is used.

### Listening — `sdk.net.listen`

```python
sdk.net.listen(port, method) -> int          # listen on 127.0.0.1:port; requests go to one of your own methods
sdk.net.send(id, message) -> bool            # the next piece of a reply you left open, or a message on a WebSocket opened to you
sdk.net.close(id) -> bool                    # end a reply you left open, or a WebSocket opened to you
```

A plugin that serves HTTP (a web front end, a webhook on this computer, an
OAuth redirect) asks the kernel to listen for it; it never holds a socket.
Each request is a call of the method you named, and what it returns is the
reply:

```python
import json

from kernel import Plugin


class Status(Plugin):
    name = "status"
    description = "Answers GET /status on this computer."

    def on_load(self, sdk):
        self.watchers = []
        sdk.net.listen(8900, "_handle")                   # asks the person, once for this plugin and port

    def _handle(self, sdk, request):
        if request["path"] == "/status":
            return {"status": 200, "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({"ok": True})}
        if request["path"] == "/events":                  # server-sent events: leave the reply open
            self.watchers.append(request["id"])
            return {"headers": {"Content-Type": "text/event-stream"}, "stream": True}
        return {"status": 404, "body": "no such page"}

    def _tell(self, sdk, text):                           # later, from any of your methods
        self.watchers = [id for id in self.watchers if sdk.net.send(id, f"data: {text}\n\n")]
```

- `request` is `{"id", "method", "path", "query", "headers", "body"}`:
  `path` without the query, `query` as it was sent (`urllib.parse.parse_qs`
  reads it), header names in lower case, `body` as bytes (`json.loads` takes
  them as they are).
- Return `{"status": 200, "headers": {...}, "body": text or bytes}`; every
  key may be left out. The kernel adds Content-Length, and closes the
  connection after each reply. A handler that raises
  is a 500 for the client and a line in the log; one that overruns the
  plugin's `timeout` is a 504 (and a plugin in its own process that is
  still running it 2 s later is stopped, as for any call over its limit).
- Return `"stream": True` to leave the reply open. `send(id, piece)` then
  writes text or bytes as they are (the kernel knows nothing of their format:
  for server-sent events write `"data: ...\n\n"` yourself), from any thread
  or call of yours, and `close(id)` ends it. A piece sent before your
  handler has returned goes right after the head. `send` answers False
  once the reply is over: closed, the client gone, or not taking what is
  written within 30 seconds. A client that leaves is only noticed at a send,
  so send a comment line (`": still here\n\n"`) now and then from a timer.
- A WebSocket a client opens comes as a request with `"websocket": True`.
  Answer `{"status": 101}` (headers of your own may go with it) to take it;
  any other answer is an ordinary reply, and a 101 to a request that is not a
  WebSocket's is a 500. Once it is open, `{"id", "opened": True}` comes to
  the same method: it may be written to from then on, not before (the
  handshake is written after your 101 returns). Then each message comes
  as `{"id", "message"}` (text as str, binary as bytes), one at a
  time and in the order sent, and `{"id", "closed": True}` comes last, however
  it ended (unless your plugin is stopping). A message your method fails on
  is lost, with a line in the log. `send(id, message)` writes to it from any
  thread or call (text as a text message, bytes as binary; False once it is
  over, and a client that takes nothing written for 30 s is let go), and
  `close(id)` ends it. Pings are answered for you. A
  read waits as long as it takes, so whether the client is still there is
  yours to ask, by your own messages: close a client that stops answering.
- Whose work a request is depends on where the plugin lives. A plugin in
  the bundled or installed tree is a front end: its requests run as the
  person's own work, on the chain "user → name" (approvals read "started by
  you, through http", and the request may do what only the person may, such
  as restart the app), so guard the port: a token, and the Host and Origin
  checks the bundled http plugin makes. A workspace plugin's handler runs
  as its own work, like a timer's tick, on the chain "plugin → name". Either
  way its calls are judged one by one, and one that needs approval asks the
  person if someone is there. Requests run at the same time, each on its
  own thread: guard shared state with a lock.
- `port` is 1024 to 65535, or 0 for any free port; the port in use is the
  return value. The address is always 127.0.0.1: to be reached from another
  computer, the person puts a tunnel or a proxy in front. No TLS.
- Listening asks the person ("Listen for connections on this computer");
  "Always allow" covers that plugin and port from then on. In `on_load` at
  startup nobody is there to answer, so the plugin waits as `pending` until
  the person loads it (the console asks by itself).
- A listener ends with its plugin, and the port is free when the plugin has
  stopped. At most 4 ports per plugin; a request body up to 4 MB (413
  beyond); at most 64 requests in flight or replies left open per port (503
  beyond).

### Commands — `sdk.proc`

```python
sdk.proc.run(argv, timeout=120, cwd=None, shell=None) -> {code, stdout, stderr, command, truncated, changed}
sdk.proc.start(argv, cwd=None, shell=None, label="", stdio=False, env=None) -> {id, pid, command, label, log, running, code}
sdk.proc.status(id=None, tail=4000)          # one process (+ output tail), or a list of yours
sdk.proc.stop(id) -> {id, code, stopped, log}
sdk.proc.write(id, data) -> {id, bytes}      # stdio=True only: send text to its input (add the newline yourself)
sdk.proc.read(id)                            # stdio=True only: a stream of its output, line by line
```

`argv` is a list run directly, with no shell. For pipes or `&&`, pass a
string and `shell="default"`. Commands that only look — `git status`,
`git log`, `git diff`, `ls`, `cat notes.txt`, `wc`, `head` — run without
asking. Anything else asks the user, who can answer "always" for that command
(`git push`, `make`); on a line with several commands every one of them must
be read-only or allowed. A program given by its full path can be always
allowed as that one file (a browser in Program Files), unless it lies in the
data folder or the workspace. Three things always ask and can't be always-allowed:
a shell or interpreter (`sh -c`, `python x.py`, `env`, `xargs`, `sudo`), a
program given by a relative path, and a line using redirection (`>`), `$VAR`,
`$(...)`, backticks or a backslash — write files with `sdk.fs.write` instead
of `>`, and prefer plain commands joined by `&&` or `|`. A command that
names one of Second Brain's own files (its code, settings.json and its
other records, its logs, the installed plugins), or a folder that holds them,
always asks, unless it only reads and what it reads is not those records. Commands get Second
Brain's environment minus variables that look like credentials (the desktop's own — DISPLAY, WAYLAND_DISPLAY, XAUTHORITY, DBUS_SESSION_BUS_ADDRESS, XDG_*, LC_*, SSH_AUTH_SOCK, GPG_AGENT_INFO — are kept). A started
process's output goes to its `log` file, which begins with a header the kernel
writes (`$ command`, `# cwd: ...`); once stopped with `proc.stop` a process
is forgotten, so `proc.status(id)` then says `not_found`. A started program ends when the plugin
that started it stops (a reload, a crash, an uninstall): keep one running by keeping the plugin
running. One a script starts outlives the script, unless it was started with `stdio=True`.
`changed` lists the files the command line names that it changed,
`[{"path", "change"}]` with `change` either `"changed"` or `"deleted"`: the
kernel looks at each word that could be a path before and after the command
runs, and keeps the ones that differ. It is a hint for people (the files
plugin shows it), never complete: a file the line doesn't name (`npm install`),
a line with `>` or `$(...)`, and on Windows any shell line with more than
plain words, report nothing; a named file something else changes meanwhile
(a server's log) is reported too. Reach for a script before a command:
a command is a program the kernel can't see into.

**Talking to a program over stdio.** `stdio=True` is for a program that holds a
conversation over its input and output: an MCP server, a language server, a
REPL. Its output comes to you instead of the log, through `proc.read(id)`, a
stream of lines without their line endings that ends when the program does
(one reader at a time: a second gets `in_use`). Its error output still goes
to the log, so `proc.status` shows what went wrong. `proc.write(id, data)`
sends to its input; two threads' writes never interleave. Only the plugin
that started it may read or write, and the program ends when that plugin
stops (reload, crash, uninstall). A program that answers each line with one
line can be read where you ask, as below; one that may speak at any time, or
answers several callers at once (MCP), is best read by a thread of your own
(`sdk.threading.start`) for as long as it runs, as the bundled mcp plugin
does. Up to 1000 unread lines wait for you; then the program waits too.

```python
    @capability("repl")
    def ask(self, sdk, question: str) -> str:
        if not self.pid:
            self.pid = sdk.proc.start(["my-server", "--stdio"], stdio=True)["id"]
            self.lines = iter(sdk.proc.read(self.pid))     # one stream for the program's life
        sdk.proc.write(self.pid, question + "\n")
        return next(self.lines)
```

**`env`** adds variables to a started program's environment, such as the API
key a server reads (`{"GITHUB_TOKEN": token}`; keep the token in a secret setting of
your own). It may only add: a name Second Brain already passes on
(`PATH`) is refused, since changing it changes what runs. A start that sets
variables is free only for a command you always allowed, never for one that
merely reads: a variable can make `git diff` run another program
(`GIT_EXTERNAL_DIFF`). The question names the variables, never their values.

### Scripts — `sdk.scripts`

```python
sdk.scripts.run(path, entry="main", **kwargs)          # runs entry(sdk, **kwargs) in a fresh process
sdk.scripts.run_code(source, entry="main", **kwargs)   # the same for source text: no file needed
sdk.scripts.list()                                     # [{name, tree, path, functions, doc, error, files?, pre_approve, unapproved}]
```

`run` waits for the script and always returns a dict: `{"value": what the function returned, "printed": what it printed}` (the last 1 MB of print, if
there was more). A script that fails raises its error in the caller, with
the end of what it had printed added to the message ("printed before the
error:"), and so does one stopped at its time limit ("printed before it was
stopped:"). `run_code` runs text under the same
contract — it defines `main(sdk, ...)`, may say `timeout = ...`, is read by
the same validator and judged on your chain — without a file in anyone's
scripts folder; in its errors the text is called `code.py`. Nothing is kept
between runs. `path` names a file (`"tidy.py"`) or a folder
script (`"tidy"`, `"tidy/"` or `"tidy/main.py"`); a relative name is looked
up in the workspace's scripts folder, and a full path runs a script wherever
it is (a skill's checker, say). Only the scripts folders are listed. `entry`
belongs to `run`, so a script can't take a keyword argument with that name. `list` names every script there
is to run, files and folders alike: `functions` are its entries, `error` says
why it can't be run (`""` when it can), and a folder script also has
`files`, every file it reads, from the scripts folder (`count/main.py` first). A folder without `main.py` is listed with an
error. When the work that ran a script is cancelled (see Threads), its
process is ended and `run` raises `sdk.Failed`, code `cancelled`.

### Timers — `sdk.timers`

```python
sdk.timers.every(seconds, method, args=None) -> str   # call one of your own methods every so often; the timer's id
sdk.timers.cancel(id) -> bool                         # stop one of your timers
sdk.timers.list()                                     # [{id, method, seconds, args, runs, last_started, last_error}]
```

A plugin that must poll — a mailbox, a folder, a feed — asks the kernel to
call it instead of keeping a thread of its own:

```python
from kernel import Plugin, capability


class Mail(Plugin):
    name = "mail"
    description = "Watches a mailbox."

    def on_load(self, sdk):
        self.seen = 0
        sdk.timers.every(60, "mail.poll", {"folder": "inbox"})

    @capability("mail")
    def poll(self, sdk, folder: str = "inbox") -> int:
        """Look for new mail; the number seen so far."""
        self.seen += len(sdk.fs.list(folder)["entries"])
        return self.seen
```

The rules:

- `method` is one of the plugin's own methods, by name: `"mail.poll"`, or
  just `"poll"` — and it need not be a capability: `"_poll"` runs the
  private `def _poll(self, sdk, ...)`, which nobody else can call. Another
  plugin's method, or a built-in, is refused (`invalid_argument`); a name
  your class does not have fails at each tick (`last_error`). `args` is a
  dict of keyword arguments for it.
- `seconds` is a number from 1 to 86400 (a day). The first run is after the
  first period, not at once.
- A tick is work nobody started: its chain is "plugin → name", and what it
  does is judged call by call when it runs. It may ask the person, like any
  call; with nobody there to answer it is refused (`unattended`). It may
  run as long as a call into the plugin may (`timeout`).
- Ticks do not overlap: a tick still running when the next is due is
  skipped. (One exception: a plugin that runs inside the app cannot be
  stopped mid-call, so a tick of its that overruns the plugin's `timeout`
  is given up on, and the next may start while it is still going.)
- A tick that raises is noted in `last_error` and logged; the timer keeps
  going. `runs` counts the ticks started.
- A plugin's timers are cancelled when it unloads, dies or reloads; a tick
  under way is given the usual few seconds to finish first, like any call
  in flight. Nothing to undo in `on_unload`.
- At most 32 timers per plugin (`too_many`). `cancel` with an id that is not
  yours raises `not_found`.

### Threads — `sdk.threading`

```python
sdk.threading.start(method, args=None) -> str      # run one of your own methods on a thread; the thread's id
sdk.threading.join(ids, timeout=None)              # their return values in order; None if the time ran out
sdk.threading.cancel(id) -> bool                   # cancel one: what it waits in ends; True if it was running
sdk.threading.cancelled() -> bool                  # was the work you are in cancelled? (for a loop of your own)
```

To do several things at once, or to keep something going after a call has
returned, start your own methods on threads — the kernel's threads, so it
can see them, and the plugin stays trusted (`threading.Thread` does not):

```python
    @capability("feeds")
    def fetch_all(self, sdk, urls: list) -> list:
        """Fetch every feed at once."""
        ids = [sdk.threading.start("_fetch", {"url": url}) for url in urls]   # up to 32 at once (see the rules)
        return sdk.threading.join(ids)                   # one result per url, in order

    def _fetch(self, sdk, url):                          # private: only this plugin can run it
        return sdk.net.http(url)["body"]
```

The rules:

- `method` is any method of your own class by its bare name, private ones
  included (in a script: any function that takes `sdk` first). It gets `sdk`
  and `args` as keyword arguments. Arguments and results cross as JSON, as
  for every call: share live objects through `self`, guarded by a lock.
  Never count on two calls into your plugin running on the same thread: a
  `threading.local` set in one is not there in the next.
- A thread is one more call into your plugin, made on the chain of the call
  that started it: `sdk.caller` and `sdk.context` read the same in the
  thread as where `start` was called (an open `sdk.scope` included), the
  person's approvals and an unattended mark above apply as they did there — and
  they still do after the starting call has returned. One started from
  `on_load` is your plugin's own work, as a timer's tick is: it
  may ask the person.
- `join` waits for all the ids and returns their values in order; then
  they are forgotten. If one failed, its `sdk.Failed` is raised there, code
  intact. With a `timeout` it returns `None` when the time runs out, and
  can be called again: `join(ids, 0.2)` in a loop is how to watch.
  `join([id], 0) is None` means "still running".
- A thread nobody joins is fine: its result is dropped and a failure is
  logged.
- A thread has no time limit of its own. A thread you join runs inside your
  call's limit; one you leave running is meant to run long.
- Threads end with the plugin: stopping or reloading it does not wait for
  them, their ids are forgotten, and one still running ends at its next SDK
  call. Tell yours to finish in `on_unload` (an `Event` they check).
- `cancel(id)` cancels a thread of yours, and everything it does
  beneath it on the chain, in any plugin: the waits in it end with
  `sdk.Failed`, code `cancelled` — `proc.run` kills its command,
  `dialog.ask` withdraws its question (an approval counts as no answer),
  a read of `proc.read`, `net.websocket` or a streamed `net.http` closes its stream (in a thread,
  only when that thread is cancelled, not the call that started it: a reader may outlive it),
  `join` stops waiting, `scripts.run` ends the script's process. Closing a
  stream from another thread does the same to the read inside its
  generator, and stopping a plugin (a reload, an unload, quitting) does it
  to every call in flight into it before it waits for them. Python that never calls the SDK is not
  interrupted: a long loop of your own asks `sdk.threading.cancelled()`.
  Every other SDK call still works after a cancel, so cleanup (closing,
  logging, writing state) runs as usual. `join` still returns the thread's
  result, or raises its failure; an id that is not yours is `not_found`.
- At most 32 threads of one plugin run at once; a `start` beyond that
  raises `too_many` (retryable) — run that piece on the thread you are on
  instead, or wait for one to finish. Finished threads wait to be joined
  and do not count; after 256 of them nobody came for, the oldest is
  forgotten.

### Settings and secrets — `sdk.config`

```python
sdk.config.read("max_results")               # your own setting
sdk.config.read("notes.max_results")         # another plugin's; "kernel.max_download_mb" the kernel's
sdk.config.read()                            # all of yours
sdk.config.write("max_results", 25)
sdk.config.hide(value)                       # value with every secret the kernel knows read as "(secret)"
```

**Declaring a value.** A setting and a question to the person
(`sdk.dialog.ask`) are both declared as a **schema**: a small part of JSON
Schema (json-schema.org), the format agent tools, OpenAPI, VS Code's settings
and MCP's questions use (kernel/values.py). A front end draws a setting the way
it draws a question (two buttons for a boolean, a list for a choice, a picker
for a folder, a form for an object) and the kernel checks both alike.

| `type`    | the value                                                                                                          | drawn as                 |
| ----------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------ |
| `string`  | text                                                                                                               | a text field             |
| `boolean` | True or False                                                                                                      | two buttons, or a switch |
| `integer` | a whole number                                                                                                     | a number field           |
| `number`  | a finite number, whole or not                                                                                      | a number field           |
| `array`   | a list; `items` is the schema of each                                                                            | a list of fields         |
| `object`  | names and values; `properties` (each a schema), `required`, `additionalProperties` (True, False or a schema) | a form, or a JSON editor |

With these: `enum` (the values allowed) or `oneOf: [{"const": value, "title": label}]` (the same, with labels) for a choice; `format: "file"` or `"folder"`
on a string for an absolute path (or `""` for none; a picker); `minimum` and
`maximum` on an integer or a number (either or both, inclusive); `writeOnly: True` for a secret (below); `default`, `description` and `title`. Nothing
else: a keyword outside this list is refused when the plugin is read, so a
misspelt or unsupported one (`minLength`) never does nothing without a word.

```python
settings = {
    "units":     {"type": "string", "enum": ["metric", "imperial"], "default": "metric"},
    "max_items": {"type": "integer", "minimum": 1, "default": 25},
    "export_to": {"type": "string", "format": "folder", "default": ""},     # one folder; "" is none
    "watched":   {"type": "array", "items": {"type": "string", "format": "folder"}, "default": []},
    "api_key":   {"type": "string", "writeOnly": True, "default": ""},      # a credential (below)
    "servers":   {"type": "object", "default": {},                          # name -> {url, headers}
                  "additionalProperties": {"type": "object", "required": ["url"], "properties": {
                      "url": {"type": "string"}, "headers": {"type": "object"}}}},
}
```

Each setting is its own schema, with a `default`, and the `settings` dict is
the `properties` of the plugin's settings object: `sdk.plugins.describe` gives
it as one schema, `{"type": "object", "properties": {...}}`, for a front end to
draw as one form. Every schema declares its `type`; nothing is guessed from the
default (`5` could be an integer or a number, `""` text or a folder). A
question's schema is `{"type": "string"}` unless it says otherwise. A file or
folder need not exist yet, but what is there must be of that kind; `~` in it
is expanded when it is stored or answered.

`config.write` takes a value that fits the schema (a whole number also fits a
`number`), else `Failed`, code `invalid_argument`, saying what is wrong and
where (`servers.docs.url: it must be text`). The owner's `self.settings`
follows the write at once. (A hand edit of settings.json while the app runs
is seen by `config.read`, not by `self.settings`.)

**What you read always fits.** A stored value that does not fit its schema
(settings.json edited by hand, or your declaration changed since it was
stored) reads as the default, and the log says so once. So `self.settings`
needs no checking: declare `"minimum": 1` rather than guarding against 0 in
code. settings.json holds only values other than the default (writing the
default removes the key), so when you change a default, everyone who left
the setting alone gets the new one.

A setting declared `"writeOnly": True` is a credential, of any type: text
usually, or an object of them (tokens by server name). Its owner reads it like
any other setting (and has it in `self.settings`); any other plugin, including
one the owner calls, reads only `"(set)"`, or the empty default while it is
unset, so `if not sdk.config.read("notes.api_key")` still asks "is it set?".
The name does not matter (the bundled plugins' start with `secret_` only by
habit). Wherever the value turns up in the log, in an error's message or in
what an observer hears, it reads `(secret)` ("Observing"). Before you send
something on to be read elsewhere (a model, a service, a report), pass it
through `sdk.config.hide`: every stored secret and every secret answer the
person typed in it reads `(secret)`, in text, lists and dicts alike. The
decision plugin does this to every state before a decision model sees it.

### Everything else

```python
sdk.log.info(message)                        # also debug, warning, error — into the Second Brain log
sdk.paths.get(name)                          # self (your plugin's own folder), storage (your data folder, with
                                             # storage = True), workspace, scripts, plugins,
                                             # temp, data, installed, bundled, python (use it for pip), platform
sdk.plugins.list()                           # every plugin: its state, and why if it isn't running
sdk.plugins.describe(name)                   # capabilities, methods, parameters, pre_approve and unapproved (entries without a standing answer)
sdk.plugins.validate(path)                   # check a plugin before it is loaded; changes nothing ('unapproved': of its pre_approve)
sdk.plugins.load(name)                       # load a pending or failed plugin; its first load installs it
sdk.plugins.unload(name)                     # unload it (what needs it unloads first); stays unloaded
sdk.plugins.reload(name)                     # unload, then load
sdk.plugins.call(method, args=None, kwargs=None, by="")  # call a method by its name ('by': who started the work, in words);
                                             # only for a plugin that ships with the app
sdk.plugins.disable(name)                    # turn it off: unload it and keep it unloaded at every start and
                                             # through edits; asks, unless it is your own, naming what stops with it
sdk.plugins.enable(name)                     # turn it back on and load it, with what it needs that was off (asking
                                             # first); what a person's UI offers, with disable, instead of load and
                                             # unload ("Installing and uninstalling")
sdk.app.shutdown()                           # unload everything and stop Second Brain; always asks
sdk.app.restart()                            # ...and start it again; asks, unless always allowed
sdk.app.update()                             # bring Second Brain's own code up to date and restart; asks if there is anything new, unless
                                             # always allowed, and always if it would throw work away: {restarting, changes: [...]}
sdk.approvals.modes()                        # the approval modes: lockdown, ask, yolo, and any a plugin offers (see "Kinds")
sdk.approvals.mode()                         # the person's choice; it outlasts a restart
sdk.approvals.set_mode(name)                 # tightening is free (to lockdown; to ask, unless from lockdown); anything looser asks
sdk.approvals.forget(key, entry)             # take back one standing answer ("proc.run", "git push"); only the person may allow it
sdk.approvals.pre_approve(calls, asked_for="")  # ask the person, once, to always allow {"proc.run": ["git push"]} ahead of time;
                                             # only they may answer; lockdown refuses; answers what was added ({} if nothing was missing)
sdk.dialog.ask(title, body="", schema=None)  # ask the person; the answer, or None. See "Asking the person"
sdk.dialog.answer(title, body="", schema=None)  # an argument the person types straight into the call that holds it
sdk.dialog.approve(reason)                   # yes or no from the person: True / False; grants nothing
sdk.dialog.check(dialog, answer)             # for a front end: "" if the answer fits, else what is wrong
sdk.kinds.list(kind)                         # the running members of a kind: [{name, plugin, label, doc, parameters, ...}]
sdk.kinds.call(kind, name, args=None)        # call one member, chosen at run time; args by name. See "Kinds"
sdk.kinds.defined()                          # every kind there is: [{name, definer, description, ...}]
sdk.info.list()                              # every method you can call now: [{name, provider, summary}]
sdk.info.describe("fs.read")                 # its parameters, return type and docs; or "fs" for all of fs
sdk.available()                              # the names of the methods you can call right now (asks the kernel: sdk.info.list())
```

**The database.** The bundled `database` plugin provides `db`: one SQLite
file. Any plugin may read any table; a plugin writes, creates and drops only
tables named after itself (`notes` owns `notes_items`). The check is a SQLite
authorizer, so it judges the real table behind a statement, not its text, and
the owner is `sdk.caller`, which cannot be forged. `db.version()` and
`db.set_version(n)` let `on_load` run a migration once. Create tables in
`on_install` and drop them in `on_uninstall`; the database never drops a
table by itself. Require `db` to use it; `sdk.plugins.describe("database")`
lists its methods.

## Kinds

A **kind** is a label on a capability method that says what the method is
for: a tool the model may call, a parser, a front end, an approval mode. Mark
a method with `kind=` and it is a *member* of that kind. Whoever cares about
the kind lists its members and calls the one it picks at run time. That is
the whole mechanism: mark, list, call.

A member is an ordinary capability method. Everything above applies to it
unchanged: its address, its label, its `@policy`, standing answers,
timeouts, streams. A script can still call it directly.

### Marking a member

```python
from kernel import Plugin, capability


class Weather(Plugin):
    name = "weather"
    description = "Weather lookups."

    @capability("weather", kind="tool", label="look up the weather")
    def forecast(self, sdk, city: str, days: int = 3) -> dict:
        """The weather forecast for a city. Use when the person names a place.

        Args:
            city: the city's name, e.g. "Paris"
            days: how many days ahead, 1 to 7
        """
        reply = sdk.net.http("https://api.example.com/forecast",
                             params={"q": city, "days": days}, parse="json")
        return reply["body"]
```

`weather.forecast` is now a member of the kind `tool`, and still callable as
`sdk.weather.forecast("Paris")`. The docstring matters: its first lines tell
a model what the tool is for, and its `Args:` lines describe each parameter.

Keywords after `label` and `kind` are the member's data for that kind, its
*meta*: `@capability("pdf", kind="parser", extensions=[".pdf"])`. They are
JSON-shaped literals, and only the keywords the kind declares are allowed —
a typo (`extension=`) fails at load with the allowed names: "'extension' on
pdf.parse is not a keyword of the kind 'parser'; it takes extensions". A
keyword with no
`kind` is refused: "keywords other than label and kind belong to a kind".
`label` and `kind` are never meta.

A member of a kind nobody defines still loads. Its plugin's entry in
`sdk.plugins.list()` carries a note, "nobody defines the kind 'tol'", which
is how a misspelt kind shows.

### Defining a kind

Any plugin may define kinds, in the class attribute `kinds` — a literal
dict, read like `settings`. The plugin that defines a kind is its
**definer**. It holds the behaviour the members share: it picks among them,
supplies defaults, retries, checks results. Members hold only their own work.

```python
import posixpath

from kernel import Plugin, capability


class Parsers(Plugin):
    name = "parsers"
    description = "Turns a file into text with whichever parser claims its extension."
    kinds = {
        "parser": {
            "description": "Turns one file into {text, metadata}.",   # required
            "params": ["path"],               # every member is written def x(self, sdk, path)
            "meta": {"extensions": []},       # the keywords a member may give, with defaults
        },
    }

    @capability("parse")
    def file(self, sdk, path: str) -> dict:
        """Parse a file with the parser that claims its extension."""
        ext = posixpath.splitext(path)[1].lower()
        claims = [m for m in sdk.kinds.list("parser") if ext in m["meta"]["extensions"]]
        if not claims:
            raise sdk.Failed(f"no parser for {ext}", "not_found")
        return sdk.kinds.call("parser", claims[0]["name"], {"path": path})
```

A member, in another file:

```python
from kernel import Plugin, capability


class Text(Plugin):
    name = "text"
    description = "Reads plain text files."

    @capability("text", kind="parser", extensions=[".txt", ".md"])
    def parse(self, sdk, path: str) -> dict:
        """A text file as it is."""
        text = sdk.fs.read(path)
        return {"text": text, "metadata": {"lines": len(text.splitlines())}}
```

A definition may hold:

| key             | meaning                                                                                                                                                                                                                      |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `description` | required. What a member does and how it is written; `kinds.defined()` shows it                                                                                                                                             |
| `params`      | the parameter names every member has after `(self, sdk)`. Checked at load: "pdf.parse is a parser, and a parser is written 'def parse(self, sdk, path):'". Leave it out and a member may take any parameters (a tool does) |
| `methods`     | instead of `params`: a member is several methods that belong together, each with its parameter names, `{"chat": ["request"], "models": []}`                                                                              |
| `required`    | with `methods`: the methods a member must have; by default all of them                                                                                                                                                     |
| `meta`        | the keywords a member may give, with their defaults (JSON-shaped)                                                                                                                                                            |
| `closed`      | `True`: only the definer may list and call members. Default `False`                                                                                                                                                      |

`params` and `methods` cannot both be given; any other key is refused. A
kind's name is written like a capability's, and may not be one of the
kernel's (`dialog`, `approval_mode`, `repl`). One definer per kind: of two plugins
on disk that define the same kind, the first by plugin name wins and the
other fails to load ("the kind 'parser' is already defined by 'parsers'").

Definitions are read from the plugin files on disk, whether the definer is
running or not. So a member that loads before its definer is still checked,
and a closed kind stays closed while its definer is unloaded.

**Several methods as one member.** With `methods`, the member is the
*capability*, and each marked method must be one of the kind's methods:

```python
from kernel import Plugin, capability


class ModelRouter(Plugin):
    name = "model_router"
    description = "One door to every language model."
    kinds = {
        "llm_backend": {
            "description": "Talks to one provider. chat yields {text} chunks, then {usage}.",
            "methods": {"chat": ["request"], "models": []},
            "required": ["chat"],                       # models is optional; the router has a default
            "meta": {"display_name": ""},
        },
    }

    @capability("model_router")
    def chat(self, sdk, messages: list, backend: str = "mock.chat") -> dict:
        """One model call; retries live here, not in the backends."""
        text, usage = "", {}
        for chunk in sdk.kinds.call("llm_backend", backend, {"request": {"messages": messages}}):
            text += chunk.get("text", "")
            usage = chunk.get("usage", usage)
        return {"content": text, "usage": usage}
```

```python
from kernel import Plugin, capability


class Mock(Plugin):
    name = "mock"
    description = "A pretend model, for tests."

    @capability("mock", kind="llm_backend", display_name="Mock")
    def chat(self, sdk, request: dict):
        """Answer one request; a stream of chunks."""
        yield {"text": "I am a mock model."}
        yield {"usage": {"input_tokens": 12, "output_tokens": 5}}

    @capability("mock", kind="llm_backend")
    def models(self, sdk) -> list:
        """The models this backend can reach."""
        return [{"id": "mock-1", "context": 8000}]
```

A method whose name is not one of the kind's fails at load ("'model' is not
an llm_backend method; did you mean 'models'?"), as does a member missing a
required one, or a method whose parameters are not the ones declared.

### Listing and calling members

```python
sdk.kinds.list("tool")                                        # the running members, sorted by name
sdk.kinds.call("tool", "weather.forecast", {"city": "Paris"})   # call one; args by name
sdk.kinds.defined()                                           # every kind there is, sorted by name
```

**`list(kind)`** answers one entry per member method, from running plugins:

| field                                            | meaning                                                                                  |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `name`                                         | the method's address, `"weather.forecast"` — what `call` takes                      |
| `capability`, `method`, `plugin`, `tree` | its parts, the plugin, and which folder it came from (workspace, installed, bundled)     |
| `label`, `doc`                               | the label, and the docstring                                                             |
| `parameters`, `returns`                      | `[{name, annotation, default, required}]`, and the return annotation, both as your code spells them |
| `kind`, `stream`                             | the kind's name, and `True` if the method yields                                       |
| `meta`                                         | the kind's declared defaults, with the member's keywords on top                          |

An unknown kind raises `Failed`, code `not_found`: "no kind 'tol';
kinds.defined() names them".

**`call(kind, name, args=None)`** calls the member `name` with `args` as
keyword arguments. The call is **your own call**, exactly as if you had
written `sdk.weather.forecast(city="Paris")`: the member's policy, its
label in the approval question, standing answers, timeouts and your chain
all apply. A member that yields gives you a stream. Refused with `Failed`:
an unknown kind (`not_found`); a name that is not a running member of that
kind — "'fs.delete' is not a member of the kind 'tool'; kinds.list('tool')
names them" (`not_found`); a closed kind you do not define (`closed`).

**`defined()`** answers every kind, the kernel's included: `name`, `definer`,
`description`, `params` or `methods` (with `required`), `meta`, `closed`.
Every key is present: `meta` is `{}`, `closed` is `False` and `required`
is every method when the definition left them out. `definer` is the plugin's name, or `"kernel"`. This is how a model finds
out, from the running system, that "tool" exists and how to write one.

**To call, the kind is a literal.** Write
`sdk.kinds.call("tool", name, args)` with the kind's name in quotes; the
name of the member may be computed. The kernel records a grant spelled
`kind:tool`, which `sdk.plugins.describe(name)["grants"]` shows. (Listing
reaches nothing, so `sdk.kinds.list(kind)` takes a name worked out at run
time.) In a call, a kind that is not a literal is refused:
"sdk.kinds.call needs a literal kind name like "tool", so the kernel can see
what it may reach". That is the guard: an agent loop can call any *tool* by
a name the model chose; it cannot be talked into `approvals.set_mode`.

### What a model is told about a tool

The agent plugin turns a tool's parameters into the JSON Schema a model is given (`bundled/plugins/agent/schema.py`):
`{"type": "object", "properties": {...}, "required": [...]}`, one property per parameter after `sdk`, with its `Args:` line as
`description`. It reads the annotation as text:

| annotation                            | schema                                               |
| ------------------------------------- | ---------------------------------------------------- |
| `str`, `int`, `float`, `bool` | `string`, `integer`, `number`, `boolean`     |
| `list`, `list[T]`                 | `array`, with `items` from `T`                 |
| `dict`, `dict[str, T]`            | `object`, with `additionalProperties` from `T` |
| `X \| None`, `Optional[X]`         | that of `X`, which may be `null` too                 |
| `Literal["a", "b"]`                 | `enum`                                             |
| anything else, or none                | `{}`, which is any type                              |

A parameter with no default is `required`. A tool can spell its schema
itself instead, for a type the table doesn't cover:
`@capability("weather", kind="tool", schema={...})`.

### Closed kinds

A kind with `"closed": True` may be listed and called only by its definer.
Anyone else is refused with `Denied`, code `closed`: through `kinds.list`
or `kinds.call`, "the kind 'frontend' is closed; only 'chat', which defines
it, calls it"; by the member's own address, "'x.y' is a member of the
closed kind 'frontend'; only 'chat', which defines it, calls it". Closed members
are hidden from `sdk.info.list()` and `sdk.available()`;
`sdk.plugins.describe(name)` still shows them, with their kind. Unloading
the definer keeps a closed kind closed, because definitions are read from
disk; deleting the definer's file undefines the kind, and its former
members are ordinary open methods again. A front end
wants this (only the chat plugin should drive a window), and so does the
kernel.

### The kernel's kinds

The kernel defines three closed kinds of its own: `approval_mode`,
`dialog` and `repl` (the terminal, below). Members of the first two are
written like any other; the kernel lists them and calls them itself, on its
own chain, outside the policy:

```python
@capability("window", kind="dialog")
def show(self, sdk, dialog): ...

@capability("careful", kind="approval_mode")
def careful(self, sdk, question): ...
```

The capability name is yours to choose, as for any method; nobody but the
kernel calls these. The parameter names are fixed by the kind.

**The terminal — kind `repl`.** When Second Brain starts on a terminal, the
kernel lends it to one plugin: the first (by name) with a `repl` member, from
the bundled or installed tree — never the workspace, which the agent can
write. It calls that member once, on a chain whose root is the person, with
no time limit; when it returns, the app stops.

```python
@capability("console", kind="repl")
def run(self, sdk):
    """The terminal's main loop."""
    while True:
        line = sdk.terminal.read("> ")          # waits for the person; the call's clock stops meanwhile
        sdk.terminal.write(f"you said {line}")
```

`sdk.terminal.read(prompt="", hidden=False)` returns the next line the person types; at the
end of input, or when the app stops, it raises `Failed`, code `ended`. One
read waits at a time: a second fails, code `in_use`, so read in one place and
give each line to whoever is waiting for it. `hidden=True` is for a
secret: what is typed does not show. `sdk.terminal.write(text, end="\n")` prints, from any of the plugin's threads. Only the plugin holding
the terminal may call either. The bundled `console` plugin is the REPL;
`python main.py --no-repl` runs without one.

**Offering an approval mode.** When a request needs approval, the approval
mode decides how it is answered. The kernel has three — lockdown, ask (the
default), yolo — and a plugin may offer more. **The mode's name is the
method's name.**

```python
from kernel import Plugin, capability


class Careful(Plugin):
    name = "careful"
    description = "An approval mode that lets writes into /tmp through."

    @capability("careful", kind="approval_mode")
    def careful(self, sdk, question):
        """Allow writes inside /tmp; ask the person about the rest."""
        if question["call"] == "fs.write" and question["args"]["path"].startswith("/tmp/"):
            return True                   # allow
        return None                       # ask the person (False: refuse)
```

The method is written `(self, sdk, question)` and answers True, False or
None; anything else counts as None and is logged. It may say why, answering
`{"answer": True, False or None, "why": "it deletes files you did not ask
about"}`: the person's question then ends "Why the approval mode careful asks:
...", and a refusal's error ends with it, so the agent knows what to change. Its docstring is what
the person sees when choosing. `question` is plain data with everything
needed to decide, in two forms: `text`, one plain sentence for a person or
a language model ("'helper' wants to run a command: git push origin main"),
and `label` ("run a command"); and for a deterministic rule `call`
("proc.run"), `capability`, `args` (the arguments by name), `caller`
(name, tree, trusted, description), `who`, `chain`, `context` (the chain's
tags), `title`, `detail`, `options`, `grant` (what an "always" would cover),
`person` and `mode`, and `reason`, empty here (the dialog's copy carries the
mode's).
Offering a mode is free; choosing it with
`sdk.approvals.set_mode("careful")` always needs the person's permission.
One plugin per mode name among the running plugins, and not one of the
kernel's own ("'ask' is one of the kernel's own approval modes; choose another
name"). Nothing the method does itself may ask the person.
`sdk.approvals.modes()` lists every mode on offer, with its description
and the plugin providing it.

**Answering dialogs.** A plugin that puts questions in front of the person
— a chat window, a phone app — offers one member of the kind `dialog`. The
kernel sends it every dialog (approvals included) at the same time as every
other answerer, and the first to return ends it for everyone. A question that
another computer's work raised comes too, also while one is open: its chain
starts with "the computer ...", and it is that computer's to answer, so raise
(below).

```python
from kernel import Plugin, capability


class Window(Plugin):
    name = "window"
    description = "Puts the kernel's questions on the screen."

    @capability("window", kind="dialog")
    def show(self, sdk, dialog):
        if dialog["kind"] == "cancel":    # answered elsewhere: take dialog["id"] down
            return None
        if not self.connected:            # nobody at this screen: leave it to the others
            raise sdk.Failed("no window is open", "unavailable")
        ...                               # show dialog["title"], dialog["body"], and a field drawn
                                          # from dialog["schema"] (kernel/values.py; hidden if it is
                                          # writeOnly); a choice's answer is one of its "enum", or a
        return answer                     # "const" of its "oneOf". None: the person closed it
```

`dialog` holds `kind` ("approval", "input" or "cancel"), `id`, `title`,
`body`, `schema` (the answer's, as a setting's is declared; an approval's is a
string whose `oneOf` are its four answers and their labels) and `detail`. **Show the person
`title`, `body` and a choice's `title`s** — they are written to be read
as they are (the body of an approval is the plain sentence, "'helper' wants
to run a command: git push origin main", and who started it). `detail` is
for your code, not for the screen: for an approval, the whole request as an
approval mode receives it (`text`, `label`, `call`, `args`, `caller`,
`chain`, `grant`, …); for a question, who asks (`who`, `chain`) and the tags on
its work (`context`).

Return what the person did:

- **their answer**, which ends the dialog on every screen;
- **None** if they closed it (an X, an empty line), which ends it on every screen
  too: the asker gets None, and an approval is a no ("Deny once");
- **raise** `sdk.Failed` if you could not put it to them at all: no window
  open, nobody connected. (Any error counts, but another kind is logged with
  its traceback, on every dialog.) The kernel leaves it to the other answerers, and
  waits for them.

Check the answer before you return it, with the kernel's own check, and let
the person correct a mistake there: `sdk.dialog.check(dialog, answer)` returns
`""` if it fits, or what is wrong in words for the person ("it must be the
full path of a folder (or empty)"). An answer that does not fit is taken as
closed, and logged. One dialog member per plugin.

Both kinds are closed: a plugin that calls `sdk.careful.careful(...)` or
`sdk.window.show(...)` is refused with `Denied`, code `closed` ("'window.show' is a
member of the kernel's kind 'dialog'; only the kernel calls it"), and neither shows
in `sdk.info.list()`.

## Judging your own methods

A method can come with a rule the kernel runs before it — your plugin's own
policy, written the way the built-ins' are:

```python
from kernel import Plugin, capability, policy

class Notes(Plugin):
    name = "notes"

    @capability("notes")
    def delete(self, sdk, path: str) -> bool:
        """Delete a note."""
        ...

    @policy("notes.delete")
    def delete_policy(self, sdk, request):
        """Drafts go freely; other notes ask, folder by folder; .keep files never."""
        path = request["args"]["path"]
        if path.endswith(".keep"):
            return sdk.never("notes ending in .keep are never deleted")
        folder = path.rsplit("/", 1)[0] if "/" in path else "."
        if folder == "drafts" or folder in request["standing"]["allow"]:
            return None                                          # free
        return sdk.ask("Delete a note", f"{path} is not a draft", grant=[folder])
```

`request` is plain data: `args`, the call's arguments by name (a handle
reads `"(an object)"` or `"(a stream)"`); `caller`,
who is asking (`name`, `tree`, `trusted`, `description`, and `chain` such as
`"user → agent → notes"`); `context`, the tags on the call (see "Who called,
and for what"); and `standing`, the user's standing answers for
this method, `{"allow": [...], "deny": [...]}` — grants in your policy's own
words, `"*"` for the whole method. Answer `None` for free,
`sdk.ask(title, detail, grant=[...])` when the user should decide — `grant`
names what an "Always allow …" or "Always deny …" would cover from now on
(the kernel matches those exactly; cover more, like subfolders, in your own
code); leave it out to offer the whole method ("Always allow
notes.delete"); pass `always=False` to offer no "always" at all — or
`sdk.never(reason)`. The user's "always" answers hold for every plugin that
calls the method.

The kernel runs the policy in your plugin, **read-only**: it may call the
reading built-ins (`fs.read`, `read_bytes`, `list`, `search`, `stat`,
`exists`; `config.read`, `paths.get`, `info`, `plugins.list` and `describe`,
`approvals.mode`, `log`) and nothing else — a write, a
command, a request, a dialog or another plugin's method is refused with
`read_only`. It has 10 seconds. If it raises, is late or returns something
that is not an answer, the user is asked instead. A policy can only add
questions or refusals on top of the kernel's own judgement; it can't loosen
anything. Calls the user makes directly are not judged by it. One policy per
method, named by the full method name; one policy may judge several
(`@policy("notes.delete", "notes.clear")`). It is written `(self, sdk, request)`, with
no other decorator; a policy method is not itself callable through the SDK.
The kernel's own fs, net, proc, config, app and approvals are
written with the same decorators and receive the same request, so
kernel/syscalls/fs.py shows the contract you are writing to.

### In the auto approval mode

When the person has chosen the approval mode **auto** (the bundled
auto_approve plugin), a decision model answers what your policy asks, in
their place. It is shown the two ends of the chain of provenance:

- **Where the work began: what was asked for.** A plugin that starts work on
  the person's word says so with an **auto intent** (kind `auto_intent`).
- **Where it ends: what would happen.** The plugin whose method is called says
  so with **auto facts** (kind `auto_facts`).

Both are closed kinds of auto_approve's, and both return facts. Most plugins
need only the second, and auto has a fallback for each.

**What would happen: auto facts.** Unlike a policy, this method may call
anything:

```python
    @capability("photos", kind="auto_facts", covers=["photos.delete_album"])
    def facts(self, sdk, question: dict) -> dict:
        """What deleting an album does, for the auto approval mode."""
        name = question["args"]["name"]
        photos = self._photos(sdk, name)
        if not photos:
            return {"answer": "allow", "why": "the album is empty"}
        return {"does": f"delete the album {name}", "photos": len(photos),
                "copy_kept": "in the trash for 30 days" if self.settings["trash"] else "none"}
```

auto asks the same two questions about every request: does it go against
something the person said, and does it do lasting harm that nobody asked
for. A likely yes asks the person. So a wanted delete goes through, an
unwanted one asks, and what can be put back goes through either way. You
never word a question about harm or permission. You give the facts that
they are answered from:

- `does` is one sentence: what would happen, and to what. "delete the album
  Summer", "send an email to sam@work.example". Without it, auto uses your
  policy's title and detail.
- Add what somebody who has never seen your plugin would need to know, under
  names that say what it is: how many, to whom, whether a copy is kept, what
  putting it back takes. The model knows what `rm -rf` and a newsletter are.
  It knows nothing about your plugin that you do not say.
- Say only what is so. That it is safe is for auto to find out, and that the
  person wants it is for the start of the chain to say.
- Keep it short: a count instead of a list, the start of a text instead of
  all of it.
- `{}` leaves it to auto: your title, detail and arguments, with what the
  method and your plugin say of themselves. That is also what a plugin with
  no auto facts gets, so write one only when it can say more.

Instead of facts it may answer, without the model:

- `{"answer": "allow" | "ask" | "deny", "why": text}` settles it, for what is
  always harmless or always the person's to decide. `why` is plain words: the
  person reads it in the question, and the agent in a refusal's error.
- `{"secret": value}` is for a password or a key: it goes through only when
  the person gave it in the chat, and never to a model.

A question of your own, for something the two do not see, goes among the
facts as `questions`: `{id: {"text", "action", "why"}}`, about `request` (your
facts) and `asked_for`. `"ask"` asks the person from the same score as the
two, `"deny"` refuses at 0.9 and decides nothing below. `yes` and `no` may say
what each answer means, and `unless` names another question whose yes takes
this one back (one without an action, if that is all it is for). When yours
cover the harm, `"harm": False` leaves out auto's second. Measure them on
made-up cases before you trust them: browse has such questions (`risk.py`) and
its cases (`cases.py`), and auto_approve has its own.

- It is asked only in auto, and only about what your own policies asked
  about your own methods. `covers` names those methods by full name, or
  `"*"` (the default) for every method your plugin provides; one that names
  the method wins over `"*"`. One that names another plugin's method is
  never asked.
- `question` is what an approval mode is given ("Offering an approval
  mode"): `call`, `args`, `title`, `detail`, `caller`, `chain`, `context`
  and the rest. With it come `caution`, the person's setting (`"relaxed"`,
  `"normal"` or `"careful"`), and `asked_for`, as put together below.
- It runs as the kernel's own work, where nothing can be put to the person:
  a call that would ask is refused. It has 18 seconds. If it fails, auto
  goes on as if it had returned `{}`. If it takes longer, the person is asked.
- To be told the answer, call `sdk.auto_approve.weigh(question, facts)`, which
  gives what auto would answer, and return that.
- Work that another computer started is judged on that computer, which knows
  what was asked for. Your auto facts still run here, where the facts are.
  `sdk.context["from_node"]` then names that computer.
- What the person does on Second Brain's own pages or types as a command is
  not judged, and neither is what its bundled plugins do by themselves, as
  long as no agent is behind it. The person's standing answers, lockdown and a
  question only the person may answer are settled before any approval mode.
**What was asked for: an auto intent.** Write one when your plugin starts
work on somebody's word and knows the word: a chat front end of its own, a
mail rule, a schedule. Put a tag on the work where it starts, and say what it
stands for when asked:

```python
    def _tick(self, sdk):
        for rule in self._due(sdk):
            with sdk.scope(mail_rule=rule["id"]):
                self._apply(sdk, rule)

    @capability("mail_rules", kind="auto_intent")
    def asked_for(self, sdk, question: dict) -> dict:
        """For the auto approval mode: the rule the person wrote."""
        rule = question["context"].get("mail_rule")
        return {"asked_for": f"The person wrote this rule: {self._rule(sdk, rule)}"} if rule else {}
```

- It is asked when your plugin is on the chain of a request. `{}` says the
  work is not of your starting.
- `asked_for` is a sentence, or a list of `{"when", "said"}` with the person's
  own words, the newest last. Give what they really asked. What an agent, a
  page or a mail says is not their word. An agent's own instruction may go
  beside it as `part_of`, which never counts as asked for.
- Intents add up, from the start of the chain on, and none replaces another: in
  a chat, the person's "stop before you send it" is always there too. What a
  plugin that is not bundled says is shown as that plugin's claim.
- It may also give the step your plugin took, `"step": {"step": the method,
  "does": what it says it does, "arguments": ...}`, shown with the request as
  `came_about_by`. The agent gives its tool call so: a file called `ix2.db` that
  is deleted makes sense after a search that makes its index again. It is never
  what was asked for.
- It has 10 seconds. If it fails, the person is asked, as what it would have
  said may have been a no.
- **The fallback**, when no bundled plugin speaks, is what the chain itself
  tells: the button or command the person used and what its docstring says it
  does, or else your plugin, by itself, and its `description`. Write both for
  people. A front end names what was used with the tag `by_hand`, as http and
  console do: `sdk.scope(by_hand="photos.delete_album")`.
- The agent gives the person's words in the chat and their answers to its
  questions, the timekeeper the job, and http says when an agent's browser
  pressed the button.

Each request leaves a line in the log: `auto: ask photos.delete_album for
tools: it may do lasting harm you did not ask for (against 0.04, harm 0.93;
caution normal)`.

## Observing

A method marked `@observe` hears about things after they happen: calls made
through the SDK, and two of the kernel's own events. It watches and never
touches: what it answers is ignored, and if it raises, the warning is logged
once (until it works again) and nothing else happens. The call it heard has
already finished. Reach for it before polling or watching files: if the thing
you care about happened through the SDK, an observer hears it.

```python
from kernel import Plugin, observe


class Drawer(Plugin):                     # the bundled file_tracker plugin is this, grown up
    name = "drawer"
    description = "Remembers which files each conversation touched."
    requires = ["db"]

    @observe("fs.write", "fs.delete")
    def touched(self, sdk, event):
        """Write down each file a conversation changed."""
        conversation = event["context"].get("conversation")
        if conversation and event["ok"]:
            sdk.db.write("INSERT INTO touched (conversation, call, path) VALUES (?, ?, ?)",
                         [conversation, event["observed"], event["args"]["path"]])
```

**What it can name:**

| name           | hears                                                                                     |
| -------------- | ----------------------------------------------------------------------------------------- |
| `"fs.write"` | every call to that method, a built-in or another plugin's (`"notes.delete"`)            |
| `"fs.*"`     | every call to one capability                                                              |
| `"*"`        | every call                                                                                |
| `"plugins"`  | plugins changing state                                                                    |
| `"settings"` | your own settings changed from outside (`/config`, another plugin); not your own writes |

A built-in call that does not exist fails at load: `@observe("fs.wirte")`
gives "there is no built-in call fs.wirte; did you mean fs.write?". A plugin's
method is not checked, since its plugin may load later. Write the method
`(self, sdk, event)`, with `@observe` as its only decorator; one plugin may
have several.

**The event of a call** is the request a `@policy` receives, plus what
happened:

| key               | meaning                                                                                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `observed`      | the call, `"fs.write"`                                                                                                                                           |
| `args`          | its arguments by name                                                                                                                                              |
| `caller`        | `name`, `tree`, `trusted`, `description`, and `chain` such as `"user → agent → tools"`                                                               |
| `context`       | the tags on the call (`sdk.scope`), such as `{"conversation": "c12", "turn": 40}`                                                                              |
| `ok`, `error` | whether it worked; if not, `{"code", "message"}`: a refused call is heard too                                                                                    |
| `result`        | what it returned; a stream is heard when it is opened, and shows as `"(a stream)"`                                                                               |
| `approval`      | how it was allowed: `"free"`, `"standing"` (an "always" answer), `"mode"` (the approval mode) or `"person"` (asked just now); `None` when it was refused |
| `time`, `ms`  | when it ended (`"2026-11-29 14:03:12"`) and how long it took                                                                                                     |
| `missed`        | how many events you missed just before this one because you fell behind (0 nearly always)                                                                          |

Strings longer than 1,000 characters are cut, with the full length given;
lists and dicts keep their first 100 items; bytes show only their size.

**Secrets never reach an observer**, nor the log, nor an error's message. Wherever a secret appears in an event,
in any argument or result, inside a longer string or not, it reads
`(secret)`: `"Authorization": "Bearer (secret)"`. The kernel knows every
secret there is, so it hides them by what they are, not by where they travel:
the value of every setting declared `writeOnly`, and every answer to a question
whose schema is `writeOnly` (below), stored or not. A secret shorter than 8 characters
is not hidden (GitLab's floor for masked values too); one that short would blank out ordinary
words, and a plugin could find it by guessing.

**The event of `"plugins"`** is `{"observed", "time", "missed", "changes"}`,
once for each thing the lifecycle does. `changes` is a list of `{"name", "was", "state"}`: `was` is `"new"` for a plugin just found, `state` is
`"disposed"` for one whose file is gone, and `"active"` to `"active"` means it
was reloaded, edited or restarted (a fresh instance). **The event of
`"settings"`** is `{"observed", "time", "missed", "setting", "value"}`;
`self.settings` already holds the new value.

**When it runs.** Each observing plugin has one queue and is told in the
order things happened, one event at a time, on a thread of the kernel's. A
slow observer delays only itself. If it falls 1,000 events behind, new ones
are dropped and counted in the next event's `missed`. It runs as the plugin's
own work, with no tags: `sdk.caller` is `"plugin"` and `sdk.context` is empty.
Who made the call it heard, and for what, are in `event["caller"]` and
`event["context"]`.

**You never hear what your own observing caused.** The work an observer does,
and everything that work leads to (a thread it starts, a turn it begins), is
not told back to it: an observer of `"fs.write"` that writes a file does not
hear its own write. Other observers still hear it, and what *they* do about it
is told back to neither of them, so two observers cannot keep each other going
(on one computer: two that pass what they hear to each other across the network
can, NETWORK.md §8).
A timer an observer sets is not: its ticks are the plugin's own work, as any
tick is, and what they do is heard, by the observer too.

Only calls made by plugins are heard: not the kernel's own, and not each
item read from a stream.

An observer still sees everything else plugins pass each other: keep what you
need, not whole events.

## Asking the person

```python
name = sdk.dialog.ask("File name?", "What to call the export.", schema={"type": "string", "default": "export.md"})
fmt = sdk.dialog.ask("Format", schema={"type": "string", "enum": ["md", "txt"]})
n = sdk.dialog.ask("How many?", schema={"type": "integer", "default": 10})        # also "boolean", "number"
src = sdk.dialog.ask("Which folder to sync?", schema={"type": "string", "format": "folder"})
key = sdk.dialog.ask("Your API key", schema={"type": "string", "writeOnly": True})  # hidden as it is typed
ids = sdk.dialog.ask("Which issues?", schema={"type": "array", "items": {"type": "integer"}})
if sdk.dialog.approve("Email the summary to Ann?"):
    ...
```

Ask for an API key, a token or a password with `"writeOnly": True`: a front end
that can hides it while it is typed, and no observer ever sees it
("Observing"). Store it in a setting declared `writeOnly`; don't log it or
return it. A question may mark just some fields secret, as a sign-in's
password: `{"type": "object", "properties": {"user": {"type": "string"}, "password": {"type": "string", "writeOnly": True}}}`. Only those are hidden.
(A setting is a secret as a whole, or not at all.)

When the answer is only needed by one call (a key for a setting, a sign-in
for a site), don't take it at all: write `sdk.dialog.answer(...)` as that
call's argument.

```python
sdk.config.write("openai_compat.secret_openai_key", sdk.dialog.answer("Your OpenAI API key"))
sdk.site.sign_in(sdk.dialog.answer("Sign in to the library", schema={"type": "object", "properties": {
    "user": {"type": "string"}, "password": {"type": "string", "writeOnly": True}}}))   # any plugin's method
```

`sdk.dialog.answer(title, body="", schema=None)` takes `dialog.ask`'s
arguments but asks nothing itself: it returns a marker, and the call that
holds it asks. The person sees one question that says where the answer
goes ("Your answer goes only to the plugin 'site' (an installed plugin), to
site.sign_in. A script, which asks, is not given the hidden fields."). If
the call needs their approval too, answering it gives that approval, once:
one question, not two (KI-161 has one rare exception). The kernel puts the
answer in the marker's place and nowhere else; the asker gets only what the
call returns.

The schema says what is secret, as for `dialog.ask`. With no schema,
`config.write` asks for its setting as the setting is declared (its type,
choices and description, and secret if the setting is `writeOnly`), and
every other call for one secret line of text. The secret parts are hidden as they are
typed, in the log and from observers. In the call's result they come back
as `(secret)`: wherever one stands alone, and inside longer text when it has
8 characters or more. A stream's items are not hidden (KI-160). Policies and
observers see the argument as `(your secret)` when any part of it is
secret, otherwise as `(your answer)`.

Some calls are refused:

- a call with more than one marker, or with a marker inside a list or dict
  (`invalid_argument`);
- `scripts.*`, which hand back whatever the script returns
  (`invalid_argument`);
- `config.write` of a secret into a setting that isn't `writeOnly`, which
  every plugin could read (`never`, before anyone is asked);
- a call that is never allowed (`never`, before anyone is asked);
- a built-in call that would need more with the typed value than with
  the placeholder, for example a typed path outside the workspace
  (`refused`, after the answer);
- a question the person closed (`refused`);
- work that runs unattended, which can't ask (`unattended`).

Give a schema that fits the argument: a value that fails the call's own
check means asking again. (`config.write` needs none: a setting that does not
exist is refused before anyone is asked.)

A question's schema is declared as a setting's is ("Settings and secrets"),
so it looks like the setting it fills. A `file` or `folder` answer is an absolute
path with `~` expanded; front ends offer a picker where they can. Approvals
are not typed: they are always the allow/deny question.

`dialog.ask` returns the person's answer, or None if they closed the
question or no screen could show it. Nothing asks again by itself: a None
usually means stop, since the person chose not to answer. Ask again only when
the answer itself is no good to you (a name that is taken). There is no time limit: a question waits until it is answered. (A
front end that wants a limit imposes it itself, with its member of the kind
`dialog`.) Your call's clock pauses while the question is open. If the kernel
stops first, `dialog.ask` raises `sdk.Failed` with code `cancelled`, and an
open approval is refused. `dialog.approve` is an approval like any other —
the approval mode in force answers it: ask puts it to the person (True for
Allow, False for Deny), lockdown is False without asking, yolo is True — but
it grants nothing: a call that needs approval still asks for itself. Asking
is free but needs someone there: with nobody to answer (startup, no front
end, work marked unattended) it raises `sdk.Denied` with code `unattended` at
once. `dialog.ask` is not an approval, so the person's lockdown mode leaves it
alone.

## Objects: handles and streams

Live objects (an open document, a client, a model) can't cross between
processes, and don't need to: keep them and hand out references.

```python
from kernel import Plugin, capability, handle

class Pdf(Plugin):
    name = "pdf"

    @capability("pdf")
    def open(self, sdk, path: str):
        return handle(load_document(path))        # callers get a Handle, not the object

    @capability("pdf")
    def page_text(self, sdk, doc, page: int) -> str:
        return doc.pages[page].text               # here 'doc' is the real object again

    @capability("pdf")
    def words(self, sdk, doc):                    # a method that yields is a stream
        for page in doc.pages:
            yield from page.text.split()
```

```python
doc = sdk.pdf.open("report.pdf")
first = sdk.pdf.page_text(doc, 0)
for word in sdk.pdf.words(doc):                   # items arrive as they are ready
    if word == "Total":
        break                                     # stops the provider; its finally runs
```

A stream runs only while its reader asks: each step of the `for` runs your
generator to its next `yield` and hands over that one item, then the
generator rests there. Nothing runs ahead, so when the reader holds item 3
your code has made exactly three steps, and a `break` stops it where it
stands: the `finally` has run by the time the loop is left. The SDK calls
your generator makes are part of the reader's chain, as if the reader had
made them. A read has no time limit — a stream may stay quiet for hours —
and each one costs a call, so yield events or tokens, not a million rows
(return those as a list, or yield them in chunks).

A generator that *waits* for something (news, a queue) should be able to
stop waiting when its reader leaves, because the reader may close the
stream from another thread, or stop, while your code is in the wait:

```python
from threading import Event
from kernel import Plugin, capability, when_closed

    @capability("feed")
    def follow(self, sdk):
        gone = Event()
        when_closed(gone.set)                     # called if the stream is closed while this code is busy
        while not gone.is_set():
            item = self.wait_for_news(gone)       # your own wait, which gives up once 'gone' is set
            if item is not None:
                yield item
```

Call `when_closed` once, before the loop, not before every wait. Without it
the stream still closes, at your generator's next `yield`. A stream you are
reading inside your generator is closed along with yours, so relaying one
(`for x in sdk.llm.chat(...): yield x`) needs nothing.

Each step of your generator runs on the thread of whoever is reading just
then, so two steps may run on different threads: don't hold a lock across
a `yield`, and don't keep anything tied to one thread (a `threading.local`,
a database connection) from one step to the next. If the plugin that
provides a stream stops while you read it, the read raises `sdk.Failed`
(`unknown_handle`): a stream that was cut never looks like one that ended.

A handle works only with the plugin that made it, and dies when that plugin
stops. A plugin may have 1,000 handles and streams out at once; one more
fails with `too_many`. A stream is given back when it is read to
the end, left with `break`, or dropped unread. A plain handle is given back
only when you say so: `sdk.stream.close(doc)` once you are done with it.

## When your plugin loads

Save a plugin into the workspace's plugins folder and Second Brain notices
within a second or two: it validates the file, starts it in its own process,
runs `on_load`, and its capabilities become callable. Save it again and it is
reloaded, together with the plugins that require it. Delete it and it is
unloaded. Nothing needs restarting.

`sdk.plugins.list()` tells you where each plugin stands:

| state                      | meaning                                                                                                                                                |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `active`                 | loaded; its capabilities can be called                                                                                                                 |
| `pending`                | not running yet; `error` says what it waits for — a capability in `requires` that no active plugin provides, or the user's approval for a library |
| `failed`                 | the file was refused (`error` has the validator's message) or `on_load` raised; fix the file and it is tried again                                 |
| `loading`, `unloading` | on its way                                                                                                                                             |

A plugin loads only when everything in its `requires` is provided by an
active plugin, and unloads when one of those goes away — so inside your
methods the capabilities you require are always there.

Each reload starts a fresh instance: anything kept only in `self` is gone.
Treat memory as a cache; keep what matters in a file, a setting or the
database. After writing or
editing a plugin, check `sdk.plugins.list()` before relying on it.

If a plugin's process dies while it is running (a crash, or a call that ran
over its time limit), it is started again, and the plugins that require it
with it, up to 3 times; after that it stays `failed`. Saving its file, or loading it by hand, starts
the count again.

To hear when plugins change state instead of polling `sdk.plugins.list()`,
observe `"plugins"` (see "Observing").

## Installing and uninstalling

The first time a plugin loads, the kernel **installs** it, and remembers that
it did (`installed.json` in the data folder):

1. **Python packages.** Each package in `pip = [...]` that is not there yet is
   installed with pip — after one question to the person ("Install Python
   packages for 'x'"; "Always allow" covers every install from then on). With
   nobody there to answer, the plugin waits, pending, as for code that needs a
   yes.
2. **Storage.** A plugin that declares `storage = True` gets a folder of its
   own, `<data>/storage/<name>`; `sdk.paths.get("storage")` names it. The
   plugin writes there freely; another plugin writing there is asked about,
   as for any folder outside the workspace. Keep in it what the plugin needs
   and nobody else should edit: a database file, a cache, an index.
3. **`on_install(self, sdk)`**, if the plugin has one — once, before its first
   `on_load`. Use it for what should happen once per install: creating a
   table, a starting file. Use `on_load` for what every start needs.

If an install fails part-way, the next load goes on from there: packages
already installed are not asked about again, `on_install` runs again only if
it did not finish, and deleting the plugin cleans up what was done.

When its files are deleted, the kernel **uninstalls** it: it runs
`on_uninstall(self, sdk)` (from a copy of the files the kernel kept for this),
removes the plugin's settings, deletes its storage folder and everything in
it (unless a plugin of the same name in another tree still declares one),
uninstalls the Python packages it installed —
none that were there before, none another installed plugin still declares —
and forgets it. On startup it does the same for a plugin deleted while the app
was closed, but only when it is sure: if the folder the plugin lived in has
moved, is missing, or holds a file it cannot read, nothing is uninstalled and
the log says why.

Editing a plugin keeps it installed. New packages are installed; packages no
longer declared are removed. A setting no longer declared cannot be read, but
its stored value is kept until uninstall, so a save that left it out by
mistake loses nothing. A changed default applies at once to
everyone who left the setting alone (settings.json holds only the values
someone changed). A storage folder is made when an edit first
declares one, and kept until uninstall when an edit stops declaring it.
`on_install` does not run again. Renaming a plugin
(its `name`) keeps it installed: its settings and storage folder move to the
new name.

To install a plugin now, `sdk.plugins.load(name)`: the first load installs it.
`sdk.plugins.reload(name)` brings an installed one
up to date with its file. `sdk.plugins.uninstall(name)` uninstalls one — asking
the person first — whether or not its files are still there; one that is still
there is unloaded and installed again the next time it loads. Its use is
cleanup the kernel was not sure enough to do itself. `sdk.plugins.list()` says
`installed` for each plugin.

Every plugin found loads at startup unless the person turned it off.
`sdk.plugins.disable(name)` turns one off, bundled ones included: it is
unloaded and stays unloaded through restarts and edits, and `plugins.list()`
says `enabled: false`; `load` and `reload` refuse it (`unavailable`).
`sdk.plugins.enable(name)` turns it back on. Neither leaves the person to
hunt for dependencies. Disabling a plugin stops what needs it too (those are
not turned off: they come back when it does), and the question names them.
Enabling one also turns on the plugins it needs that were turned off, those
they need first; it asks then, naming them, and is free otherwise. Both
answers carry `also`: the names that stopped, or that were turned on. The list
is the kernel's own, in settings.json; a plugin's file is never edited.
Uninstalling a plugin, or deleting its files, takes it off the list, so a
plugin installed again starts on. There is no `autoload` declaration: a
plugin that wants to start off asks the person to turn it off.

**A front end or command shows the person enable and disable, never load
and unload.** Enable and disable are the one on/off switch that lasts; load
and unload last only until the next restart or edit, so offering both leaves
the person with two switches that disagree. `enable` covers what a "load"
button would do: on a plugin that is not turned off it just loads it, asking
the person if its code needs a yes. Keep `load`, `unload` and `reload` for
plugin code, such as a front end retrying a plugin by itself. The console's
`/plugins enable|disable <name>` is the example.

## Where your code runs

Plugins you write run in a **separate process**. A crash, a memory leak or
an endless loop stays inside it, and a call that runs too long (5 minutes for
a call from another plugin unless the plugin sets `timeout`; the plugin's
`timeout` or 1 minute, whichever is longer, up to 10 minutes, for `on_load`; 1 minute by
default for a script) fails with `timeout`. What it was waiting in is cancelled first (a
command, a question); only if it is still running 2 s later is the plugin stopped. Plugins that ship with
the app may run inside Second Brain itself; `subprocess = True` keeps one in
its own process. This does not change what your code may do: what is
allowed is decided per call by the security policy.

**Your methods run concurrently.** Each call into your plugin runs on its own
thread, so two callers can be inside your methods at once. Guard shared
state (a dict you update, a file you rewrite) with a lock, written
`from threading import Lock` (also RLock, Event, Condition, Semaphore,
BoundedSemaphore — the rest of `threading` makes a plugin untrusted; to run
things at once use `sdk.threading`). At most
128 calls run at once per plugin; more are refused with `sdk.Failed` code
`busy` (retryable). Threads share one Python interpreter, so CPU-heavy work
in one plugin uses one core at a time; waiting (network, files, sleeps)
overlaps freely.

Anything a plugin `print`s goes to the Second Brain log, not to the caller:
use `sdk.log` for messages and return values for answers. A script is the
exception — what it prints comes back to whoever ran it (`"printed"`).

## What gets refused, and what to write instead

Checked when the plugin is read — run `sdk.plugins.validate(path)` after
every edit:

| written                                                                                                                                                                | instead                                                                                                 |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `self.sdk`, `x = sdk`, `db = sdk.db`                                                                                                                             | use `sdk` from the method's argument, and write calls out in full                                     |
| `sdk.call("cap.method")`, or any call by a computed name                                                                                                             | write `sdk.cap.method(...)` (for a member chosen at run time: `sdk.kinds.call("tool", name, args)`) |
| `async def` for `on_load` / `on_unload`, a `@capability` or `@policy` method, or a script's `main(sdk, ...)`                                               | a plain `def` (the kernel calls it without awaiting)                                                  |
| importing `kernel.manifest`, `.wire`, `.sandbox`, `.loader`, or anything from `kernel` besides its exported names                                            | `from kernel import Plugin, capability, ...`                                                          |
| `@capability` with no name, or with arguments that are not literals                                                                                                  | `@capability("notes")`, `@capability("pdf", kind="parser", extensions=[".pdf"])`                    |
| `sdk.kinds.call(kind, ...)` with a computed kind                                                                                                                     | the kind in quotes: `sdk.kinds.call("tool", name, args)`                                              |
| `def on_load(self)`                                                                                                                                                  | `def on_load(self, sdk)`                                                                              |
| a method `def go(self, x)` marked `@capability`                                                                                                                    | `def go(self, sdk, x)`                                                                                |
| `__init__` in a plugin                                                                                                                                               | set things up in `on_load`                                                                            |
| `open()`                                                                                                                                                             | `sdk.fs.read` / `sdk.fs.write`                                                                      |
| importing `os`, `pathlib`, `shutil`, `glob`, `tempfile`                                                                                                      | `sdk.fs` (string paths; `posixpath` builds them), `sdk.paths.get`, `sdk.fs.temp`                |
| importing `subprocess`, `multiprocessing`                                                                                                                          | `sdk.proc.run` / `sdk.proc.start`                                                                   |
| importing `socket`, `urllib.request`, `http`, `requests`, `httpx`                                                                                            | `sdk.net.http` to call out, `sdk.net.websocket` for a live connection, `sdk.net.listen` to serve (`urllib.parse` is fine)                    |
| importing `sys`, `logging`                                                                                                                                         | `sdk.log`, `sdk.config.read`                                                                        |
| `eval`, `exec`, `compile`, `__import__`, `globals()`, `locals()`, `vars()`                                                                               | build the value directly (`json.loads`, `ast.literal_eval` for data)                                |
| importing `importlib`, `ctypes`, `inspect`, `gc`, `pickle`, `runpy`, `timeit`                                                                            | —                                                                                                      |
| dunder attributes such as `.__dict__`, `.__globals__`, `.__subclasses__`, and frame attributes (`.gi_frame`, `.f_globals`)                                   | —                                                                                                      |
| reaching a module through another (`shlex.os`, `random._os`, `urllib.request` after `import urllib.parse`), `codecs.open`, `io.open`, `posixpath.exists` | import what you need directly, or use the SDK                                                           |
| `from json import *` (any star import but `from kernel import *`)                                                                                                  | name what you use: `from json import loads, dumps`                                                    |
| a format string whose fields reach internals (`'{0.__init__.__globals__}'.format(o)`)                                                                                | format the values themselves                                                                            |
| changing a shared module (`json.dumps = ...`, through another name too, or its own data: `mimetypes.types_map[...] = ...`, `knownfiles.append(...)`)             | keep your own state                                                                                     |
| `path.read_text()`, `.write_text()`, `.mkdir()`, `.unlink()` on anything but the SDK (`win.fs.mkdir()` on another node is the SDK)                                                                           | `sdk.fs.read`, `sdk.fs.write`, `sdk.fs.mkdir`, `sdk.fs.delete`                                  |
| a single-file plugin or script importing a sibling file                                                                                                                | make it a folder: `plugins/<name>/plugin.py` or `scripts/<name>/main.py` + helpers. A script may import another script: `from scripts.<name> import x` |
| a symlinked plugin file                                                                                                                                                | a real file                                                                                             |

Allowed, with a warning, but **not trusted** — loading the plugin, and calling
into it, needs the user's yes unless those libraries are on the user's allowed
list: libraries outside the
standard library (`numpy`, `PIL`…); standard modules off the validator's
pure list, such as those that do their own I/O or threads (`sqlite3`,
`zipfile`, `asyncio`, `threading`…); and code it can't follow
(`getattr` with a computed name). Prefer the SDK: what you do through it can
be approved; what a library does by itself can't be seen.

A plugin that uses only the pure standard library (`json`, `re`,
`datetime`, `collections`, `dataclasses`, `urllib.parse`… — the list is
`PURE_MODULES` in `kernel/validator.py`), the names `kernel` exports (`Plugin`, `capability`, `policy`, `SDK`, `Denied`, `Failed`, `Handle`, `handle`, `when_closed`) and its own files
is **trusted**: everything it does to the outside world goes through the SDK.
`sdk.plugins.validate(path)` returns `ok`, `trusted` and a `verdict` in words
(`path` is a file, a folder, or a folder's `plugin.py`; a plugin that ships
with the app is trusted as it is).
It also checks the plugin's kinds and members against the definitions on
disk, and reports a kind another plugin already defines: "would fail to
load: the kind 'x' is already defined by 'y'". A member whose kind nobody
defines — usually a misspelt kind — still loads, and is one of the
`warnings`: "nobody defines the kind 'tol'". An error about a declaration
names its line ("notes.py:6: 'timeout' must be ..."); `timeout` or
`memory_mb` written at module level, where a script's go, is refused with
where to put it.

## Approvals

Some calls need the user's approval. The kernel decides, call by call, and
writes the question itself — you can't change what asks:

- **free:** reading files, listing, searching, logging, your own settings,
  writing inside the workspace or the temp folder, and calling another plugin
  whose code the validator trusts.
- **needs approval:** writing anywhere else, any site not on the user's allowed list,
  any command not on it, changing another plugin's settings, stopping the app, and
  running code that uses libraries Second Brain can't see inside (unless the
  user has allowed those libraries). The approval mode in force decides how:
  ask (the default) puts it to the user, lockdown refuses without asking, yolo
  allows without asking, a plugin's mode decides for itself.
- **never:** Second Brain's own files, the user's lists. (Another
  plugin's secret is not refused: it reads only as `"(set)"`. Reading or copying Second Brain's own records —
  settings.json and the like — is refused with `sdk.Denied`, code `protected`.)

When the answer is no, the call raises `sdk.Denied` with a code: `refused`
(the user, or a mode, said no — or the user chose "always deny" for your
plugin and this capability), `lockdown` (refused without
asking — the user's approval mode), `unattended` (nobody was there
to answer — during startup, with no front end, or in work marked unattended — or the kernel stopped while
the question was open; it never waits), `never`,
or `undeclared` (a call your code doesn't show). Catch it like any `sdk.Failed` and carry on without. A yes
covers that one call only. The rules in full: docs/POLICY.md.
