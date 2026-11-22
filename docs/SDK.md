# The Second Brain SDK

*How to write plugins and scripts for Second Brain. Read this before writing
one; then copy `templates/plugin.py`.*

## The model, in one paragraph

Your code cannot act on the world directly. It **asks**: every file it
reads, every request it sends, every command it runs is a call on `sdk`,
and the floor (Second Brain's kernel) decides whether to allow it, does the
work, and hands back the answer — or raises. Everything else — arithmetic,
text handling, your own logic, the pure standard library — runs normally and
costs nothing. Calls on `sdk` are ordinary blocking function calls: no
async, no callbacks.

## What to write

| you need | write | where |
|---|---|---|
| a capability other plugins (and the agent) can call | a **plugin** | `<workspace>/plugins/<name>.py` |
| a plugin with helper files | a plugin **folder** | `<workspace>/plugins/<name>/plugin.py` + helpers beside it |
| a one-off or reusable routine | a **script** | `<workspace>/scripts/<name>.py` |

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
— keyword arguments go to the function, and its return value comes back.
Every script runs in a fresh process. Prefer a script to a shell command:
everything a script does is an SDK call the floor can judge one by one.

A run may take 60 seconds and 4096 MB of memory. A script that needs something
else says so at module level, as plain numbers:

```python
timeout = 300        # seconds one run may take (at most 3600)
memory_mb = 512      # its memory ceiling (64 to 16384)
```

### A plugin

```python
from secondbrain import Plugin, capability


class Notes(Plugin):
    name = "notes"                       # lowercase letters, digits, _
    description = "Search the user's notes."
    requires = []                        # capabilities this can't run without, e.g. ["db"]
    pip = []                             # pip packages it needs, e.g. ["rapidfuzz>=3"]
    settings = {
        "folder": {"default": "notes", "description": "Where the notes live."},
    }
    # optional, shown with their defaults:
    # autoload = True                    # False: not loaded at startup, only by sdk.plugins.load("notes")
    # subprocess = False                 # True: always its own process, even if it ships with the app
    # timeout = 300                      # seconds one call into it may run (at most 3600)
    # memory_mb = 4096                   # its memory ceiling in its own process (64 to 16384)

    def on_load(self, sdk):              # optional: runs when everything in requires is available
        sdk.log.info("notes ready")

    def on_unload(self, sdk):            # optional: release threads or sockets you started
        pass

    @capability("notes")                 # provides notes.search
    def search(self, sdk, query: str, limit: int = 10) -> list:
        """Find notes mentioning the query."""
        hits = sdk.fs.search(query, path=self.settings["folder"], mode="files", limit=limit)
        return hits["results"]
```

- **`@capability("notes")`** puts the method into the capability `notes`;
  other plugins call it as `sdk.notes.search("tax", limit=5)`. One plugin may
  provide several capabilities. The capability name is not the plugin name.
- **`label="search the notes"`** (optional, on `@capability`) says what the
  method does in a few plain words. The user sees it in approval questions
  instead of `notes.search` ("'agent' wants to search the notes: …"), and
  approval modes and front ends receive it too. One line, at most 80
  characters.
- Every method that may use the SDK receives it as its **`sdk`** argument:
  hooks are `(self, sdk)`, provided methods `(self, sdk, ...)`. There is no
  `self.sdk`. Hand it to helper functions as an argument: `save(sdk, row)`.
- **`self.settings`** holds this plugin's settings: declared defaults, with
  any value the user stored on top.
- Declarations are plain literals (the floor reads them without running your
  code). Don't write `provides` or `grants` — the floor works them out.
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

- `sdk.Failed` — anything went wrong: `exc.error` is the message,
  `exc.code` a short reason (`not_found`, `invalid_argument`, `too_large`,
  `timeout`, `unavailable`…), `exc.retryable` whether trying again later
  could work.
- `sdk.Denied` — the user or the security policy said no. It is a kind of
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

List a capability in `requires` only if the plugin can't work at all
without it; the floor then loads the plugin only once it is available.

**Write every call out** as `sdk.<capability>.<method>(...)` (or
`sdk.call("cap.method", ...)` with a literal name). The floor reads your code
to learn which calls it makes, and that list is what approval covers; a call it
can't see is refused. So don't store `sdk` or parts of it in variables, and
don't build method names at run time.

## The built-in calls (syscalls)

Relative paths are in the agent workspace.

### Files — `sdk.fs`
```python
sdk.fs.read(path) -> str                     # UTF-8, undecodable bytes replaced; up to 10 MB
sdk.fs.read_bytes(path, offset=0, length=0) -> bytes   # anything not text; windows for big files
sdk.fs.write(path, data, mode="overwrite")   # or mode="append"; makes missing folders
sdk.fs.write_bytes(path, data, mode="overwrite")
sdk.fs.stat(path) -> {path, name, is_file, is_dir, is_symlink, size, mtime}   # raises not_found
sdk.fs.exists(path) -> bool
sdk.fs.list(path=".", glob="*", recursive=False, files_only=False, details=False,
            sort="name", limit=1000) -> {root, entries, truncated, scan_truncated}
sdk.fs.search(pattern, path=".", glob="", regex=False, mode="content",
              case_insensitive=False, multiline=False, context_lines=0, limit=100)
             -> {root, mode, results, truncated, scan_truncated, skipped_binary, skipped_large}
sdk.fs.move(src, dst, copy=False)             # to exactly dst; replaces a file there, refuses a folder
sdk.fs.delete(path)                          # a file, or a folder and everything in it; a link, not its target
sdk.fs.mkdir(path, exist_ok=True)            # only for a folder that must exist while empty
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
             parse=None, to_file=None, max_bytes=None)
    -> {status, body, headers, truncated}
```
An HTTP error status (404, 429…) is an answer, not a failure — check
`status`. Only "no reply at all" raises (`timeout`, `unreachable`; both
retryable). `json=` sends a JSON body; `parse="json"` decodes the reply
into `body`. Redirects come back as answers (`headers["location"]`): call
again to follow one. **Downloads**: `to_file=path` streams the reply to disk
(any size up to the user's limit) and answers `{status, path, bytes,
content_type, final_url, ...}`; redirects within the same host are followed.
Credentials: put the handle from `sdk.config.read("secret_...")` in a header,
the query or the body; the floor swaps in the real value on the way out (never
into the host). `headers` may not set Host, Content-Length or Transfer-Encoding.

### Commands — `sdk.proc`
```python
sdk.proc.run(argv, timeout=120, cwd=None, shell=None) -> {code, stdout, stderr, command, truncated}
sdk.proc.start(argv, cwd=None, shell=None, label="") -> {id, pid, command, label, log, running, code}
sdk.proc.status(id=None, tail=4000)          # one process (+ output tail), or a list of yours
sdk.proc.stop(id) -> {id, code, stopped, log}
```
`argv` is a list run directly, with no shell. For pipes or `&&`, pass a
string and `shell="default"`. Commands that only look — `git status`,
`git log`, `git diff`, `ls`, `cat notes.txt`, `wc`, `head` — run without
asking. Anything else asks the user, who can answer "always" for that command
(`git push`, `make`); on a line with several commands every one of them must
be read-only or allowed. Three things always ask and can't be always-allowed:
a shell or interpreter (`sh -c`, `python x.py`, `env`, `xargs`, `sudo`), a
program given by its path, and a line using redirection (`>`), `$VAR`,
`$(...)`, backticks or a backslash — write files with `sdk.fs.write` instead
of `>`, and prefer plain commands joined by `&&` or `|`. A command that
names one of Second Brain's own files always asks. Commands get Second
Brain's environment minus variables that look like credentials (the desktop's own — DISPLAY, WAYLAND_DISPLAY, XAUTHORITY, DBUS_SESSION_BUS_ADDRESS, XDG_*, LC_*, SSH_AUTH_SOCK, GPG_AGENT_INFO — are kept). A started
process's output goes to its `log` file, which begins with a header the floor
writes (`$ command`, `# cwd: ...`); once stopped with `proc.stop` a process
is forgotten, so `proc.status(id)` then says `not_found`. Reach for a script before a command:
a command is a program the floor can't see into.

### Scripts — `sdk.scripts`
```python
sdk.scripts.run(path, entry="main", **kwargs)   # runs entry(sdk, **kwargs) in a fresh process, returns its value
sdk.scripts.run(path, wait=False, **kwargs)     # starts it in the background: {id, script, started}
sdk.scripts.collect(ids=None, timeout=None)     # [{id, script, state, ok, value, error}] for background runs
sdk.scripts.stop(id)                            # cancels one; returns its report, state "cancelled"
sdk.scripts.list()                              # [{name, tree, path, functions, doc, error}]
```
Background runs are how several scripts work side by side:

```python
ids = [sdk.scripts.run("analyse.py", wait=False, doc=d)["id"] for d in documents]
for report in sdk.scripts.collect(ids):         # waits for all of them
    if report["ok"]:
        sdk.log.info(report["value"])
```
`state` is `"running"`, `"done"`, `"failed"` or `"cancelled"`; `value` is what a
done script returned; `error` is `{kind, message, code}` otherwise.
`collect()` with no ids takes every background script you started.
`timeout=None` waits until each has ended (its own `timeout` bounds that),
`timeout=0` only looks: one still running comes back as `"running"` and can be
collected again. A finished result is handed over once, then forgotten — asking
for its id again is `not_found`. You can only collect or stop scripts you
started, at most 16 of yours run in the background at once (more: `busy`, try
again), and a restart forgets them. A background script is judged exactly like
one you wait for: it asks the same questions and is refused the same things.
`entry` and `wait` belong to `run`, so a script can't take keyword arguments
with those names.

### Settings and secrets — `sdk.config`, `sdk.secrets`
```python
sdk.config.read("max_results")               # your own setting
sdk.config.read("notes.max_results")         # another plugin's; "floor.max_download_mb" the floor's
sdk.config.read()                            # all of yours
sdk.config.write("max_results", 25)
sdk.secrets.reveal("secret_api_key")         # plaintext, for libraries that open their own connections
```
A setting whose name starts with `secret_` is a credential: `config.read`
returns a handle (`"<secret:notes.secret_api_key>"`), never the value. Pass the
handle to `sdk.net.http` and the floor substitutes the value. Use
`secrets.reveal` only when a library does its own networking. Only the plugin
that declared a secret may send its handle or reveal it — not even a plugin it
calls.

### Everything else
```python
sdk.log.info(message)                        # also debug, warning, error — into the Second Brain log
sdk.paths.get(name)                          # workspace, scripts, plugins, temp, data, installed,
                                             # bundled, python (use it for pip), platform
sdk.plugins.list()                           # every plugin: its state, and why if it isn't running
sdk.plugins.describe(name)                   # its capabilities, methods and their parameters
sdk.plugins.validate(path)                   # check a plugin before it is loaded; changes nothing
sdk.plugins.load(name)                       # load a pending or failed plugin
sdk.plugins.unload(name)                     # unload it (what needs it unloads first); stays unloaded
sdk.plugins.reload(name)                     # unload, then load
sdk.app.shutdown()                           # unload everything and stop Second Brain; always asks
sdk.app.restart()                            # ...and start it again; always asks
sdk.approvals.modes()                        # the approval modes: lockdown, ask, yolo, and any a plugin offers
sdk.approvals.mode()                         # the person's choice; it outlasts a restart
sdk.approvals.set_mode(name)                 # ask and lockdown: free; yolo or a plugin's mode: asks the person
sdk.approvals.in_force()                     # [{mode, why}]: every mode governing your own work now
sdk.dialog.ask(title, body="", type="text")  # ask the person; the answer, or None. See "Asking the person"
sdk.dialog.approve(reason)                   # yes or no from the person: True / False; grants nothing
sdk.info.list()                              # every method you can call now: [{name, provider, summary}]
sdk.info.describe("fs.read")                 # its parameters, return type and docs; or "fs" for all of fs
sdk.available()                              # the methods you can call right now
```

## Offering an approval mode

When a request needs approval, the approval mode decides how it is answered.
The floor has three — lockdown, ask (the default), yolo — and a plugin may
offer more:

```python
from secondbrain import Plugin, approval_mode

class Careful(Plugin):
    name = "careful"

    @approval_mode("careful")
    def careful(self, sdk, question):
        """Allow writes inside /tmp; ask the person about the rest."""
        if question["call"] == "fs.write" and question["args"]["path"].startswith("/tmp/"):
            return True                   # allow
        return None                       # ask the person (False: refuse)
```

The method is written `(self, sdk, question)` and answers True, False or
None; its docstring is what the person sees when choosing. `question` is
plain data with everything needed to decide, in two forms: `text`, one plain
sentence for a person or a language model ("'helper' wants to run a
command: git push origin main"), and `label` ("run a command"); and for a
deterministic rule `call` ("proc.run"), `capability`, `args` (the
arguments by name), `caller` (name, tree, trusted, description), `chain`,
`title`, `detail`, `options`, `grant` (what an "always" would cover),
`person` and `mode`. Offering a mode is
free; choosing it with `sdk.approvals.set_mode("careful")` always needs the
person's permission. One plugin per mode name. Nothing the method does itself
may ask the person.

## Asking for a stricter mode

A plugin can ask that its own work, and everything it calls, also run under
a mode of its choosing, besides the one the person chose:

```python
class Subagents(Plugin):
    name = "subagents"
    min_approval_mode = "lockdown"    # or "ask", or a mode a plugin offers ("careful")
```

`"lockdown"`: nothing started by this plugin ever asks the person; whatever
needs approval is refused. `"ask"`: nothing it starts is allowed without the
person. A plugin's mode: that mode must agree too. Every mode in force — the
person's and each plugin's in the chain — answers a request (no, ask the
person, yes) and the strictest answer wins, so this can only tighten, and a
plugin further down the chain cannot loosen it. `sdk.approvals.in_force()`
lists what governs your work right now, and where each comes from.

## Judging your own methods

A method can come with a rule the floor runs before it — your plugin's own
policy, written the way the built-ins' are:

```python
from secondbrain import Plugin, capability, policy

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

`request` is plain data: `args`, the call's arguments by name; `caller`,
who is asking (`name`, `tree`, `trusted`, `description`, and `chain` such as
`"user → agent → notes"`); and `standing`, the user's standing answers for
this method, `{"allow": [...], "deny": [...]}` — grants in your policy's own
words, `"*"` for the whole method. Answer `None` for free,
`sdk.ask(title, detail, grant=[...])` when the user should decide — `grant`
names what an "Always allow …" or "Always deny …" would cover from now on
(the floor matches those exactly; cover more, like subfolders, in your own
code); leave it out to offer the whole method ("Always allow
notes.delete"); pass `always=False` to offer no "always" at all — or
`sdk.never(reason)`. The user's "always" answers hold for every plugin that
calls the method.

The floor runs the policy in your plugin, **read-only**: it may call the
reading built-ins (`fs.read`, `fs.list`, `fs.exists`, `config.read`,
`paths.get`, `info`, `plugins.list`, `log`) and nothing else — a write, a
command, a request, a dialog or another plugin's method is refused with
`read_only`. It has 10 seconds. If it raises, is late or returns something
that is not an answer, the user is asked instead. A policy can only add
questions or refusals on top of the floor's own judgement; it can't loosen
anything. Calls the user makes directly are not judged by it. One policy per
method, named by the full method name, written `(self, sdk, request)`, with
no other decorator; a policy method is not itself callable through the SDK.
The floor's own fs, net, proc, config, secrets, app and approvals are
written with the same decorators and receive the same request, so
floor/syscalls/fs.py shows the contract you are writing to.

## Asking the person

```python
folder = sdk.dialog.ask("Which folder?", "Where the export should go.", default="exports")
fmt = sdk.dialog.ask("Format", type="choice", options=["md", "txt"])    # or [{"answer": "md", "label": "Markdown"}]
n = sdk.dialog.ask("How many?", type="integer", default=10)            # also "boolean", "number"
if sdk.dialog.approve("Email the summary to Ann?"):
    ...
```

`dialog.ask` returns the person's answer, or None if nobody answered within
five minutes. `dialog.approve` is an approval like any other — the approval
mode in force answers it: ask puts it to the person (True for Allow, False
for Deny or no answer), lockdown is False without asking, yolo is True — but
it grants nothing: a call that needs approval still asks for itself. Asking
is free but needs someone there: with nobody to answer (startup, no front
end) it raises `sdk.Denied` with code `unattended` at once, and under
lockdown `dialog.ask` raises `lockdown`.

## Answering dialogs

A plugin that puts questions in front of the person — a chat window, a
phone app — marks one method `@dialog`. The floor sends it every dialog
(approvals included) at the same time as every other answerer, and takes the
first answer:

```python
from secondbrain import Plugin, dialog

class Window(Plugin):
    name = "window"

    @dialog
    def show(self, sdk, d):
        if d["kind"] == "cancel":         # someone else answered d["id"]: take it down
            return None
        ...                               # show d["title"], d["body"]; d["type"] is choice,
        return answer                     # boolean, text, number or integer; a choice's
                                          # answer is one of d["options"][i]["answer"]
```

`d` holds `kind` ("approval" or "input"), `id`, `title`, `body`, `type`,
`options`, `default` and `detail`. **Show the person `title`, `body` and
the options' `label`s** — they are written to be read as they are (the body
of an approval is the plain sentence, "'helper' wants to run a command: git
push origin main", and who started it). `detail` is for your code, not for
the screen: for an approval, the whole request as an approval mode receives
it (`text`, `label`, `call`, `args`, `caller`, `chain`, `grant`, …); for a
question, who asks. Return None to leave the dialog to the others. An answer that does not fit the type is ignored. One
`@dialog` method per plugin.

## Objects: handles and streams

Live objects (an open document, a client, a model) can't cross between
processes, and don't need to: keep them and hand out references.

```python
from secondbrain import Plugin, capability, handle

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
for word in sdk.pdf.words(doc):                   # items arrive in batches
    if word == "Total":
        break                                     # stops the provider; its finally runs
```

Items travel in batches of 64, so a provider runs ahead of its reader by up
to a batch before a `break` reaches it: don't give each item a side effect.

A handle works only with the plugin that made it, and dies when that plugin
stops.

## When your plugin loads

Save a plugin into the workspace's plugins folder and Second Brain notices
within a second or two: it validates the file, starts it in its own process,
runs `on_load`, and its capabilities become callable. Save it again and it is
reloaded, together with the plugins that require it. Delete it and it is
unloaded. Nothing needs restarting.

`sdk.plugins.list()` tells you where each plugin stands:

| state | meaning |
|---|---|
| `active` | loaded; its capabilities can be called |
| `pending` | not running yet; `error` says what it waits for — a capability in `requires` that no active plugin provides, or the user's approval for a library |
| `failed` | the file was refused (`error` has the validator's message) or `on_load` raised; fix the file and it is tried again |
| `loading`, `unloading` | on its way |

A plugin loads only when everything in its `requires` is provided by an
active plugin, and unloads when one of those goes away — so inside your
methods the capabilities you require are always there. After writing or
editing a plugin, check `sdk.plugins.list()` before relying on it.

## Where your code runs

Plugins you write run in a **separate process**. A crash, a memory leak or
an endless loop stays inside it, and a call that runs too long (5 minutes for
a call from another plugin unless the plugin sets `timeout`, 1 minute for
`on_load` and, by default, for a script) is stopped. Plugins that ship with
the app may run inside Second Brain itself; `subprocess = True` keeps one in
its own process. This does not change what your code may do: what is
allowed is decided per call by the security policy.

**Your methods run concurrently.** Each call into your plugin runs on its own
thread, so two callers can be inside your methods at once. Guard shared
state (a dict you update, a file you rewrite) with a lock, written
`from threading import Lock` (also RLock, Event, Condition, Semaphore,
BoundedSemaphore — the rest of `threading` makes a plugin untrusted). At most
128 calls run at once per plugin; more are refused with `sdk.Failed` code
`busy` (retryable). Threads share one Python interpreter, so CPU-heavy work
in one plugin uses one core at a time; waiting (network, files, sleeps)
overlaps freely.

Anything you `print` goes to the Second Brain log, not to the caller. Use
`sdk.log` for messages and return values for answers.

## What gets refused, and what to write instead

Checked when the plugin is read — run `sdk.plugins.validate(path)` after
every edit:

| written | instead |
|---|---|
| `self.sdk`, `x = sdk`, `db = sdk.db` | use `sdk` from the method's argument, and write calls out in full |
| `sdk.call(name)` with a computed name | write `sdk.cap.method(...)` |
| `async def` for `on_load` / `on_unload`, a `@capability`, `@approval_mode` or `@dialog` method, or a script's `main(sdk, ...)` | a plain `def` (the floor calls it without awaiting) |
| importing `secondbrain.manifest`, `.wire`, `.box`, `.loader`, or anything from `secondbrain` besides its exported names | `from secondbrain import Plugin, capability, ...` |
| `@capability` with no name, or with extra arguments | `@capability("notes")` |
| `def on_load(self)` | `def on_load(self, sdk)` |
| a method `def go(self, x)` marked `@capability` | `def go(self, sdk, x)` |
| `__init__` in a plugin | set things up in `on_load` |
| `open()` | `sdk.fs.read` / `sdk.fs.write` |
| importing `os`, `pathlib`, `shutil`, `glob`, `tempfile` | `sdk.fs` (string paths; `posixpath` builds them), `sdk.paths.get`, `sdk.fs.temp` |
| importing `subprocess`, `multiprocessing` | `sdk.proc.run` / `sdk.proc.start` |
| importing `socket`, `urllib.request`, `http`, `requests`, `httpx` | `sdk.net.http` (`urllib.parse` is fine) |
| importing `sys`, `logging` | `sdk.log`, `sdk.config.read` |
| `eval`, `exec`, `compile`, `__import__`, `globals()`, `locals()`, `vars()` | build the value directly (`json.loads`, `ast.literal_eval` for data) |
| importing `importlib`, `ctypes`, `inspect`, `gc`, `pickle`, `runpy`, `timeit` | — |
| dunder attributes such as `.__dict__`, `.__globals__`, `.__subclasses__`, and frame attributes (`.gi_frame`, `.f_globals`) | — |
| reaching a module through another (`shlex.os`, `random._os`), `codecs.open`, `io.open` | import what you need directly, or use the SDK |
| changing a shared module (`json.dumps = ...`) | keep your own state |
| `path.read_text()`, `.write_text()`, `.mkdir()`, `.unlink()` on anything but the SDK | `sdk.fs.read`, `sdk.fs.write`, `sdk.fs.mkdir`, `sdk.fs.delete` |
| a single-file plugin importing a sibling file | make it a folder plugin |
| a symlinked plugin file | a real file |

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
`PURE_MODULES` in `floor/validator.py`), the names `secondbrain` exports (`Plugin`, `capability`, `approval_mode`, `dialog`, `SDK`, `Denied`, `Failed`, `Handle`, `handle`) and its own files
is **trusted**: everything it does to the outside world goes through the SDK.
`sdk.plugins.validate(path)` returns `ok`, `trusted` and a `verdict` in words.

## Approvals

Some calls need the user's approval. The floor decides, call by call, and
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
- **never:** Second Brain's own files, the user's lists, another
  plugin's secrets. (Reading or copying Second Brain's own records —
  settings.json and the like — fails with `sdk.Failed`, code `protected`.)

When the answer is no, the call raises `sdk.Denied` with a code: `refused`
(the user, or a mode, said no — or the user chose "always deny" for your
plugin and this capability), `lockdown` (a mode in force refuses without
asking — the user's choice, or a plugin's `min_approval_mode`), `unattended` (nobody was there
to answer — during startup, or with no front end; it never waits), `never`,
or `undeclared` (a call your code doesn't show). Catch it like any `sdk.Failed` and carry on without. A yes
covers that one call only. The rules in full: docs/POLICY.md.
