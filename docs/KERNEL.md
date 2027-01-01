# The kernel

The *kernel* is the part of Second Brain that plugins cannot replace: the plugin
contract, the SDK, the boxes code runs in, the security policy, and the
loading and unloading of plugins. Everything else — conversations, the agent loop, the REPL, the
LLM backends, tools — is a plugin that stands on it.

This is the map. SDK.md is the plugin author's reference and POLICY.md the
security policy in full; the tests pin the details (tests/README.md).

Sources: Henry's spec and messages; the old Second Brain code; Cordis, the
DeepSeek Harness, and the paper Cordis is based on.

Contents:

1. Vocabulary
2. The plugin contract
3. The SDK and the syscalls
4. Boxes: the two kinds, loading, calls, handles and streams, scripts
5. The security policy
6. Loading and unloading plugins: the registry, the watcher, the lifecycle
7. Undo: unload only
8. Folder layout
9. The bundled plugins
10. Limits: every fixed number, and where it lives
11. Not done yet

## 1. Vocabulary

| word | meaning |
|---|---|
| **plugin** | a Python file (`plugins/notes.py`), or a folder whose entry is `plugin.py` with helper files beside it, holding one class that subclasses `Plugin`. It has a `name`, settings, the capabilities it **requires**, and the capabilities it **provides**. |
| **capability** | a named set of methods, e.g. `db`. Not the plugin's name: the plugin `database` may provide `db`, and other plugins require `db`. |
| **method** | one callable of a capability, written `db.write` and called as `sdk.db.write(...)`. |
| **kind** | a label on a method saying what it is for (`kind="tool"`); a plugin, or the kernel, defines a kind and its members are listed and called through `sdk.kinds`. |
| **SDK** | the object every plugin method receives as its `sdk` argument. Every call on it goes out of the box to the kernel. |
| **tags** | a few named values (`conversation`, `turn`) that ride a chain of calls: set for a block with `sdk.scope(...)`, read with `sdk.context`; `sdk.caller` names the calling plugin. The kernel carries them and reads none. |
| **grants** | every method a plugin's files call through the SDK, found by the kernel in the source, plus `kind:tool` for every kind it reaches through `sdk.kinds`. A call that would need approval must be among them. |
| **box** | where one plugin (or script run) executes: a child process, or — for code that ships with the app — inline in the kernel. See §4. |
| **dispatch** | the single path every SDK call takes: find the provider, ask the policy, run it. |
| **security policy** | judges every call — free, ask or never — from its arguments, the chain, the code that will run and the user's standing grants. Every capability's rule is a `@policy` beside its method, the built-ins' and a plugin's own alike; a plugin's policy can only tighten. See §5 and POLICY.md. |
| **lifecycle** | loads a plugin once everything it requires is provided and unloads it when something it requires disappears. See §6. |

## 2. The plugin contract

```python
from kernel import Plugin, capability

class HealthTracker(Plugin):
    name = "health_tracker"
    description = "Track daily health numbers."
    requires = ["db"]                  # capabilities; loading waits for them
    pip = []                           # pip packages to install first
    settings = {"units": {"type": "string", "default": "metric", "description": "metric or imperial"}}

    def on_load(self, sdk): ...        # runs once everything in requires is provided
    def on_unload(self, sdk): ...      # release threads/sockets before the plugin goes

    @capability("health")              # provides health.log_steps
    def log_steps(self, sdk, day: str, steps: int) -> None:
        sdk.db.write("INSERT INTO health_tracker_steps VALUES (?, ?)", [day, steps])

    @capability("health")              # provides health.summary
    def summary(self, sdk, days: int = 7) -> str:
        rows = sdk.db.query("SELECT * FROM health_tracker_steps LIMIT ?", [days])
        try:
            return sdk.charts.draw(rows=rows)      # optional: called, not required
        except sdk.Failed:
            return str(rows)

    @capability("health", kind="tool", label="log a weight")   # a member of the kind "tool"
    def log_weight(self, sdk, day: str, kg: float) -> None:
        """Record a weight.

        Args:
            day: the date, YYYY-MM-DD
            kg: the weight in kilograms
        """
        sdk.db.write("INSERT INTO health_tracker_weight VALUES (?, ?)", [day, kg])
```

The SDK arrives as an argument — Henry's choice, so an agent writing a plugin
can see where it comes from. Helpers that need it are handed it:
`save(sdk, row)`. A method run on a thread (`sdk.threading.start("_poll")`) is handed it too.

The kernel reads all of this by parsing — it never imports plugin code outside a
box. `kernel.manifest.read(path)` gives `requires`; `provides` (from the
`@capability` marks); `methods` with their parameters, return annotation,
docstring, `kind` and `meta`; `kinds` (the kinds it defines); `files` (every file reached by relative import, with its sha256);
`grants`; `policies`; and the other declarations (`pip`, `settings`, `hooks`,
`subprocess`, `timeout`, `memory_mb`, `storage`, `pre_approve`).

Rules, each refused with a message naming the file and line:

1. One `Plugin` subclass in the entry file, subclassing `Plugin` directly;
   `name` is a lowercase literal. No overriding `__init__` (use `on_load`).
2. Declarations are literals. `pip` entries are package names with optional
   versions — no flags, no URLs. Settings need a JSON-shaped `default`.
3. `provides` and `grants` are never written; the kernel works them out. A
   plugin may not require what it provides.
4. Every provided method says its capability, `@capability("db")`, and may
   add `label=`, `kind=` and, with a kind, the keywords that kind declares —
   nothing else; safety is the kernel's. (A typo such as `"bd"` makes a second
   capability; `sdk.plugins.list()` shows each plugin's `provides`.) Mark
   methods on the plugin class itself: a `@capability` on a mixin or other
   base class is ignored without a word.
   A **kind** is a label saying what a method is for (`kind="tool"`), so the
   plugin that cares can list the members and call one chosen at run time
   (`sdk.kinds.list("tool")`, `sdk.kinds.call("tool", name, args)`, with the
   kind a literal). A plugin defines kinds in a literal `kinds` attribute:
   a description, fixed parameter names or a set of methods, the keywords
   members may give, and whether it is closed (only the definer calls). The
   kernel defines three closed kinds: `approval_mode`, `dialog` and `repl`.
   Members are checked against their kind at load. `kinds` is reserved as a
   capability name and as a class attribute. The reference: SDK.md, "Kinds".
5. Hooks are `on_load`, `on_unload`, `on_install` and `on_uninstall`, each
   `(self, sdk)`: steps the kernel waits on, whose failure matters. What a
   plugin is only told about is an **observer**, `@observe("fs.write",
   "plugins", ...)` on `(self, sdk, event)`: it hears calls (`"fs.*"`, `"*"`)
   and the kernel's events `"plugins"` (§6) and `"settings"` (its own, changed
   from outside) after the fact, and its answer is ignored (§4, "Calls";
   SDK.md, "Observing"). Provided methods start `(self, sdk, ...)`; no other
   decorators, no `*args`, not async; defaults are JSON literals (arguments
   cross as JSON; `**kwargs` is fine).
6. The SDK is the name `sdk`: `sdk.<capability>.<method>(...)`, `sdk.Failed` /
   `sdk.Denied` / `sdk.available()`, or handed to a function. It can't be
   stored, assigned or renamed, and there is no `self.sdk` — each would hide a
   call from the grants list.
7. A single-file plugin imports no sibling files; a folder plugin's relative
   imports stay inside its folder. No symlinks. A script follows the same
   rule: one file, or a folder holding `main.py` with helpers beside it.

Errors plugins see: `sdk.Failed` (`.error` message, `.code` reason such as
`unavailable`, `timeout`, `invalid_argument`) and `sdk.Denied`, a kind of
`Failed` — `except sdk.Failed` catches both; catch `sdk.Denied` first to tell a
refusal apart.

Settings: the box gives the plugin `self.settings` — declared defaults, with
stored values (the kernel's `settings.json`) on top, then any values passed
when it is opened. A stored value that does not fit its declaration (edited by
hand, or the declaration changed) is passed over for the default, with a
warning in the log, so a plugin sees only values that fit (after Cordis, which
checks a config against its schema each time it is resolved). settings.json
holds only values other than the default: writing the default removes the key,
and nothing is written at install, so a default a plugin changes is followed by
everyone who left it alone.

## 3. The SDK and the syscalls

`sdk.db.write(...)` sends the call "db.write" to the kernel (§4 says how) and
returns its result or raises.
Arguments may be positional or keyword. A method that `yield`s returns a stream
the caller iterates; `handle(obj)` returns a reference (§4, "Objects").

Some capabilities are provided by the kernel itself — the **syscalls**, in
`kernel/syscalls/`, one module per capability — and look exactly like plugin
ones to plugin code. They are always there and no plugin may provide one of
the same name. Each receives a **Caller** from the kernel (who is asking, and
through which chain), so a plugin can't act under another's name. They are
the only doors to the outside world: `log`, `fs`, `net.http` / `websocket` / `listen`, `proc`,
`scripts`, `config`, `paths.get`, `plugins`, `app.shutdown` /
`restart` / `update`, `info`, `approvals`, `dialog`, `kinds`, `timers`, `threading`,
`terminal` — plus `stream.next` / `close`, which the SDK calls itself. The
reference: [SDK.md](SDK.md).

`timers` is the kernel's clock: `sdk.timers.every(seconds, "_poll")` starts
a kernel thread that calls one of the plugin's own methods (private ones
included) every so often, each tick a call into its box under the chain
"plugin → name"; a plugin's timers go when it unloads.
`threading` runs a plugin's own methods on kernel threads:
`sdk.threading.start("_fetch", {...})` is one more call into the plugin's
box on the chain of the call that started it, and `join(ids)` collects the
results; a plugin's threads are forgotten when it unloads. Each thread adds a
`Cancel` flag to its chain (security.py), among the clocks, so every call
beneath it carries it, across boxes; `threading.cancel(id)` sets it, and so
does closing a stream, for the read inside its generator (handles.py). The
clock of every call into a box (`_Call`, boxes.py) is one too: `Box.stop`
sets it on every call in flight before it waits `STOP_GRACE` for them, so
quitting or reloading does not wait out a command a tool is in. Only the
calls that wait check it: `proc.run`, a dialog, `join`, and a script's run,
whose process is ended (one process per run). Dispatch never does, so
cleanup after a cancel can still use the SDK. A syscall that
yields (`net.http(stream=True)`, `net.websocket`, `proc.read`) answers a stream the kernel itself owns.
`net.websocket` (`syscalls/websocket.py`) is a WebSocket client on the
standard library's socket and ssl: the kernel holds the socket, the stream
reads it, and `net.send` writes to it from any thread under one lock. A pong
is never waited for: the reader leaves it, and whoever holds the lock sends
it on its way out, so a sender stuck on a server that is busy writing cannot
stop the read that would unstick it. A plugin's connections close when it
unloads or dies (`Net._drop`).
`net.listen(port, "_handle")` is the way in (`syscalls/listen.py`): the
kernel binds 127.0.0.1:port itself, with the standard library's threaded
HTTP server (one thread accepting, one per connection), and each request is
a call into the plugin's box, whose return value is the reply, under the
chain "user → name" for a plugin in the bundled or installed tree (a front
end: the request is the person's own work) and "plugin → name" for a
workspace plugin. A reply left open (`"stream": True`) is a socket the
kernel keeps, named by an id only its plugin can `send` to or `close`:
that is how server-sent events are served. A WebSocket the handler answers
101 stays on its connection's thread, which reads its frames
(`websocket.py`, unmasked the other way round) and calls the handler with
`{opened}` once it may be written to, then once a message, in order; it is
registered with the client's sockets, so `net.send` and `net.close` reach it
by its id. A plugin's listeners stop when it
unloads or dies (`Net._drop`, from `withdraw`), before its box stops.
Everything else (the database, conversations) is a plugin, most of them
bundled with the app (§9).

`sdk.node("Windows")` is the SDK of another Second Brain. The kernel knows
nothing of other computers: each call on it is sent as
`network.call("Windows", method, args, kwargs)` to whichever plugin provides
`network` (the bundled one: [NETWORK.md](NETWORK.md)), and the reader records
that one grant, since what is called there is judged there. On the other side
that plugin makes the call with `plugins.call(method, args, kwargs)`, the only
way to call a method by its name. Its `by` puts in the chain's root who started
the work, so a question reads "started by the computer Mac Mini, through network". Only a plugin in the bundled tree may use
it, and the call is judged as if its code had written it out.

Tags ride the chain, not the arguments, for three reasons: every plugin in
between would otherwise have to pass them on, and one that forgot would blind
everything beneath it; a tool's parameters are the model's schema, so a
context parameter would show up there; and scripts, timer ticks and dialogs
have no arguments to pass it through. `sdk.caller` is on the chain for a
stronger reason: it is the kernel's word, so the database can trust it to say
whose table a statement touches.

## 4. Boxes

A **box** is where one plugin (or one script run) executes, with an SDK, so
that everything its code does through the SDK comes back to the kernel as a
call the kernel can check. Code: `kernel/boxes.py` (the kernel's side),
`kernel/sandbox.py` (the inside), `kernel/wire.py` (the messages between
them, described in its docstring), `kernel/loader.py`, `kernel/dispatch.py`,
`kernel/handles.py`, `kernel/validator.py`.

### Using them

```python
from kernel.boxes import open_plugin, run_script
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel import manifest

d = Dispatcher(answerer=ask_the_user)                # answerer(Dialog) -> "once" | "always" | "never" | "no" (dialog.question has the details)
box = open_plugin(manifest.read(path), d)            # start, on_load, then its capabilities are callable
box.call("hello.greet", ["Henry"], chain=Chain("user"))
box.stop()                                           # hide, let calls finish, on_unload, end
run_script(path, d, kwargs={"n": 21})                # main(sdk, n=21) in a fresh process: {"value": ..., "printed": ...}
```

### Two kinds, one interface

| kind | what | used for |
|---|---|---|
| process | a child `python -I` talking JSON lines over pipes | everything the app didn't ship; any code the validator says needs one; every script |
| inline | the same loader and SDK in the kernel's own process | every plugin in the app's own `bundled/` tree, unless it sets `subprocess = True`: bundled code is trusted as it is, whatever it imports (the trusted/untrusted split is for the workspace and installed trees) |

Both run the same loader, give the code the same SDK, send every call through
the same `dispatch()`, and JSON-normalise every value — with the same size
limit and errors — so a plugin behaves identically wherever it runs.

**What a process box buys** (measured and tested): a crash, a memory leak or a
runaway loop stays inside it (the memory ceiling, `memory_mb`, is applied on
Linux only); it can be killed (threads can't); a hung call times out;
C-library output can't corrupt the kernel; it starts with a clean environment (no API keys in `os.environ`) and can't import kernel code by
default. Cost, as measured on the build machine: ~150 µs per call (inline
~12 µs), ~100 ms to start plus its own imports, ~20 MB idle. What a call
costs between plugins on Windows, and with data in it, is under "Speed" below.

**What it does not buy, by design: a security wall.** The child runs as the
same user; a determined plugin can read the kernel's environment from
`/proc`, write to the data folder and re-import kernel code. Henry,
2026-11-20: boxes "are there to provide system resource containerization, not
prevent filesystem access. The entire role of that goes to the security
policy" — fine-grained rules on every SDK call, rather than one broad OS
container.

So trust in `bundled/` is only as good as that folder's write permissions: a
plugin that wrote a file there would have it loaded inline and trusted. That
is why the validator refuses `open()` and the like in plugin code, and why
code it cannot see inside needs approval before it runs (POLICY.md §3). The
validator is a linter for honest code written in a hurry; what limits someone
determined to hide things is the process box and the checks made when each
call is dispatched.

A timeout kills the provider's whole process, so one caller's runaway call
stops that plugin for every caller; it then steps aside and the lifecycle
starts it again (§6, "The states").

**Inline means trusted.** Inline code shares the kernel's memory; a
validator-clean inline plugin can reach the kernel's objects (through stack
frames) and run a shell (`posix.system`). So inline is only for code that
ships with the app. It also shares the kernel's one interpreter lock, so a
CPU-heavy inline plugin slows every call in the app; give such a plugin
`subprocess = True` and it gets its own process and core.

### Loading a box

1. `manifest.read` parses the plugin and every file it reaches by relative
   import, and records each file's sha256. Symlinks are refused.
2. `open_plugin` re-reads those files, checks the hashes, and runs the validator
   on exactly those bytes. The validator is an allow-list, like the old
   Second Brain's: it refuses what the SDK has a way for (`open`, `os`,
   `subprocess`, `socket`…, naming the SDK call to use) and interpreter
   internals (`exec`, `eval`, `importlib`, `__globals__`, frames…); it
   warns, marks the code untrusted and requires a process for libraries
   outside the stdlib, stdlib modules off its pure list (`sqlite3`,
   `threading`…) and code it can't follow; everything else is trusted.
   Which tree the files are in decides whether trusted code runs inline,
   judged without following links.
3. The box creates package `box_<name>_<n>` over the listed files only. Each
   file is executed from the bytes just hashed; an edited or unlisted file is
   refused. A relative import can reach the plugin's own files and nothing else.
4. The box finds the plugin class, checks it provides exactly the methods the
   manifest says, creates it with its settings, and reports ready. Then
   `on_load` runs — allowed the plugin's own `timeout` (up to 10 minutes), or 60 s
   when that is longer — and only then are its capabilities callable.

### Calls

- Every SDK call — a syscall, another plugin's capability, reading a stream —
  arrives at `Dispatcher.dispatch(chain, method, args, kwargs)`. The chain says
  who started it and which plugins it passed through; the kernel sets it,
  never the box. (A bundled plugin that passes a call on with `plugins.call`
  may word who started it, and nothing else.)
- Calls carry ids, so one box serves several at once and A → B → A works.
- Timeouts (plugin-to-plugin calls: 300 s, or the plugin's own `timeout`; `on_load`: the
  plugin's `timeout`, at least 60 s and at most 10 minutes; scripts: their own `timeout`, 60 s by
  default) count everything a call does, including the plugins it calls, except
  time spent waiting for the user to answer a dialog — which has no time limit. A call that
  runs over fails with `timeout`, and what it waits in is cancelled (its command, question,
  join: the `_Call` clock is a `Cancel`); only one still running `TIMEOUT_GRACE` (2 s) later
  is ended: a process box is killed, an inline call abandoned (it keeps its thread). Reading a stream has no limit ("Objects" below: a stream may be quiet for as
  long as its reader will wait); closing one is held to the provider's
  per-call limit.
- Errors cross unchanged: `Denied` stays `Denied`, with its code, through any
  number of boxes. A plugin exception becomes `Failed` (code `error`) and the
  box stays up. A crashed box answers everything in flight with `box_exited`
  — saying its exit code and last output — and steps aside, so callers then
  get `unavailable` until the lifecycle has started it again.
- **Observers** (`kernel/observers.py`). When some plugin observes the
  method, `dispatch` times the call and, when it ends or is refused, hands
  an event (the arguments by name, the caller, the tags, the outcome, the
  result, how it was approved) to each observing plugin's queue: one queue and
  one kernel thread per plugin, so it hears in order and a slow one delays
  only itself; past 1,000 waiting, events are dropped and counted. When
  nobody observes the method, one check and the call goes straight on. The
  chain's `observing` names the plugins whose observer did the work, and an
  event is never told to them, so an observer cannot hear itself and two
  cannot feed each other. Secrets are hidden by value, wherever they appear:
  every string an event carries has each stored secret setting's value (those
  declared `"writeOnly": True`, gathered in `values.SECRETS` as declarations are read),
  and each answer to a `writeOnly` question (kept in memory only), replaced
  by `(secret)` (`observers.hide`). The log file's formatter and
  `Dispatcher.dispatch`, for an error's message, hide them the same way. Calls with no plugin on the chain (the kernel's own) and
  stream reads are not observed.
- A box may have at most 64 requests waiting on the kernel and 128 calls
  running in it; more are refused (`busy`) rather than queued, because a
  queue can deadlock when A calls B, B calls back into A, and every slot in A
  is waiting.

### Objects: handles and streams

Live objects never cross; data and references do.

- **Data**: text, numbers, lists, dicts, bytes. Up to 16 MiB per message;
  bigger belongs in a file, passed by path.
- **Handles**: a method returns `handle(obj)`; callers get a `Handle` and pass
  it back to the owner's own methods (`sdk.pdf.page_text(doc, 3)`), where the
  owner's code receives the real object. The kernel mints the token; a box
  can't forge or borrow one. Handles die with their owner; one owner may have
  1000 open at once.
- **Streams**: a method that `yield`s. The caller just iterates
  (`for chunk in sdk.llm.chat(messages)`). Each read is one call into the
  provider's box that runs its generator to the next `yield`, on that call's
  own thread, and brings back the one item. Between reads the generator
  rests at its `yield`: nothing runs ahead of the reader, a stream never
  read runs nothing, and there is no thread or queue per stream. So the
  generator's SDK calls are the reader's by construction — part of the read
  that is running it, on its chain and clocks (an `sdk.scope` block the
  generator holds open stays the generator's own across its yields).
  - **A read has no time limit.** A stream may be quiet for as long as its
    reader will wait (a follower between events, a model thinking); the
    reader decides when to give up, by closing. `net.http` keeps its own
    limit on a silent connection.
  - **Closing** (`break`, or `stream.close()`) runs the generator's `finally`
    before the close returns. If a read is inside the generator just then
    (the close came from another thread, or the reader's box stopped), the
    generator cannot be interrupted: the close calls what the generator
    registered with `when_closed(fn)` — its way to stop waiting — and
    returns, and that read closes the stream when the generator next
    yields; its reader is told the stream is done.
  - **Closing cascades.** A stream being read inside another stream's
    generator is closed with it: closing a turn closes the model's stream,
    the backend's and the socket in one go.
  - **One read at a time**: a second read while one is in the generator is
    refused (`in_use`); the first reader still gets every item.
  - Items produced before an error still arrive, then the error.
  - Streams a plugin still holds when it stops, or when its process dies,
    are closed. The streams a plugin provides are closed just before it
    stops, so each `finally` runs while the SDK still works; their readers
    get `unknown_handle` — from the read they are inside, if they are in
    one: a stream cut short by its provider is an error, never a clean end.
  - The kernel's own streams (`net.http(stream=True)`) are owned by the kernel
    and work the same way.

  A read costs what a call costs (thousands a second, not millions): ample
  for tokens and events; bulk data is better returned as a list, or yielded
  in chunks.

So a model backend is an ordinary plugin: a member of the kind `llm_backend`
whose `chat` yields a stream of chunks, and of the models plugin's kind
`model_backend` (with `model_kind="llm"`), whose `providers` lists the
providers it reaches, `models` what they offer and `set_key` stores their
keys, for the Models page (/models).
The usage on its last chunk (input, cached, output, cache-write tokens) is
counted by the llm plugin, a row a call in its own tables; `llm.usage` and
`llm.usage_report` read them, and so does its Token usage page (`/llm/usage`).

### Scripts

A script is a file with a module-level `def main(sdk, **kwargs)` (any
function whose first parameter is `sdk` can be the entry), or a folder
holding `main.py` with helper files beside it, read exactly as a plugin
folder is (every file hashed and validated; `from .helper import x`).
A script also imports the scripts beside it (`from scripts.find import main`,
`import scripts.find`): `manifest.py` reads that as `from .find import main`
from the scripts folder, so a script's files are listed from there
(`tidy/main.py`), and in the script's process the loader's package is named
`scripts`. An imported script is read, hashed and validated as the importer's
own file. A plugin can't import scripts.
`scripts.run` takes one by its name in the workspace's `scripts/` folder (the
scripts folders are where `scripts.list` looks) or by a full path anywhere: a
skill's checker runs where it is. Where it lives decides its trust, as for a
plugin, never whether it is in a scripts folder.
`run_script` reads and validates it, runs it in a fresh process box (named
`script:<name>`), and returns `{"value": what the function returned,
"printed": what it printed}` — whoever ran a script wants its output, so a
script's `print` comes back to the caller (a plugin's still goes to the
log); if the script fails, the end of what it printed rides on the error. `scripts.run_code` runs source text the same way, from a file the
kernel keeps in its temp folder for the length of the run. Its grants are found the
same way as a plugin's. Whether its code may run is judged like a plugin's
(POLICY.md §3), with the caller's chain.

### Speed: what runs in real time

Second Brain is the brain of a live application, not its renderer. It can
decide, talk and react many times a second; it cannot carry video, or be the
frame loop of a game. These figures were measured on Windows 11 with
Python 3.14 (2026-12-01), as medians, with plugins calling plugins through
the SDK.

**Where a call's time goes.** Three things, in this order:

- **A thread per call.** Each call into a box starts a thread, about
  0.1 ms on Windows. So an empty call takes about 0.16 ms inline to inline,
  and 0.34 ms between two process boxes.
- **Converting the data.** Every value crosses as JSON, and bytes as base64.
  One conversion moves about 125 MB/s. Between inline boxes bytes are not
  converted: they cannot change, so they go as they are, counted against the
  size limit at their base64 size. A value is converted once each time
  it leaves a box: an inline plugin's arguments as it calls, its results as
  it returns, and a process box's messages on the pipe. Values the kernel
  makes itself are converted once more on the way in: built-ins' results,
  its own streams' items, a timer's arguments. A call between two process
  boxes crosses two pipes each way, so it converts its data twice.
- **The kernel's one interpreter.** Every call passes through the kernel's
  process, even a call between two process boxes (below).

| one call carrying | inline → inline | process → process |
|---|---|---|
| nothing | 0.16 ms | 0.34 ms |
| 100 entities (4 numbers each) | 0.5 ms | 0.9 ms |
| 1,000 entities | 3.5 ms | 5.6 ms |
| 10,000 entities | 33 ms | 54 ms |
| a 64×64 image (16 KB) | 0.26 ms | 0.6 ms |
| a 320×240 image (300 KB) | 2.5 ms | 5.8 ms |
| a 640×480 image (1.2 MB) | 9.8 ms | 26 ms |
| a 1920×1080 image (8.3 MB) | 63 ms | 175 ms |

Bandwidth for large values: about 125 MB/s inline to inline, 95 MB/s inline
to a process box, 50 MB/s the other way, 47 MB/s between two process boxes.
A stream read costs about what a call costs: 0.06 ms inline for a small item,
0.35 ms between processes.

**A frame loop** is a thread of the plugin's own (`sdk.threading.start`) that
sleeps until each frame's deadline and checks `sdk.threading.cancelled()`;
a timer cannot do it, since its shortest period is a second. With one call per
frame carrying 100 entities, such a loop held 60 Hz and 240 Hz with no missed
frame, inline or across process boxes (1 to 2 ms a frame). 1000 Hz did not
hold. These loops were measured before the
single conversion described above, so they are now a little faster.

**Programs outside the app** (a game engine, a speech front end) talk to a
plugin in one of two ways:

- **Over stdio.** `proc.start(stdio=True)`, one line each way: about 0.1 ms
  a round trip. Fastest. Starting a program by its full path asks the person
  until they always allow that path.
- **Over HTTP.** `net.listen`, which asks once and can be always allowed. The
  program sends its input as POSTs, at about 0.8 ms each since every request
  is a new connection. It reads replies from one GET that the plugin keeps
  open and `send`s into: about 0.04 ms per small message, and up to
  120 MB/s.
- **Over a WebSocket**, for a program that serves one (a browser's DevTools):
  `net.websocket`, judged as `net.http` is. A DevTools command to headless
  Edge took 0.7 to 0.9 ms there and back from a process box, and a page's
  screencast ran at about 90 frames a second (2026-12-10).

A plugin cannot open a UDP port or a raw socket.

**The interpreter lock is the real-time risk.** One CPU-busy inline plugin
stalled a 60 Hz loop between two process boxes by about 100 ms at a time,
and three stalled it by up to half a second. The loop's calls pass through
the kernel's process, and each handoff between its threads can wait out
Python's 5 ms switch interval. Give any bundled plugin that computes for
long `subprocess = True`. (In a trial, a 0.5 ms switch interval cut the
stall to 3.5 ms; the kernel does not set one.)

**What it is for, then.** Second Brain fits these jobs:

- the decisions, dialogue and characters of a game, for tens to hundreds of
  entities at 10 to 60 Hz;
- events, tokens, sensor readings and controls;
- voice in small chunks: 20 ms of 16 kHz speech is 640 bytes;
- small images, such as thumbnails, at frame rate.

It is not for:

- rendering or moving video frames, which takes 28 to 175 ms a call from 720p up;
- physics, or anything else run each frame for thousands of entities;
- hard real time: Python, its garbage collector and the operating system's
  scheduler give no guarantee under a millisecond;
- being a game's frame loop.

To use it with a game engine, let the engine own the frame loop and the GPU,
and keep drawing with its last answer. Second Brain sends it decisions
alongside, never in the frame's path.

**When the data outgrows a call.** Above about 1 MB a frame, or over the
16 MiB limit (`too_large`), change what crosses rather than how:

1. **Keep the data where it is made.** Return a handle, so the object stays in
   its owner's box and callers pass the handle back to the owner's methods. Or
   have the plugin that makes the data also use it, so that nothing crosses.
2. **Send less.** Send what changed rather than the whole state, a smaller
   image, or a summary. `zlib` is allowed in plugin code, for data that
   compresses.
3. **Pack numbers into bytes.** 4,000 numbers packed with `struct` or `array`
   take about 0.08 ms to prepare and cross as one short string, where a JSON
   list of them costs 1.5 ms a conversion.
4. **Pass a file path** for anything over the 16 MiB a message may carry
   (`fs.write`, then the path).
5. **Leave media to the program built for it.** Pixels, audio buffers and
   physics stay in the engine or on the GPU, and Second Brain tells that
   program what to do.

## 5. The security policy (kernel/security.py)

Described in [POLICY.md](POLICY.md). In one paragraph: every call is judged
fresh — free, ask or never — by the rule beside the syscall (argument-aware:
paths, hosts, commands) or, for a plugin's method, by whether its code may run
(trusted or bundled code runs freely; otherwise its unseen libraries must be
on the allowed-imports list, or the user is asked). Nothing is remembered but
the user's standing answers: one table keyed by capability method, each
with an allow and a deny list (the whole method, or grants within it —
folders, sites, commands, libraries, or what a plugin's own policy offered). An
"ask" is answered by the approval mode the user chose — lockdown says no, ask
puts it to the person as a dialog (any plugin may raise one; only the
kernel's own work may not), yolo says yes, a plugin's mode (a member of the
kernel's kind `approval_mode`) decides. Work a plugin marks unattended
(`sdk.scope(unattended=True)`, the one tag the kernel reads, sticky down the
chain) is answered by the same mode, but what it would put to the person is
refused instead; the user's "always allow" outranks every mode.

## 6. Loading and unloading plugins

Code: `kernel/discovery.py`, `registry.py`, `watcher.py`, `lifecycle.py`,
`installs.py`, `run.py`, which starts the dispatcher, lifecycle and watcher together, and `update.py`, which updates the checkout.

### Three parts, one job each

**The registry** is the information hub. For every plugin it holds where it
lives, its manifest (files and hashes, provides, requires, settings, grants),
its state, its box while it runs, its last error, and — while ACTIVE — which
plugin it loaded against for each capability it requires. It answers the two
questions that order everything: *who provides x*, and *who depends on this
plugin*. It is in memory, rebuilt from the folders at every start, because
the folders are the truth. One record per name: workspace wins over installed
over bundled, so deleting a draft reveals the copy beneath. A file that is
not a loadable plugin is listed too, FAILED, with the reason.

**The watcher** notices that the folders changed, and says so. Once a second
it takes a full look at each tree's plugins folder and notes the size and
time of every Python file of every plugin. A plugin is reported only when it differs
from what was last reported and looked the same on two looks in a row, so
nothing half-written is picked up; each plugin is judged by itself, so one
that keeps changing never holds up the others (it is named as still changing,
and the lifecycle leaves it alone). A save that leaves the bytes unchanged is
reported, and the lifecycle, comparing hashes, does nothing. Standard library
only. It cannot miss a change: each look is a full look. One blind spot is
left in sizes and times — bytes that change while both stay the same — so
every thirty looks the lifecycle compares hashes anyway.

**The lifecycle** is the only part that changes a state. One worker thread
takes orders from a queue, one at a time: start, sync (the watcher's report),
load / unload / reload on request, a box died, stop. After every order it
settles. So a slow `on_load` delays every other load, reload and unload
until it ends (calls to running plugins are not affected); slow set-up is
better done lazily or on a thread.

### The states

The states, after Cordis:

```
              requirements met                 on_load ok
  PENDING  ──────────────────────▶  LOADING  ─────────────▶  ACTIVE
     ▲                                 │ on_load failed          │ a provider left or changed,
     │                                 ▼                         │ the file changed, or
     │                               FAILED                      │ someone asked
     │        the file changed,        │                         ▼
     │        or someone asked         │                     UNLOADING
     └─────────────────────────────────┴─────────────────────────┘
                                                    file removed → DISPOSED
```

- **PENDING** — known, not running. `plugins.list()` says why: waiting for a
  capability, needing the user's approval to run its code (POLICY.md §3),
  unloaded on request (until an edit or a restart), or turned off by the
  person (`plugins.disable`: through edits and restarts, until `plugins.enable`).
- **LOADING** — its box is starting and `on_load` is running.
- **ACTIVE** — callable; its capabilities answer in every plugin's SDK.
- **UNLOADING** — withdrawn; calls in flight finish; `on_unload` runs; the
  box stops. Then PENDING again.
- **FAILED** — not a loadable plugin, its load threw, or its box died. Left
  alone until its file changes, a plugin it requires loads, or someone asks
  to load it. A box that dies
  while ACTIVE (a crash, or a call killed for running over) is first put back
  to PENDING and loaded again, `RESTARTS` (3) times; the count lives on the
  record, so an edit, which makes a new record, starts it afresh, as does
  loading it by hand. A restart is the kernel's own work: code that needs the
  person's yes waits, PENDING, instead of asking.
- **DISPOSED** — the file is gone and the record dropped.

After every order, each plugin observing `"plugins"` is told what the order
changed, `[{"name", "was", "state"}]` (`was` is `"new"` for a plugin just
found, `state` is `"disposed"` for one dropped); each plugin's state and box
before and after the order are compared, so LOADING and UNLOADING are never
reported, and a reload, edit or restart is "active" to "active" with a new
box. The event goes on the observer's queue (§4, "Calls"), never run on the
lifecycle's worker, so the observer may give lifecycle orders itself, and it
hears the orders in the order they were carried out.

### Settling: the one rule

A plugin runs only while every capability it requires is provided by an
ACTIVE plugin.

1. Any ACTIVE plugin whose provider is gone, or is no longer the one it
   loaded against, unloads — and before any plugin stops, the plugins that
   loaded against it stop.
2. Any PENDING plugin whose requirements are all met loads. Providers load
   before the plugins that need them, because the others are not ready until
   they are ACTIVE. When a plugin loads, a FAILED one that requires it is
   tried again once, since it may have failed because the provider was broken.
3. Repeat until nothing moves.

An edit is an unload and a load of one plugin. Its dependents follow, since
the provider they loaded against is gone. Two plugins that require each
other both stay PENDING. Two that provide the same capability: the first
loads, the second is FAILED and says who has it.

### The five situations

1. **Startup** — `Kernel.start()`: scan, register everything as PENDING,
   settle, start the watcher.
2. **Creation** — the watcher reports; sync registers the new plugin; settle.
3. **Edit** — sync sees new hashes: unload it (dependents first), take the
   new manifest, settle. An edit that does not read (a syntax error, a
   validator refusal) of a running plugin's own files changes nothing, after
   Cordis's hot reload: the last good copy keeps running, and `plugins.list`
   gives it the error "still running the last good copy; ...". When that copy
   next stops (a reload, a crash), it fails with the new file's error.
4. **Deletion** — sync unloads it (dependents first), disposes the record,
   registers the shadowed copy if there is one, settles.
5. **Shutdown** — `Kernel.stop()`: stop the watcher; unload everything,
   dependents first; close the dispatcher. Ctrl-C and `kill` both do this.

### Installing and uninstalling

The first time the lifecycle loads a plugin it installs it (`kernel/installs.py`):
its pip packages, its storage folder if it declares
one, its `on_install`, and a record in `installed.json`
(written once pip is done, and marked installed once `on_install` has run, so a failed install is taken up where it stopped). When a plugin's files are deleted it is uninstalled, and
once after startup the lifecycle does the same for plugins deleted while the
app was closed. The rules are in SDK.md, "Installing and uninstalling".

### The API

```python
kernel = Kernel(answerer=ask)      # kernel/run.py: dispatcher + lifecycle + watcher; ask(dialog) answers the person's dialogs
kernel.start()
kernel.lifecycle.list()           # every plugin: name, state, tree, provides, requires, installed, error, ...
kernel.lifecycle.load(name) / unload(name) / reload(name)
kernel.lifecycle.sync()           # read the folders now, don't wait for the watcher
kernel.wait(); kernel.stop()
```

As SDK methods:

| call | asks? | does |
|---|---|---|
| `plugins.list()` | free | the list above |
| `plugins.describe(name)` | free | one plugin's declarations and the methods it provides (`"kernel"`: the kernel's own settings) |
| `plugins.validate(path)` | free | check a plugin file or folder the way the kernel will before loading it |
| `plugins.call(method, args, kwargs, by="")` | free; the call it makes is judged | call a method by its name: for a bundled plugin that passes on what others ask for (network) |
| `plugins.load(name)` | free; pip packages ask | load a pending or failed plugin (not one turned off: `enable` does that); its first load installs it |
| `plugins.unload(name)` | free | unload it, dependents first; it stays unloaded until `load` or an edit |
| `plugins.reload(name)` | free; new pip packages ask | unload then load, which brings its install up to date |
| `plugins.disable(name)` | asks, unless it is the caller's own | turn it off: unload it, and keep it unloaded through restarts and edits; what needs it stops until it is back |
| `plugins.enable(name)` | free, unless it needs plugins that are off | turn it back on and load it, with the plugins it needs that were off |
| `plugins.uninstall(name)` | always | unload it, run `on_uninstall`, remove its settings and the packages it installed |
| `app.shutdown()` | always | unload everything and stop |
| `app.restart()` | unless always allowed | ...and start again |
| `app.update()` | when there is something new, unless always allowed; always when it would throw work away | download it, unload everything, make the checkout what its branch is on GitHub, start again (`kernel/update.py`) |

"Free" is about the call. Whether a plugin's *code* may run is still judged
when it loads: code the validator can't see inside needs its libraries on the
allowed-imports list, or a yes from the user — which `plugins.load` can get
when the user is there, and startup cannot.

A plugin cannot wait for its own stop, so an unload or reload that would stop
the caller is taken and carried out after the call returns (the answer says
`scheduled`).

### The active workspace

The kernel setting `kernel.workspace` names the folder that is watched and
freely writable (empty: the default, inside the data folder). The watcher
watches the settings file too; when the setting changes, the next sync swaps
the workspace tree, unloads the old workspace's plugins and loads the new.

## 7. Undo: unload only

Everything a plugin sets up through the kernel while loaded (capabilities it
provides, timers, threads, the programs it started with `proc.start`) is undone on unload. Work it does *with* its
capabilities (rows inserted, files written) is not. Henry, 2026-11-20: undoing
a plugin's whole history "would not only defeat the purpose of ever using them,
but also would be nearly impossible to implement since actions can be
intertwined and are very time dependent." Uninstalling reverses only what installing did,
from the record in `installed.json` (§6).

## 8. Folder layout

```
second-brain/        the checkout — code only, never written at run time
  main.py            start the kernel and run until stopped
  kernel/            the kernel: one level of files, plus syscalls/
  bundled/           plugins and scripts that ship with the app
  docs/              this map, SDK.md, POLICY.md, HTTP.md, NETWORK.md, KNOWN_ISSUES.md; templates/ holds a worked example plugin and script
  tests/

data folder (~/.local/share/second-brain, or $SECOND_BRAIN_DATA) — everything mutable
  settings.json  installed.json  uninstall/  logs/  temp/      (the kernel keeps no database)
  storage/<name>                          a plugin's own folder, if it declares storage = True (the database's file is here)
  installed/plugins  installed/scripts    the store's
  workspace/plugins  workspace/scripts    the agent's
```

The kernel's files, by the system each belongs to:

| system | files |
|---|---|
| plugin contract | `plugin.py` (the base class, `@capability`, `@policy`, `@observe`), `manifest.py` (a plugin's declarations, read without importing it), `values.py` (the schema a setting holds and a question asks for, a small part of JSON Schema, and its check), `kinds.py` (what a method is for: definitions, checks, members) |
| SDK | `sdk.py` (the object a plugin talks through: `sdk.fs.read`, handles, streams), `syscalls/` (the built-ins behind it: log, fs, net, proc, scripts, config, paths, plugins, app, info, approvals, dialog, kinds, timers, threading, terminal; `kept.py` is what several of them keep for plugins by id), `handles.py` (handles and streams on the kernel's side) |
| validator | `validator.py` (reads the code with `ast`, never imports it: may it run, can it be trusted) |
| sandbox | `boxes.py` (process and inline boxes from the kernel's side; `open_plugin`, `run_script`), `sandbox.py` (the inside of a box: loading the code, running its methods), `loader.py` (the files become a package, every byte checked), `wire.py` (one JSON object per line between a box and the kernel) |
| security policy | `security.py` (verdicts, the chain, the modes, the standing answers; a built-in's own rule is beside it, in `syscalls/`), `commands.py` (what a command line will run, and which files it named that it changed), `dialogs.py` (questions to the person: every answerer at once; the first to answer or close it ends it, one that raises is passed over) |
| plugin watcher | `watcher.py` (notices that the plugin folders changed), `discovery.py` (finds the plugins in the folders and makes a record of each) |
| registry | `registry.py` (which record stands for each name, who provides what, who needs whom), `lifecycle.py` (the only thing that loads and unloads), `installs.py` (what installing each plugin did) |
| shared | `dispatch.py` (the one path every call takes: it joins the sandbox, the policy and the SDK), `answers.py` (how a dialog answer goes straight to its destination and stays hidden from the asker), `observers.py` (who hears about calls and the kernel's events after the fact: a queue and a thread per observing plugin), `paths.py` (every path, in one table, and where a path that a call names really leads), `store.py` (the kernel's JSON files), `log.py` (logging setup), `run.py` (the dispatcher, lifecycle and watcher started together), `__init__.py` (the front door plugins import) |

Only `__init__.py`, `plugin.py`, `sdk.py`, `sandbox.py`, `wire.py` and `loader.py`
run inside a process box; they are stdlib-only and import nothing else from the
kernel (tests/kernel/test_plugin_contract.py pins it). Everything else is the kernel's own.

Plugins are found workspace → installed → bundled; the first plugin with a
given name wins. Code imports `kernel.paths` and reads `paths.X`; it never
copies a path.

## 9. The bundled plugins

Everything beyond the kernel is a plugin in `bundled/plugins/`, and each
one's design is in the docstring at the top of its `plugin.py`.

| plugin | what it is |
|---|---|
| conversations | each conversation is an append-only log of typed actions, a DAG with a head; every change goes through `act`, which checks the action is legal now. Each has a small JSON meta (`info`, `set`): its kind (main, side or task), a task's parent, its model. `tail` reads the last nodes of a long path, and `said` what the person said on it, their answers to the agent's questions among them. Defines the kinds `hook` and `frontend`. |
| agent | the loop; it keeps nothing in memory but the current step. `say`/`wake` drive turns on a thread of its own until nothing is left unanswered; `main()` is the main chat (meta kind "main"); a conversation's meta `profile` is its model. Defines the kind `tool`, and works out the JSON Schema a model is given for each tool from its annotations (`schema.py`). |
| models | the profiles of every kind of model, by kind, and their page (/models; one kind at /models?kind=llm). Defines the kinds `model_kind`, whose members are the routers below (llm, decision, voice: each one's Try it, parameter checks and how the page shows it), and `model_backend`, what every backend offers whatever it serves (its providers, models, keys and sign-in) |
| llm | the router: the kind `llm_backend`, whose members are openai_compat, anthropic and codex (a ChatGPT plan, signed in to with a code typed on OpenAI's page: the Models page's Sign in, or `/codex sign-in`); its profiles are the models plugin's kind llm |
| voice, whisper_compat | Voice models (a recording in, what was said out), set up as LLMs are: voice is the router, with the kind `voice_backend`, and its profiles are the models plugin's kind voice (/models?kind=voice); whisper_compat speaks OpenAI's transcription API, to Groq, OpenAI or a whisper.cpp server of your own. The chat's microphone button records through the shell (`sb.record`: a page's frame may not use the microphone) and writes what was said into the message |
| decision, typesafe_compat | Decision models (a JSON state and typed questions in, probabilities out), set up as LLMs are: decision is the router, with the kind `decision_backend`, and its profiles are the models plugin's kind decision (/models?kind=decision); typesafe_compat speaks TypeSafe's System One API, to TypeSafe's Jev or to Kev on a server of your own. browse requires decision, and auto_approve asks it; the agent and chat run without them |
| auto_approve | the approval mode `auto`, where a decision model answers in the person's place ([POLICY.md](POLICY.md) §6). It judges by the two ends of the chain, each with a closed kind defined here. At the start, a plugin's `auto_intent` says what was asked for (the agent: the person's words in the chat; the timekeeper: the job; http: an agent's browser), with a fallback in `asked.py`. At the end, a plugin's `auto_facts` says what would happen, with `facts.py` for the kernel's built-ins and for a plugin that has none. They are put to the model with the same two questions (`questions.py`): does it go against what they said, and does it do lasting harm nobody asked for. Second Brain's own code is not judged when no agent is behind it. `judge_there` and `facts_of` do the same for what a call on another computer asks (network). The decision model is reached as the kernel's own work, where nothing can ask, so a timer of its own makes sure the model's site is always allowed: at load, when auto is chosen, and when a call is refused for want of it, the kernel then asks the person. When it asks the person, their language model says in plain words what would happen. Its settings: `caution` (relaxed, normal or careful) and `explain` (on by default). Nothing depends on it |
| prompt | the system prompt |
| tools, code, web, memory, skills | the model's tools (`code` runs Python against the SDK) |
| browser | a headless Chrome, Edge, Chromium or Brave, the one installed, driven over the DevTools protocol through `net.websocket`, with no kernel code: the SDK, named as Playwright's Page (`browser.new_page`, `goto`, `click`, `fill`, `press`, `select_option`, ...). Its acting methods are free only to browse (and the person): anyone else is asked by their policies. In the auto approval mode its auto facts say what those, and a new site, would be. Going to a new site by an address asks once per site and tab (`browser.visit`). What a page sends is not judged (KI-177). It marks its visits to this computer with a cookie (`second_brain_agent`), so the http plugin does not take it for the person. Its page, `/browser?tab=NAME`, lets one viewer resize and drive the tab. Other viewers can watch and tap the picture to switch input to their screen. The viewer and agent can act at the same time. The toolbar flags tabs the agent has used during a running turn. The next tool result tells the agent if the person interacted with one. Direct video is optional and requires an unambiguous tab in its Chrome window. Each view is a socket (`browser.watch`, through `sb.socket`) with a screencast of its own, at that screen's pixels, and what the person does goes back on it (`browser.watch_said`, unjudged, for the person on an http page alone). The chat shows a tab small and live where the agent writes `![...](/browser?tab=NAME)`. `browser.sign_in` opens a sign-in in a private tab (a browser context of its own, thrown away when it closes) |
| browse | the browser's actions in a person's words, judged before they happen: `browse.click(tab, "the Place order button")` finds the element with the decision model, and has the action judged: the rules in `risk.py` free what changes nothing, and the rest goes through `browse.act`, which asks the person (an "always" covers one action on one site), or in the auto mode is judged with a question for each of five kinds: entering a secret or changing access, spending money, acting in their name, deleting or ending something, and crossing a boundary. Typing into a form is free but for a secret, as the button that sends it is judged. `enter_secret` has the person type a secret, hidden in all it returns. After the agent's tool call, an `after_tool` note says whether each approval the person was asked for in it was given or refused. The agent's tool `browser` does one of these a call and answers with the page as text (`view.py`). The skill use-the-browser |
| subagents, timekeeper | work nobody watches: the timekeeper's runs, and the subagents' tasks when its setting `unattended` is on, are marked `sdk.scope(unattended=True)`; subagents runs tasks in the background (`start_task`), and a task's report wakes the conversation that started it; a schedule's run reports to the main chat with a notice marked to push, or, for a silent job (`notify` off), nowhere; a script job runs a workspace script's `main` on the timekeeper's own thread instead of a task, with no model, and its outcome is a notice |
| push | Web Push: a front end that sends the notices marked `"push": true` to the person's devices (an iPhone's Home Screen app, Chrome), encrypted and signed in plain Python (`webpush.py`); the browser's side is the http shell's `push.js` and `push-sw.js`; `/push` lists the devices |
| console | the terminal, requiring nothing: it answers the kernel's questions and runs commands, and loads a plugin that waited at startup for the person's yes; defines the kind `command` (`def name(self, sdk, args)`), open to any front end |
| http | the web front end, requiring nothing: the shell at `/` (docs/HTTP.md), the kernel's dialogs on every connected device through one event stream with sequence numbers (`/api/events`), and a bridge (`POST /api/<capability>/<method>`) for a listed set of the kernel's own calls; plugins' pages (`pages/<page>/` in a plugin's folder, at `/<plugin>/<page>`) in a sandboxed frame, read with a key per frame, calling only their own plugin's methods of the kind `page`, which it defines; its own Settings page (`/settings`) and the kit (`/kit/v1/`: `ui.js`, the components and hooks pages are drawn with; `form.js`, the fields the dialogs use; `markdown.js`, `code.js`, `file.js`, `dom.js`); a request counts as the person's own work, except that an agent's browser (the cookie `second_brain_agent`) may not answer a question or use the person's controls; on port 8765 unless `http.port` says otherwise (0 is off); behind a proxy (`http.public_url`) every `/api` request needs `http.secret_token` |
| chat | the agent's conversations in the web front end, at `/chat` (the main chat) and `/chat?c=<id>`: its page members pass on to the agent, the conversations and, when they run, subagents, file_tracker, llm, timekeeper, viewer and browser; what a chat shows is worked out from its nodes (`view.py`); its settings are the person's taste in small things (where it scrolls, which key sends) |
| explorer | the folders on this computer, at `/explorer/browse?path=<folder>`: listed, sorted, filtered and found by name, with uploads, renames and deletes; it follows a folder with `@observe` and opens a file in the viewer |
| viewer | one file shown as what it is, at `/viewer/view?path=<path>`, drawn by the kit's `file.js` through its page members (`describe`, `text`, `file`, `chunk`), which a page of another plugin reaches through its own plugin |
| backups | the workspace's files after every turn of any chat that changed them (a hook at TurnEnded, on a thread; the setting `automatic`, on by default, turns it off for backups by hand only), kept in its storage folder outside the workspace: each file's contents once, by hash, and a plain JSON list per backup. Its page (`/backups`) puts back one file or all, backing up first; the main chat is told (ContextNoted). Restores never touch a chat |
| file_tracker | which files each turn changed, heard with `@observe` (fs writes, moves and deletes, and `proc.run`'s `changed`) and keyed by the turn and tool call, so a conversation's files are its path's turns' files; it lists the files tools showed the model (`read_file`, attachments: "viewed", heard on `kinds.call`) and the files a message names ("mentioned", which the chat page leaves out) too; a plugin's writes in its own storage folder (a backup) are not listed, and `after=<node>` gives what undoing to that node would put back; `file_tracker.list`, and the panel on the web page |
| database | the `db` capability: one SQLite file, in its storage folder (so uninstalling it deletes every table); any plugin reads any table and writes only its own |
| mcp | MCP, client side, with no kernel code: it speaks JSON-RPC 2.0 to the servers in `mcp.servers`, over MCP's Streamable HTTP transport through `net.http` (a reply may be JSON or an event stream) or over stdio to a program it starts (`proc.start` with `stdio=True`; a thread of its own reads each server), and offers their tools to the agent through two tools, so that a server's many long schemas are not sent on every step (Google's Gmail, Drive and Calendar came to about 33,000 tokens): `mcp_search`, which returns the best few of the servers' tools with their schemas (a context note lists every reachable server's tools as `<server>/<tool>`), and `mcp_call`, which calls one, its arguments checked against the schema first. A call asks once per server and tool; a bearer token per server lives in the secret `mcp.secret_tokens`. What a server sends (tool descriptions, results) is outside text that reaches the model. A question a server asks during a call (MCP elicitation, either era: a request of its own in 2025-06-18, an "input required" result in 2026-07-28) is put to the person with `dialog.ask`, whatever the approval mode, and answered with what they chose (Google's servers confirm a sensitive action this way). An API key a started server reads from its environment lives in the secret `mcp.secret_env`. A server that answers 401 (to any request: some list their tools to anyone and refuse only a call) is signed in to with OAuth (`mcp/oauth.py`, MCP's authorization spec), and the person is sent a notice the first time. Signing in finds the sign-in from the server's documents, uses a client the person uploaded (`mcp.secret_oauth`, a provider's credentials file as it is) or registers one, and opens a link with PKCE in a private tab of the browser plugin, shown in a popup from any device. It comes back there to the plugin's page `/mcp/signed-in`, which finishes it and closes the tab. The person may open the link in their own browser instead, and on another device paste the address it ended on. The tokens are kept in the secret `mcp.secret_signins` and renewed as they run out. The plugin's page, `/mcp`, sets everything up without a command: the servers and their state and tools, finding one to add (`mcp/registry.py`: Google Workspace's servers, which the official MCP registry lacks, then the registry's, the publisher's own first; a listing fills in the form and names the secrets the server needs), adding and changing one, its token or environment (asked for in the shell's own secret question, never typed into the page), signing in and out, and uploading clients. The command `/mcp` lists the servers and their tools from a terminal, and `/mcp refresh` reconnects them. In the auto approval mode its auto facts say what a tool call would do, and refuses a tool whose description gives the agent orders. |
| network | the person's other computers that run Second Brain, each a node ([NETWORK.md](NETWORK.md)): `call` is where `sdk.node(...)` leads, over one WebSocket to each node, which carries calls both ways; a question that work from another node raises is put there instead, by its member of the kind `dialog`, and in auto its auto facts have it judged there; `use` writes a small plugin into the workspace for one that runs on another node, and everything else (`requires`, kinds, edits) is then the kernel's as usual; `copy` copies files as `scp` names them; `run_on_node` is the agent's tool for using its other tools on another node; a node is known by an id, so its name can change. Its page, `/network`, draws which computers are connected and which plugin one uses from another, connects one with an invitation, removes one, and controls one (its approval mode, its power, its plugins); the command `/network` does the same in words |
| node_talk | agents on different computers that talk ([NETWORK.md](NETWORK.md) §4), built on `sdk.node` alone: `message_node` says something to the agent on another node, each in a chat of its own; that agent runs unattended, and its answer wakes the chat that asked. Without it the network works as before |

## 10. Limits

Every fixed number a person might wonder about, and where it lives. None is a
setting: to change one, edit the constant named here. (Settings are only for
what a person is likely to change; the list is at the end.)

### Plugins and calls

| limit | value | where |
|---|---|---|
| one call into a plugin | 300 s, unless the plugin sets `timeout` (up to 3600 s) | `CALL_TIMEOUT`, kernel/dispatch.py; `MAX_TIMEOUT`, kernel/plugin.py |
| a plugin's `on_load` | 60 s, or the plugin's own `timeout` when that is longer, up to 10 minutes | `LOAD_TIMEOUT`, `LOAD_TIMEOUT_MAX`, kernel/boxes.py |
| a box starting up (import and answer "ready") | 60 s | `START_TIMEOUT`, kernel/boxes.py |
| events waiting for one observing plugin | 1,000; more are dropped and counted (`missed`) | `QUEUE`, kernel/observers.py |
| what an event carries of a value | strings: 1,000 characters; lists and dicts: 100 items; bytes: their size | `CUT`, `ITEMS`, kernel/observers.py |
| stopping: calls in flight, then `on_unload`, then exit | 5 s each | `STOP_GRACE`, kernel/boxes.py |
| memory for a plugin in its own process | 4096 MB, unless it sets `memory_mb` (64 to 16384); applied on Linux only (macOS and Windows ignore it) | `MEMORY_MB`, kernel/manifest.py; `MAX_MEMORY_MB`, kernel/plugin.py |
| requests one process may have waiting at once | 64 | `MAX_REQUESTS`, kernel/boxes.py |
| calls one plugin may be running at once | 128; more get `busy` | `MAX_CALLS`, kernel/boxes.py |
| stack reserved per call thread in a process box | 2 MB | `THREAD_STACK`, kernel/sandbox.py |
| what a script printed, handed back with its value | the last 1 MB (characters) | `PRINTED_CAP`, kernel/sandbox.py |
| what a script had printed when it failed, added to the error | the last 2,000 characters | `PRINTED_TAIL`, kernel/sandbox.py |
| plugins calling plugins, deepest | 16 | `MAX_DEPTH`, kernel/security.py |
| tags on a chain (`sdk.scope`) | 16 tags, 1024 bytes as JSON | `MAX_TAGS`, `MAX_TAG_BYTES`, kernel/sdk.py |
| one message between a box and the kernel | 16 MB | `MAX_MESSAGE`, kernel/wire.py |
| an error's message that crosses | 100,000 characters; the rest is cut | `MAX_ERROR`, kernel/wire.py |
| a script run | 60 s and 4096 MB by default; the script's own `timeout` (at most 3600 s) and `memory_mb` (64 to 16384) | `read_script`, kernel/manifest.py |
| a plugin's approval mode judging one question | 30 s, then the person is asked | `JUDGE_TIMEOUT`, kernel/dispatch.py |
| a wildcard in a command, followed to see whether it names one of Second Brain's own files | the first 2,000 files it matches | `MAX_GLOB`, kernel/commands.py |
| a plugin's @policy judging one request | 10 s; one that overruns in a process box stops its plugin and the call fails (`unavailable`); in the app's own box the person is asked instead | `POLICY_TIMEOUT`, kernel/dispatch.py |
| items a stream sends per read | 1: a read runs the provider's generator to its next `yield` | `Owned.next`, kernel/sandbox.py |
| one read of a stream | no limit: it waits as long as the stream is quiet (closing one has the provider's call limit; `net.http` keeps its own) | `Handles.next`, kernel/handles.py |

### Dialogs

| limit | value | where |
|---|---|---|
| waiting for an answer | no limit: a dialog waits until it is answered, or the kernel stops (then "no answer"); a front end that wants a limit imposes it itself | kernel/dialogs.py |
| a text value (a setting's or an answer) | 100,000 characters | `MAX_TEXT`, kernel/values.py |
| a waiting dialog noticing that the kernel is stopping, or that a dialog plugin went away | within 0.5 s | `POLL`, kernel/dialogs.py |
| a dialog plugin hearing a cancel | 10 s | `CANCEL_TIMEOUT`, kernel/dialogs.py |
| `sdk.dialog.ask`: title / body / options | 200 characters / 10,000 characters / 50 | kernel/syscalls/dialog.py; options: `MAX_OPTIONS`, kernel/values.py |
| a plugin with a "repl" member to be running after start, before the app runs headless | 5 s | `REPL_WAIT`, main.py |

### Files (`sdk.fs`)

| limit | value | where |
|---|---|---|
| one text read | 10 MB | `MAX_READ`, kernel/syscalls/fs.py |
| one binary read | about 11 MB (must fit one message) | `MAX_READ_BYTES`, kernel/syscalls/fs.py |
| a file `search` looks inside | 2 MB; bigger files are skipped | `MAX_SEARCH_FILE`, kernel/syscalls/fs.py |
| entries one walk may visit | 20,000 | `MAX_SCAN`, kernel/syscalls/fs.py |
| search hits | 500 | `MAX_HITS`, kernel/syscalls/fs.py |
| `list` / `search` default `limit` | 1000 / 100 | kernel/syscalls/fs.py |

### Network (`sdk.net`)

| limit | value | where |
|---|---|---|
| connecting, and each read | 30 s, unless the call says `timeout=` (at most 600 s) | `TIMEOUT`, `MAX_TIMEOUT`, kernel/syscalls/net.py |
| a text body | 10 MB, then cut; a streamed body (`stream=True`) has none, only its caller's `max_bytes` | `MAX_BODY`, kernel/syscalls/net.py |
| one line of a streamed reply | 1 MB | `MAX_LINE`, kernel/syscalls/net.py |
| redirects a download follows (same host) | 5 | `MAX_HOPS`, kernel/syscalls/net.py |
| a download (`to_file`) | 200 MB — the one limit that is a setting, `kernel.max_download_mb` | kernel/syscalls/config.py |
| where a plugin may listen | 127.0.0.1 only; ports 1024 to 65535 (or 0: any free one); 4 ports per plugin | `Listener`, `MAX_LISTENERS`, kernel/syscalls/listen.py |
| an inbound request's body | 4 MB, then 413 | `MAX_BODY`, kernel/syscalls/listen.py |
| requests in flight plus replies left open, per port | 64, then 503 | `MAX_OPEN`, kernel/syscalls/listen.py |
| a client sending a request, or taking what is written to it | 30 s, then the connection is closed | `WAIT`, kernel/syscalls/listen.py |
| a request's handler | the plugin's call limit (300 s unless it sets `timeout`), then 504 | `call_limit`, kernel/handles.py |
| a WebSocket: connecting / one message / a read once open | 30 s unless the call says `timeout=` (at most 600 s) / 10 MB, then the stream ends with `too_large` / no limit | `TIMEOUT`, kernel/syscalls/net.py; `MAX_MESSAGE`, kernel/syscalls/websocket.py |

### Timers (`sdk.timers`)

| limit | value | where |
|---|---|---|
| a timer's period | 1 s to 86400 s (a day) | `MIN_SECONDS`, `MAX_SECONDS`, kernel/syscalls/timers.py |
| timers one plugin may have at once | 32 | `MAX_TIMERS`, kernel/syscalls/timers.py |
| one tick | the plugin's call limit (300 s, or its `timeout`) | `call_limit`, kernel/handles.py |

### Threads (`sdk.threading`)

| limit | value | where |
|---|---|---|
| threads one plugin may have running at once | 32; then `too_many` | `MAX_THREADS`, kernel/syscalls/threads.py |
| finished threads kept until joined | 256 per plugin; then the oldest is forgotten | `MAX_KEPT`, kernel/syscalls/threads.py |
| one thread | no limit of its own: a joined thread is inside its joiner's call | kernel/syscalls/threads.py |

### Commands (`sdk.proc`)

| limit | value | where |
|---|---|---|
| `proc.run` | 120 s by default, at most 600 s | `MAX_TIMEOUT`, kernel/syscalls/proc.py |
| output kept from `proc.run` | the last 1 MB of each stream | `OUTPUT_CAP`, kernel/syscalls/proc.py |
| finished processes remembered | 64 | `KEEP`, kernel/syscalls/proc.py |
| between stop and kill | 3 s | `GRACE`, kernel/syscalls/proc.py |
| a program's output not yet read (`stdio=True`) | 1000 lines; then the program waits for its reader | `LINES`, kernel/syscalls/proc.py |

On Windows, `proc.stop` and shutdown end a command's tree only while the command itself is still running: the grandchildren of one that has already finished may outlive it.

### The kernel itself

| limit | value | where |
|---|---|---|
| the watcher looks at the plugin folders | every 1 s; compares file hashes every 30th look | `INTERVAL`, `RESYNC`, kernel/watcher.py |
| a plugin whose box died while running is started again | 3 times, then it stays failed; an edit, or loading it by hand, starts the count again | `RESTARTS`, kernel/lifecycle.py |
| the log file | 5 MB, 3 old copies kept | `MAX_BYTES`, `BACKUPS`, kernel/log.py |
| swapping a record, an install's folder or a file `fs.move` moves into place while another program holds it ("Access denied") | retried for 1 s, on Windows only | `RETRY`, kernel/store.py |

### One person per instance

An instance serves one person: one data folder, one set of settings,
plugins and standing answers. To serve several people (a website, say), run
one instance per person, each with its own `SECOND_BRAIN_DATA`, rather than
several people inside one instance. An idle instance takes about 40 MB
(measured on Windows, 2026-11-29: the bundled plugins only, with or without
the HTTP front end). Docker or a lightweight VM are options, and each will add a few MB.

### What differs on Windows

Run on Windows 11 with Python 3.14 (2026-11-26): the test suite, and a REPL
session with the mock backend. The kernel and the bundled plugins work
there; these are the differences.

| what | on Windows | where |
|---|---|---|
| a plugin's memory ceiling (`memory_mb`) | not applied | `MEMORY_MB`, kernel/manifest.py |
| `proc.stop` and shutdown | end a command's tree only while the command itself is still running (above) | kernel/syscalls/proc.py |
| `shell="default"` | cmd.exe, not /bin/sh: only plain words are read, with `&&`, `||`, `|` and `&` between commands, so a line with a quote, a backslash or a `%` always asks, with no "always" (POLICY.md §2). A list with no shell is judged as on Linux | `WINDOWS`, kernel/commands.py; `_invocation`, kernel/syscalls/proc.py |
| symlinks | an account may make them only with Developer Mode on, or as an administrator; without that, the guards against links were not exercised there (their tests skip) | kernel/manifest.py, kernel/syscalls/fs.py |
| closing a `net.http` or `net.websocket` stream from another thread | ends a read waiting on it only once the socket is really closed, so `_hang_up` detaches and closes it after the shutdown (on Linux the shutdown alone does it) | `_hang_up`, kernel/syscalls/net.py and websocket.py |
| a connection to a closed port on this computer | refused after about 2 s of retries, not at once; below that `timeout=` it is reported as `timeout`, not `unreachable` | kernel/syscalls/net.py |
| the data folder | `%LOCALAPPDATA%\Second Brain` | kernel/paths.py |
| started with `pythonw`, so with no console | a command it runs can open a terminal window for a moment, since there is no console to share; started with a hidden console, none does (the script is in README.md, Install) | `GROUP`, kernel/syscalls/proc.py |
| a virus scanner or indexer holding a file just written | the kernel's own swaps into place wait for it, up to 1 s, and so does a plugin's `fs.move` | `replace`, kernel/store.py |

### The settings, for comparison

Five, all the kernel's own, kept in settings.json: `kernel.workspace`,
`kernel.approval_mode` (and `kernel.approval_mode_from`, the kernel's note of
the plugin it was chosen from), `kernel.max_download_mb`, and the standing
answers `kernel.standing` — one table keyed by capability method
(`proc.run`, `fs.write`, `notes.delete`; `code` for libraries, `pip` for installs), each with an
allow and a deny list of grants or `"*"` for the whole method. The standing
answers are written only by the person's "always" answers; the approval
mode changes only through `approvals.set_mode`.

Beside them, not a setting: `kernel.disabled`, the plugins the person turned
off, by name. Only `plugins.disable` and `plugins.enable` change it
(`config.write` finds no such setting), and uninstalling a plugin, or deleting
a never-installed one's files, takes it off; the key goes with the last name.

## 11. Not done yet

- The store (a plugin): fetching plugins from a source.
- Choosing between two plugins that provide the same capability.
- A user's "isolate this plugin" switch.
