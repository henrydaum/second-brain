# Boxes

A **box** is where one plugin (or one script run) executes, with an SDK, so
that everything its code does through the SDK comes back to the kernel as a call
the kernel can check. Built at checkpoint 2. Code: `kernel/boxes.py` (the
kernel's side), `kernel/sandbox.py` (the inside), `kernel/wire.py`
(the messages between them, described in its docstring), `kernel/loader.py`,
`kernel/dispatch.py`, `kernel/handles.py`, `kernel/validator.py`.

Background research (old code, measurements): `~/research/box-lifecycle.md`,
`box-wire.md`, `box-objects.md`; the verifiers' reports: `verify-wall.md`,
`verify-life.md`, `verify-design.md`.

## 1. Using them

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

## 2. Two kinds, one interface

| kind | what | used for |
|---|---|---|
| process | a child `python -I` talking JSON lines over pipes | everything the app didn't ship; any code the validator says needs one; every script |
| inline | the same loader and SDK in the kernel's own process | every plugin in the app's own `bundled/` tree: bundled code is trusted as it is, whatever it imports (the trusted/untrusted split is for the workspace and installed trees) |

Both run the same loader, give the code the same SDK, send every call through
the same `dispatch()`, and JSON-normalise every value — with the same size
limit and errors — so a plugin behaves identically wherever it runs.

**What a process box buys** (measured and tested): a crash, a memory leak or a
runaway loop stays inside it (the memory ceiling, `memory_mb`, is applied on
Linux only); it can be killed (threads can't); a hung call times out;
C-library output can't corrupt the kernel; it starts with a clean environment (no API keys in `os.environ`) and can't import kernel code by
default. Cost: ~150 µs per call (inline ~12 µs), ~100 ms to start plus its own
imports, ~20 MB idle.

**What it does not buy, by design: a security wall.** The child runs as the
same user; a determined plugin can read the kernel's environment from
`/proc`, write to the data folder and re-import kernel code (a verifier did all
three). Henry, 2026-11-20: boxes "are there to provide system resource
containerization, not prevent filesystem access. The entire role of that goes
to the security policy" — fine-grained rules on every SDK call, rather than
one broad OS container as DeepSeek does.

Without that wall, trust in `bundled/` is only as good as that folder's
write permissions: a verifier's workspace plugin wrote a new file into
`bundled/plugins/`, which the kernel then loaded inline and trusted. That write
went around the SDK: the plugin called `open()` itself, which the validator
then only warned about (it is now refused: see §3). Code that does its own
I/O now needs approval before it runs, as the old design did for scripts with
foreign imports (POLICY.md §3).

A timeout kills the provider's whole process, so one caller's runaway call
stops that plugin for every caller; it then steps aside and can be reopened.

**Inline means trusted.** Inline code shares the kernel's memory; a verifier
showed a validator-clean inline plugin can reach the kernel's objects (through
stack frames) and run a shell (`posix.system`). So inline is only for code
that ships with the app. That changes the table agreed earlier, which had store
plugins inline too.

## 3. Loading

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

## 4. Calls

- Every SDK call — a syscall, another plugin's capability, reading a stream —
  arrives at `Dispatcher.dispatch(chain, method, args, kwargs)`. The chain says
  who started it and which plugins it passed through; the kernel sets it,
  never the box.
- Calls carry ids, so one box serves several at once and A → B → A works.
- Timeouts (plugin-to-plugin calls: 300 s, or the plugin's own `timeout`; `on_load`: the
  plugin's `timeout`, at least 60 s and at most 10 minutes; scripts: their own `timeout`, 60 s by
  default) count everything a call does, including the plugins it calls, except
  time spent waiting for the user to answer a dialog — which has no time limit. A process box
  that runs over is killed; an inline call can only be abandoned (it keeps its
  thread). Reading a stream has no limit (§5: a stream may be quiet for as
  long as its reader will wait); closing one is held to the provider's
  per-call limit.
- Errors cross unchanged: `Denied` stays `Denied`, with its code, through any
  number of boxes. A plugin exception becomes `Failed` (code `error`) and the
  box stays up. A crashed box answers everything in flight with `box_exited`
  — saying its exit code and last output — and steps aside, so callers then
  get `unavailable` and it can be opened again.
- A box may have at most 64 requests waiting on the kernel; more are refused
  (`busy`) rather than queued.

## 5. Objects: handles and streams

Live objects never cross; data and references do.

- **Data**: text, numbers, lists, dicts, bytes. Up to 16 MiB per message;
  bigger belongs in a file, passed by path.
- **Handles**: a method returns `handle(obj)`; callers get a `Handle` and pass
  it back to the owner's own methods (`sdk.pdf.page_text(doc, 3)`), where the
  owner's code receives the real object. The kernel mints the token; a box
  can't forge or borrow one. Handles die with their owner; one owner may have
  1000 open at once.
- **Streams**: a method that `yield`s. The caller just iterates
  (`for chunk in sdk.llm.stream(req)`). Each read is one call into the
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

So an LLM backend is an ordinary plugin: it imports its provider library (so it
runs in a process), keeps the client in `on_load`, and provides
`llm.complete` / `llm.stream` over plain dicts. A parser provides
`parse.text(path)`; its images and tables never leave its box.

## 6. Scripts

A script is a file with a module-level `def main(sdk, **kwargs)` (any
function whose first parameter is `sdk` can be the entry), or a folder
`scripts/<name>/main.py` with helper files beside it, read exactly as a
plugin folder is (every file hashed and validated; `from .helper import x`).
`run_script` reads and validates it, runs it in a fresh process box (named
`script:<name>`), and returns `{"value": what the function returned,
"printed": what it printed}` — whoever ran a script wants its output, so a
script's `print` comes back to the caller (a plugin's still goes to the
log); if the script fails, the end of what it printed rides on the error. `scripts.run_code` runs source text the same way, from a file the
kernel keeps in its temp folder for the length of the run. Its grants are found the
same way as a plugin's. Whether its code may run is judged like a plugin's
(POLICY.md §3), with the caller's chain.

## 7. Not done yet

- Installing plugins (pip, the store). Loading, unloading and live SDK
  updates are built: LIFECYCLE.md.
- A user's "isolate this plugin" switch.
