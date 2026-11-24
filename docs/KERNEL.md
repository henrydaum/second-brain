# The kernel

The *kernel* is the part of Second Brain that plugins cannot replace: the plugin
contract, the SDK, the boxes code runs in, the security policy, and the
loading and unloading of plugins. Everything else — conversations, the agent loop, the REPL, the
LLM backends, tools — is a plugin that stands on it.

This is the map. Boxes have their own document, [BOXES.md](BOXES.md); every
fixed number (timeouts, sizes) is in [LIMITS.md](LIMITS.md); the tests pin the details. Anything not yet decided is marked **open**.

Sources: Henry's spec and messages; the old Second Brain code; Cordis, the
DeepSeek Harness, and the paper Cordis is based on (notes in `~/research/`).

## 1. Vocabulary

| word | meaning |
|---|---|
| **plugin** | a Python file (`plugins/notes.py`), or a folder whose entry is `plugin.py` with helper files beside it, holding one class that subclasses `Plugin`. It has a `name`, settings, the capabilities it **requires**, and the capabilities it **provides**. |
| **capability** | a named set of methods, e.g. `db`. Not the plugin's name: the plugin `database` may provide `db`, and other plugins require `db`. |
| **method** | one callable of a capability, written `db.insert` and called as `sdk.db.insert(...)`. |
| **kind** | a label on a method saying what it is for (`kind="tool"`); a plugin, or the kernel, defines a kind and its members are listed and called through `sdk.kinds`. |
| **SDK** | the object every plugin method receives as its `sdk` argument. Every call on it goes out of the box to the kernel. |
| **tags** | a few named values (`conversation`, `turn`) that ride a chain of calls: set for a block with `sdk.scope(...)`, read with `sdk.context`; `sdk.caller` names the calling plugin. The kernel carries them and reads none. |
| **grants** | every method a plugin's files call through the SDK, found by the kernel in the source, plus `kind:tool` for every kind it reaches through `sdk.kinds`. A call that would need approval must be among them. |
| **box** | where one plugin (or script run) executes: a child process, or — for code that ships with the app — inline in the kernel. See BOXES.md. |
| **dispatch** | the single path every SDK call takes: find the provider, ask the policy, run it. |
| **security policy** | judges every call — free, ask or never — from its arguments, the chain, the code that will run and the user's standing grants. Every capability's rule is a `@policy` beside its method, the built-ins' and a plugin's own alike; a plugin's policy can only tighten. See POLICY.md. |
| **plugin manager** | (checkpoints 3–5) loads a plugin once everything it requires is provided, unloads it when something disappears, updates only the affected boxes. |

## 2. The plugin contract

```python
from kernel import Plugin, capability

class HealthTracker(Plugin):
    name = "health_tracker"
    description = "Track daily health numbers."
    requires = ["db"]                  # capabilities; loading waits for them
    pip = []                           # pip packages to install first
    settings = {"units": {"default": "metric", "description": "metric or imperial"}}

    def on_load(self, sdk): ...        # runs once everything in requires is provided
    def on_unload(self, sdk): ...      # release threads/sockets before the plugin goes

    @capability("health")              # provides health.log_steps
    def log_steps(self, sdk, day: str, steps: int) -> None:
        sdk.db.insert(table="health", row={"day": day, "steps": steps})

    @capability("health")              # provides health.summary
    def summary(self, sdk, days: int = 7) -> str:
        rows = sdk.db.query(table="health", limit=days)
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
        sdk.db.insert(table="weight", row={"day": day, "kg": kg})
```

The SDK arrives as an argument — Henry's choice, so an agent writing a plugin
can see where it comes from. Helpers that need it are handed it:
`save(sdk, row)`. A method run on a thread (`sdk.threading.start("_poll")`) is handed it too.

The kernel reads all of this by parsing — it never imports plugin code outside a
box. `kernel.manifest.read(path)` gives `requires`; `provides` (from the
`@capability` marks); `methods` with their parameters, return annotation,
docstring, `kind` and `meta`; `kinds` (the kinds it defines); `files` (every file reached by relative import, with its sha256);
`grants`; and `optional` (called but not required).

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
   capability; `main.py` lists each plugin's provides, which shows it.)
   A **kind** is a label saying what a method is for (`kind="tool"`), so the
   plugin that cares can list the members and call one chosen at run time
   (`sdk.kinds.list("tool")`, `sdk.kinds.call("tool", name, args)`, with the
   kind a literal). A plugin defines kinds in a literal `kinds` attribute:
   a description, fixed parameter names or a set of methods, the keywords
   members may give, and whether it is closed (only the definer calls). The
   kernel defines two closed kinds, `approval_mode` and `dialog`; a member
   of either is written `@capability("x", kind="approval_mode")` on
   `def name(self, sdk, question)` / `kind="dialog"` on `def show(self, sdk, dialog)`.
   Members are checked against their kind at load. `kinds` is reserved as a
   capability name and as a class attribute. The reference: SDK.md, "Kinds".
5. Hooks are `def on_load(self, sdk)` / `def on_unload(self, sdk)`. Provided
   methods start `(self, sdk, ...)`; no other decorators, no `*args`, not async
   (yet), defaults are JSON literals (arguments cross as JSON; `**kwargs` is fine).
6. The SDK is the name `sdk`: `sdk.<capability>.<method>(...)`, `sdk.Failed` /
   `sdk.Denied` / `sdk.available()`, or handed to a function. It can't be
   stored, assigned or renamed, and there is no `self.sdk` — each would hide a
   call from the grants list.
7. A single-file plugin imports no sibling files; a folder plugin's relative
   imports stay inside its folder. No symlinks. A script follows the same
   rule: one file, or a folder `scripts/<name>/main.py` with helpers beside it.

Errors plugins see: `sdk.Failed` (`.error` message, `.code` reason such as
`unavailable`, `timeout`, `invalid_argument`) and `sdk.Denied`, a kind of
`Failed` — `except sdk.Failed` catches both; catch `sdk.Denied` first to tell a
refusal apart.

Settings: the box gives the plugin `self.settings` — declared defaults, with
stored values (the kernel's `settings.json`) on top, then any values passed
when it is opened.

## 3. The SDK and the syscalls

`sdk.db.insert(...)` sends the call "db.insert" to the kernel (see BOXES.md for how) and returns its result or raises.
Arguments may be positional or keyword. A method that `yield`s returns a stream
the caller iterates; `handle(obj)` returns a reference (BOXES.md §5).

Some capabilities are provided by the kernel itself — the **syscalls**, in
`kernel/syscalls/`, one module per capability — and look exactly like plugin
ones to plugin code. They are always there and no plugin may provide one of
the same name. Each receives a **Caller** from the kernel (who is asking, and
through which chain), so a plugin can't act under another's name. They are
the only doors to the outside world: `log`, `fs`, `net.http`, `proc`,
`scripts`, `config` / `secrets`, `paths.get`, `plugins`, `app.shutdown` / `restart`, `info`,
`approvals`, `dialog`, `kinds`, `timers`, `threading` — plus `stream.next / close`, which the SDK calls itself. The reference:
[SDK.md](SDK.md).
`timers` is the kernel's clock: `sdk.timers.every(seconds, "_poll")` has
one kernel thread call one of the plugin's own methods (private ones included)
every so often, each tick a call into its box on a thread of its own under
the chain "plugin → name"; a plugin's timers go when it unloads.
`threading` runs a plugin's own methods on kernel threads:
`sdk.threading.start("_fetch", {...})` is one more call into the plugin's
box on the chain of the call that started it, and `join(ids)` collects the
results; a plugin's threads are forgotten when it unloads.
A syscall that yields (`net.http(stream=True)`) answers a stream the kernel
itself owns.
Everything else (the database, conversations) is a plugin,
most of them bundled with the app.

## 4. The security policy (kernel/security.py)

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
kernel's kind `approval_mode`) decides. A plugin that declares
`lockdown = True` puts everything beneath it in the chain in lockdown
whatever the setting; the user's "always allow" outranks both.

## 5. Loading and unloading plugins (kernel/registry.py, watcher.py, lifecycle.py)

Described in [LIFECYCLE.md](LIFECYCLE.md). The registry knows every plugin
and its state; the watcher reports that the folders changed; the lifecycle
alone changes states, on one thread, and settles by one rule after every
change: a plugin runs only while every capability it requires is provided by
an ACTIVE plugin. States, after Cordis:
`PENDING → LOADING → ACTIVE (or FAILED) → UNLOADING → DISPOSED`.
Installing plugins (pip, the store, the install record) is a separate system,
not built yet.

## 6. Undo: unload only

Everything a plugin sets up through the kernel while loaded (capabilities it
provides, timers; listeners, when there are any) is undone on unload. Work it does *with* its
capabilities (rows inserted, files written) is not. Henry, 2026-11-20: undoing
a plugin's whole history "would not only defeat the purpose of ever using them,
but also would be nearly impossible to implement since actions can be
intertwined and are very time dependent." Uninstall (checkpoint 4) reverses
only what installation did, from the record written at checkpoint 3.

## 7. Folder layout

```
second-brain/        the checkout — code only, never written at run time
  main.py            start the kernel and run until stopped
  kernel/            the kernel: one level of files, plus syscalls/
  bundled/           plugins and scripts that ship with the app
  docs/              this map, SDK.md, POLICY.md, ...; templates/ holds a worked example plugin and script
  tests/

data folder (~/.local/share/second-brain, or $SECOND_BRAIN_DATA) — everything mutable
  settings.json  installed.json  uninstall/  logs/  temp/      (the kernel keeps no database)
  installed/plugins  installed/scripts    the store's
  workspace/plugins  workspace/scripts    the agent's
```

The kernel's files, by the system each belongs to:

| system | files |
|---|---|
| plugin contract | `plugin.py` (the base class, `@capability`, `@policy`), `manifest.py` (a plugin's declarations, read without importing it), `kinds.py` (what a method is for: definitions, checks, members) |
| SDK | `sdk.py` (the object a plugin talks through: `sdk.fs.read`, handles, streams), `syscalls/` (the built-ins behind it: log, fs, net, proc, scripts, config, paths, plugins, app, info, approvals, dialog, kinds, timers, threading, terminal), `handles.py` (handles and streams on the kernel's side) |
| validator | `validator.py` (reads the code with `ast`, never imports it: may it run, can it be trusted) |
| sandbox | `boxes.py` (process and inline boxes from the kernel's side; `open_plugin`, `run_script`), `sandbox.py` (the inside of a box: loading the code, running its methods), `loader.py` (the files become a package, every byte checked), `wire.py` (one JSON object per line between a box and the kernel) |
| security policy | `policy.py` (verdicts, the chain, the modes, the standing answers), `rules.py` (the built-ins' own rules: folders, sites, commands, settings), `commands.py` (what a command line will run), `dialogs.py` (questions to the person: every answerer at once, first answer wins) |
| plugin watcher | `watcher.py` (notices that the plugin folders changed), `discovery.py` (finds plugin files and reads their manifests) |
| registry | `registry.py` (every plugin and its state), `lifecycle.py` (the only thing that loads and unloads), `installs.py` (what installing each plugin did) |
| shared | `dispatch.py` (the one path every call takes: it joins the sandbox, the policy and the SDK), `paths.py` (every path, in one table), `store.py` (the kernel's JSON files), `log.py` (logging setup), `run.py` (the dispatcher, lifecycle and watcher started together), `__init__.py` (the front door plugins import) |

Only `__init__.py`, `plugin.py`, `sdk.py`, `sandbox.py`, `wire.py` and `loader.py`
run inside a process box; they are stdlib-only and import nothing else from the
kernel (tests/test_plugin_contract.py pins it). Everything else is the kernel's own.

Plugins are found workspace → installed → bundled; the first plugin with a
given name wins. Code imports `kernel.paths` and reads `paths.X`; it never
copies a path.
