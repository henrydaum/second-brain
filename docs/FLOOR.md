# The floor

The *floor* is the part of Second Brain that plugins cannot replace: the plugin
contract, the SDK, the boxes code runs in, the security policy, and (next) the
plugin manager. Everything else — conversations, the agent loop, the REPL, the
LLM backends, tools — is a plugin that stands on it.

This is the map. Boxes have their own document, [BOXES.md](BOXES.md); the tests
pin the details. Anything not yet decided is marked **open**.

Sources: Henry's spec and messages; the old Second Brain code; Cordis, the
DeepSeek Harness, and the paper Cordis is based on (notes in `~/research/`).

## 1. Vocabulary

| word | meaning |
|---|---|
| **plugin** | a Python file (`plugins/notes.py`), or a folder whose entry is `plugin.py` with helper files beside it, holding one class that subclasses `Plugin`. It has a `name`, settings, the capabilities it **requires**, and the capabilities it **provides**. |
| **capability** | a named set of methods, e.g. `db`. Not the plugin's name: the plugin `database` may provide `db`, and other plugins require `db`. |
| **method** | one callable of a capability, written `db.insert` and called as `sdk.db.insert(...)`. |
| **SDK** | the object every plugin method receives as its `sdk` argument. Every call on it goes out of the box to the floor. |
| **grants** | every method a plugin's files call through the SDK, found by the floor in the source. The most the plugin can ever be approved for. |
| **box** | where one plugin (or script run) executes: a child process, or — for code that ships with the app — inline in the floor. See BOXES.md. |
| **dispatch** | the single path every SDK call takes: find the provider, ask the policy, run it. |
| **security policy** | rates every method `always_safe` / `safe` / `always_unsafe` and asks the user for `safe` ones. Plugins never rate themselves. |
| **plugin manager** | (checkpoints 3–5) loads a plugin once everything it requires is provided, unloads it when something disappears, updates only the affected boxes. |

## 2. The plugin contract

```python
from secondbrain import Plugin, capability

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
```

The SDK arrives as an argument — Henry's choice, so an agent writing a plugin
can see where it comes from. Helpers that need it are handed it:
`save(sdk, row)`, or `Thread(target=self.tick, args=(sdk,))`.

The floor reads all of this by parsing — it never imports plugin code outside a
box. `secondbrain.manifest.read(path)` gives `requires`; `provides` (from the
`@capability` marks); `methods` with their parameters, return annotation and
docstring; `files` (every file reached by relative import, with its sha256);
`grants`; and `optional` (called but not required).

Rules, each refused with a message naming the file and line:

1. One `Plugin` subclass in the entry file, subclassing `Plugin` directly;
   `name` is a lowercase literal. No overriding `__init__` (use `on_load`).
2. Declarations are literals. `pip` entries are package names with optional
   versions — no flags, no URLs. Settings need a JSON-shaped `default`.
3. `provides` and `grants` are never written; the floor works them out. A
   plugin may not require what it provides.
4. Every provided method says its capability, `@capability("db")`, and nothing
   else — safety is the floor's. (A typo such as `"bd"` makes a second
   capability; `main.py` lists each plugin's provides, which shows it.)
5. Hooks are `def on_load(self, sdk)` / `def on_unload(self, sdk)`. Provided
   methods start `(self, sdk, ...)`; no other decorators, no `*args`, not async
   (yet), defaults are JSON literals (arguments cross as JSON; `**kwargs` is fine).
6. The SDK is the name `sdk`: `sdk.<capability>.<method>(...)`,
   `sdk.call("cap.method", ...)` with a literal name, `sdk.Failed` /
   `sdk.Denied` / `sdk.available()`, or handed to a function. It can't be
   stored, assigned or renamed, and there is no `self.sdk` — each would hide a
   call from the grants list.
7. A single-file plugin imports no sibling files; a folder plugin's relative
   imports stay inside its folder. No symlinks.

Errors plugins see: `sdk.Failed` (`.error` message, `.code` reason such as
`unavailable`, `timeout`, `invalid_argument`) and `sdk.Denied`, a kind of
`Failed` — `except sdk.Failed` catches both; catch `sdk.Denied` first to tell a
refusal apart.

Settings: the box gives the plugin `self.settings` — declared defaults, with
stored values (the floor's `settings.json`) on top, then any values passed
when it is opened.

## 3. The SDK and the syscalls

`sdk.db.insert(...)` is sugar for `sdk.call("db.insert", ...)`, which sends the
call to the floor (see BOXES.md for how) and returns its result or raises.
Arguments may be positional or keyword. A method that `yield`s returns a stream
the caller iterates; `handle(obj)` returns a reference (BOXES.md §5).

Some capabilities are provided by the floor itself — the **syscalls**, in
`floor/syscalls/`, one module per capability — and look exactly like plugin
ones to plugin code. They are always there and no plugin may provide one of
the same name. Each receives a **Caller** from the floor (who is asking, and
through which chain), so a plugin can't act under another's name. They are
the only doors to the outside world: `log`, `fs`, `net.http`, `proc`,
`scripts.run`, `config` / `secrets`, `paths.get`, `plugins`, `app.stop` —
plus `stream.next / close`, which the SDK calls itself. What's in and why:
[SDK_BUILTINS.md](SDK_BUILTINS.md); how: [SYSCALLS_PLAN.md](SYSCALLS_PLAN.md).
Everything else (the database, the Timekeeper, conversations) is a plugin,
most of them bundled with the app.

## 4. The security policy (floor/policy.py)

**Being redesigned — the next step.** Henry, 2026-11-20: grants last for the
chain of provenance only; the only lasting permissions are four standing
lists in the floor's settings (sites, writable folders, commands, script
imports). The description below is the interim model.

- Ratings are the floor's. Core methods carry theirs (`log.*` always safe).
  Every method a plugin provides is **safe** by default: calling it needs
  approval, so capabilities plugins add get the same scrutiny as the core.
- A **safe** call is allowed only if it is in the caller's `grants` (else
  refused as `undeclared`) and the caller holds a grant for it.
- Grants come from the user — asked once for the plugin's whole remaining list;
  "always" is kept in memory for the session, "once" allows that call, "no" is
  refused (and not asked again for 30 s) — or from trust: a plugin that ships
  with the app (bundled) holds its whole list. Installing a store plugin
  (checkpoint 3) is where its list will be approved.
- A grant belongs to `<tree>:<name>`, so a workspace draft never inherits the
  grants of the installed or bundled plugin of the same name.
- The **chain** records who started the work and which plugins it went through
  (`user → caller → cleaner`). When P calls Q, Q's calls are judged under Q's
  grants. Asking needs the user at the root; otherwise the call is refused
  (`unattended`), never left waiting. Best effort: a plugin's own thread can
  claim to be part of a call the user is making, and get a question asked.
- **open:** a grant survives edits to the plugin's code as long as its grants
  list doesn't grow — an agent can rewrite an approved workspace script to do
  something else with the same methods. Re-asking whenever workspace code
  changes would close that.

## 5. The plugin manager (checkpoints 3–5, next)

Follows the paper's lifecycle, the simplest thing that is provably right:

- States, after DeepSeek's (Henry, 2026-11-20: keep this discipline, which the
  old Second Brain lacked), as an explicit state machine where every
  transition goes through one checked function:

  `PENDING → LOADING → ACTIVE (or FAILED) → UNLOADING → DISPOSED`

  PENDING: known, waiting for its required capabilities. LOADING: box starting,
  `on_load` running. ACTIVE: its capabilities are visible. FAILED: loading
  raised; not retried until something changes. UNLOADING: capabilities hidden,
  waiting for dependents to unload, then undoing its effects. DISPOSED: gone;
  a new load is a new instance.
- Each plugin remembers the **committed view** (which provider *instance* it
  loaded against, per required capability). After any change the manager
  recomputes the **target view** from active providers: different ⇒
  transition; missing ⇒ unload; same ⇒ nothing. Only plugins requiring a
  changed capability are looked at.
- One active provider per capability (already enforced by dispatch). **open:**
  how the user picks between two installed providers of `db`.
- Consumers unload before providers; providers load before consumers. Cycles
  are detected from declarations; both sides stay inactive, user warned.
- Optional capabilities: the plugin's SDK method list is refreshed live (the
  wire's `table` message); it is not reloaded.
- Already in place for it: boxes stop cleanly (hide capabilities, let calls in
  flight finish, `on_unload`, end), a crashed box steps aside on its own.

## 6. Undo: unload only

Everything a plugin sets up through the floor while loaded (capabilities it
provides, listeners, timers) is undone on unload. Work it does *with* its
capabilities (rows inserted, files written) is not. Henry, 2026-11-20: undoing
a plugin's whole history "would not only defeat the purpose of ever using them,
but also would be nearly impossible to implement since actions can be
intertwined and are very time dependent." Uninstall (checkpoint 4) reverses
only what installation did, from the record written at checkpoint 3.

## 7. Folder layout

```
second-brain/        the checkout — code only, never written at run time
  main.py            bootstrap: folders, logging, discover plugins, report
  floor/             the kernel — never imported by plugins
    paths.py         every path, in one table (trees, roots, locate)
    log.py           logging setup        store.py      the floor's JSON files
    discovery.py     find plugins, read manifests, run the validator
    validator.py     the bouncer
    syscalls/        the built-in SDK: log, fs, net, proc, scripts, config, paths, plugins, app
    boxes.py         process and inline boxes; open_plugin, run_script
    dispatch.py      the one call path    policy.py     ratings, grants, chain
    handles.py       handles and streams
  secondbrain/       what plugins import (stdlib only; the only code inside a process box)
    plugin.py  sdk.py  manifest.py  wire.py  loader.py  box.py
  bundled/           plugins and scripts that ship with the app
  templates/         a worked example plugin
  tests/  docs/

data folder (~/.local/share/second-brain, or $SECOND_BRAIN_DATA) — everything mutable
  settings.json  plugins.json  logs/  temp/      (the floor keeps no database)
  installed/plugins  installed/scripts    the store's
  workspace/plugins  workspace/scripts    the agent's
```
Plugins are found workspace → installed → bundled; the first plugin with a
given name wins. Code imports `floor.paths` and reads `paths.X`; it never
copies a path.
