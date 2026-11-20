# The floor

The *floor* is the part of Second Brain that plugins cannot replace: the plugin
contract, the SDK, the plugin manager, boxes, and the security policy. Everything
else — conversations, the agent loop, the REPL, the LLM backends, tools — is a
plugin that stands on it.

This document is the design we are building toward. It is short on purpose; the
tests pin the details. Where a decision is still open it is marked **open**.

Sources: Henry's spec and messages; the old Second Brain code; Cordis, the
DeepSeek Harness, and the paper Cordis is based on (notes in `~/research/`).

## 1. Vocabulary

| word | meaning |
|---|---|
| **plugin** | one Python file holding one class that subclasses `Plugin`. It has a `name`, settings, the capabilities it **requires**, and the capabilities it **provides** (read from its `@capability` marks). |
| **capability** | a named set of methods, e.g. `db`. The name is not the plugin's name: the plugin `database` may provide `db`, and other plugins require `db`. |
| **method** | one callable of a capability, written `db.insert`; called as `self.sdk.db.insert(...)`. |
| **grants** | every method a plugin's code calls through the SDK, worked out by the floor from the source. It is what the user's approval of the plugin covers. |
| **SDK** | the object handed to every plugin (`self.sdk`). Its surface is the table of methods currently available; plugins extend it just by providing capabilities. |
| **box** | a subprocess that runs one plugin (or script) with an SDK inside. Every SDK call leaves the box as a **request** and comes back as a **result**. |
| **plugin manager** | loads a plugin once everything it requires is provided, unloads it when something it requires disappears, and updates only the affected boxes when a capability changes. |
| **security policy** | rates every request `always_safe` / `safe` / `always_unsafe` and routes the unsafe ones to the user. Plugins never rate themselves. |

## 2. The plugin contract (checkpoint 1)

```python
from secondbrain import Plugin, capability

class HealthTracker(Plugin):
    name = "health_tracker"
    description = "Track daily health numbers."
    requires = ["db"]                  # capabilities; loading waits for them
    pip = []                           # pip packages to install first
    settings = {"units": {"default": "metric", "description": "metric or imperial"}}

    def on_load(self): ...             # runs once everything in requires is provided
    def on_unload(self): ...           # release threads/sockets; SDK changes are undone by the floor

    @capability("health")              # provides health.log_steps
    def log_steps(self, day: str, steps: int) -> None:
        self.sdk.db.insert(table="health", row={"day": day, "steps": steps})

    @capability("health")              # provides health.summary
    def summary(self, days: int = 7) -> str:
        rows = self.sdk.db.query(table="health", limit=days)
        try:
            return self.sdk.charts.draw(rows=rows)     # optional: used, not required
        except self.sdk.Failed:
            return str(rows)
```

The floor reads all of this by parsing the file — it never imports plugin code
outside a box. `secondbrain.manifest.read(path)` gives:

- `requires` — capability names (`"db"`, not `"db.insert"`).
- `provides` — the capabilities named in the `@capability(...)` marks, in order: `("health",)`.
- `methods` — each provided method with its capability, parameters (names,
  annotations, literal defaults), return annotation and docstring; enough to
  validate calls at the box boundary and describe tools to an LLM later.
- `grants` — every `capability.method` the code calls: `("charts.draw", "db.insert", "db.query")`.
- `optional` — capabilities used but not required (`("charts",)`). If one is
  missing, the call raises `sdk.Failed`; the plugin is not held back or
  reloaded because of it.

Rules (each refused with a message naming the file and line):

1. One file, one class subclassing `Plugin` directly. `name` is a lowercase literal.
2. Declarations are literals. `pip` entries are package names with optional
   versions — no flags, no URLs. Settings need a JSON-shaped `default`.
3. `provides` and `grants` are never written; the floor works them out. A
   plugin may not require what it provides. Because `provides` comes from the
   marks, every provided capability has methods (the paper's "total on
   provision" rule holds by construction).
4. Every provided method says its capability: `@capability("db")`. Nothing else
   may be passed — safety is the floor's. (A typo such as `"bd"` creates a second
   capability rather than an error; `main.py` lists each plugin's `provides`,
   which makes one visible.)
5. Provided methods: no other decorators, no `*args`, not async (yet), not named
   like a `Plugin` attribute; defaults must be JSON literals (they cross a process).
6. The SDK may only be used as `self.sdk.<capability>.<method>(...)`,
   `sdk.call("<capability>.<method>", ...)` with a literal name, `sdk.Failed` /
   `sdk.Denied`, `sdk.available()`, or via a local `sdk = self.sdk`. Plugins may
   not override `__init__` (use `on_load`). Passing the SDK around or
   storing part of it is refused, because then the floor could not see what the
   plugin calls. No renaming `Plugin`/`capability`/`secondbrain` on import.

Errors plugins see: `sdk.Failed` (has `.error`), and `sdk.Denied`, a kind of
`Failed`, so `except self.sdk.Failed` catches everything and `except
self.sdk.Denied` first tells a refusal apart.

Settings are stored by the floor, keyed `<plugin>.<setting>`, and read as
`self.settings["units"]` (the floor supplies defaults — not wired yet).

## 3. The SDK

`self.sdk` is built from a table of methods the floor gives it:
`sdk.<capability>.<method>(...)`. There is one primitive under it:
`sdk.call("db.insert", ...)`, which (in a box) sends a request out and returns
the result's data or raises `Failed` / `Denied`. Arguments may be positional or
keyword; they travel as JSON either way.

The table has two parts. Plugin code cannot tell them apart:

- **Core** — methods the floor itself provides, in `floor/core.py`. Always
  present, never replaced by a plugin (discovery refuses a plugin that provides a
  core capability). Each core method receives the calling plugin's name from the
  floor, so a plugin cannot act under another's name. Today: `log.debug / info /
  warning / error`, which write to `logs/second-brain.log` in the data folder
  as `plugin.<name>`. Filesystem access and the rest follow later; the bar for
  adding one is "this cannot be a plugin".
- **Plugin-provided** — everything marked `@capability`. Comes and goes with its
  provider; the floor swaps the table in place (`sdk.update`), no restart.

The floor's own logging uses the same file: `main.py` calls `floor.log.setup()`
once and floor code logs with `logging.getLogger("floor.<part>")`.

## 4. Approvals: grants and the call chain (checkpoint 2)

The old `requests = [...]` list existed so that one approval could cover a
plugin's calls. It is now extracted, not written: `grants`. Tested against the
old bundled plugins, a hand-written list had drifted from the code in several
places; an extracted one cannot.

- Approving plugin P means "P may make the calls in P.grants".
- When P calls Q, Q's calls run under Q's grant, not P's. The floor keeps the
  **call chain** (who asked, through whom) for every request, so a prompt can
  say "health_tracker → charts wants to write a file".
- `grants` only ever *reduces* prompts. It never decides safety: ratings live in
  the floor, per method. A call outside the grant goes to the user.
- The parser is a convenience, not the security boundary. In Python a
  determined plugin can reach an object through `getattr`, `vars` and the like;
  a verifier found several such routes. The guarantee comes from the floor
  checking, at dispatch time and outside the plugin's process, that each call is
  inside the caller's grant — then any parser blind spot degrades to a prompt.
  The box validator additionally refuses `exec`/`eval`/`getattr`/`vars` and
  underscore attribute access.
- Nobody attending ⇒ refuse, never block.

## 5. The plugin manager (checkpoints 3–5)

Follows the paper's lifecycle, because it is the simplest thing that is provably right:

- Lifecycle states, after DeepSeek's (Henry, 2026-11-20: keep this discipline,
  which the old Second Brain lacked), as an explicit state machine:

  `PENDING → LOADING → ACTIVE (or FAILED) → UNLOADING → DISPOSED`

  PENDING: known, waiting for its required capabilities. LOADING: its box is
  starting and `on_load` is running. ACTIVE: its capabilities are visible to
  others. FAILED: loading raised; not retried until something changes.
  UNLOADING: its capabilities are already hidden; waiting for dependents to
  finish unloading, then undoing its effects. DISPOSED: gone; a new load is a
  new instance. Every transition goes through one function that checks it is
  legal.
- It remembers the **committed view**: for each required capability, *which
  provider instance* it loaded against. After any change the manager recomputes
  the **target view** from currently *active* providers. Committed ≠ target ⇒
  transition. Missing capability ⇒ unload. New provider instance ⇒ unload then
  reload. Same provider ⇒ nothing. Only plugins that require a changed
  capability are looked at.
- One active provider per capability. Two installed plugins may both provide
  `db` (e.g. sqlite and postgres backends); the manager activates one and
  reports the other (discovery already lists these as conflicts). **open:** how
  the user picks.
- Teardown order: a provider is marked *unloading* first (dependents stop seeing
  it), waits until no dependent is still committed to it, then undoes its
  effects. Consumers unload before providers; providers load before consumers.
  No load order is ever configured — it emerges.
- Cycles are detectable from declarations; both sides stay inactive, user warned.
- A plugin that needs an *optional* capability's arrival to be noticed gets its
  SDK table refreshed live; it is not reloaded.

## 6. Undo: unload only

Everything a plugin sets up through the floor while loaded — capabilities it
provides, listeners, timers, child plugins — goes on an in-memory undo list,
last in first out, and is undone on unload. This is what Cordis does; it is
never persisted, because it runs on every unload, including shutdown.

Work a plugin does *with* its capabilities (rows it inserts, files it writes)
is not undone. Henry, 2026-11-20: undoing a plugin's whole history on uninstall
"would not only defeat the purpose of ever using them, but also would be nearly
impossible to implement since actions can be intertwined and are very time
dependent." Neither Cordis nor the DeepSeek Harness does it either.

Uninstall (checkpoint 4) reverses only what *installation* itself did: files
copied, pip packages that nothing else needs, settings registered. The install
record written at checkpoint 3 says what those were.

## 7. Boxes and the security policy (checkpoint 2)

- A box is `python -m secondbrain.box` with JSON lines over stdin/stdout, no
  pickle, a size cap — the old design's wire format, which was sound.
- `secondbrain/` is stdlib-only and is the only thing importable from a box.
  After import, the box re-derives the provided methods from the class and
  refuses a plugin whose code differs from its manifest.
- The validator checks imports against `sys.stdlib_module_names` plus a short deny
  list; non-stdlib ⇒ warning + mandatory subprocess. (`exec`, `eval`,
  `getattr` on the SDK and similar are the validator's job, not the manifest's.)
- An in-process path (same SDK, same request path, no pipe) for data-hungry plugins.
- Ratings live in the floor, attached to methods by the floor/user, never by the
  providing plugin. **open:** the default rating for a method a plugin adds —
  `safe` (ask the user, grantable) seems right.

## 8. Folder layout

```
second-brain/        the checkout — code only, never written at run time
  main.py            bootstrap: paths, database, discover plugins, report
  floor/             the kernel — never imported by plugins
                     paths.py  database.py  discovery.py  log.py (logging setup)  core.py (core SDK methods)
  secondbrain/       what plugins import: Plugin, capability, SDK, manifest reader — stdlib only
  bundled/plugins/   plugins that ship with the app
  templates/         a worked example plugin
  tests/  docs/

data folder (~/.local/share/second-brain, or $SECOND_BRAIN_DATA) — everything mutable
  database.db
  logs/  temp/
  installed/plugins  installed/scripts    the store's
  workspace/plugins  workspace/scripts    the agent's
```
Plugins are found workspace → installed → bundled; the first plugin with a given
name wins. All of this is spelled out once, in `floor/paths.py` (trees, roots,
`locate()`); code imports the module and reads `paths.X`, never copies a path.
