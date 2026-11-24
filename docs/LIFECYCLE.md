# Loading and unloading plugins (kernel/registry.py, watcher.py, lifecycle.py, run.py)

Built 2026-11-21. Installing and uninstalling (pip packages, settings,
`on_install` / `on_uninstall`, the record in `installed.json`) was added
2026-11-22 in kernel/installs.py; the lifecycle calls it when it loads a plugin
for the first time, when a plugin's files are deleted, and once after startup.
The rules are in docs/SDK.md, "Installing and uninstalling". The store that
fetches plugins from a source is to be a plugin.

## 1. Three parts, one job each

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
time of every file of every plugin. A plugin is reported only when it differs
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
settles.

## 2. The states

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
  capability, needing the user's approval to run its code (POLICY.md §3), or
  unloaded on request.
- **LOADING** — its box is starting and `on_load` is running.
- **ACTIVE** — callable; its capabilities answer in every plugin's SDK.
- **UNLOADING** — withdrawn; calls in flight finish; `on_unload` runs; the
  box stops. Then PENDING again.
- **FAILED** — not a loadable plugin, its load threw, or its box died. Left
  alone until its file changes or someone asks to load it.
- **DISPOSED** — the file is gone and the record dropped.

## 3. Settling: the one rule

A plugin runs only while every capability it requires is provided by an
ACTIVE plugin.

1. Any ACTIVE plugin whose provider is gone, or is no longer the one it
   loaded against, unloads — and before any plugin stops, the plugins that
   loaded against it stop.
2. Any PENDING plugin whose requirements are all met loads. Providers load
   before the plugins that need them, because the others are not ready until
   they are ACTIVE.
3. Repeat until nothing moves.

An edit is an unload and a load of one plugin. Its dependents follow, since
the provider they loaded against is gone. After every load and unload each
running box is sent the SDK's new method list. Two plugins that require each
other both stay PENDING. Two that provide the same capability: the first
loads, the second is FAILED and says who has it.

## 4. The five situations

1. **Startup** — `Kernel.start()`: scan, register everything as PENDING,
   settle, start the watcher.
2. **Creation** — the watcher reports; sync registers the new plugin; settle.
3. **Edit** — sync sees new hashes: unload it (dependents first), take the
   new manifest, settle.
4. **Deletion** — sync unloads it (dependents first), disposes the record,
   registers the shadowed copy if there is one, settles.
5. **Shutdown** — `Kernel.stop()`: stop the watcher; unload everything,
   dependents first; close the dispatcher. Ctrl-C and `kill` both do this.

## 5. The API

```python
kernel = Kernel(answerer=ask)      # kernel/run.py: dispatcher + lifecycle + watcher; ask(dialog) answers the person's dialogs
kernel.start()
kernel.lifecycle.list()           # every plugin: name, state, tree, provides, requires, error
kernel.lifecycle.load(name) / unload(name) / reload(name)
kernel.lifecycle.sync()           # read the folders now, don't wait for the watcher
kernel.wait(); kernel.stop()
```

As SDK methods:

| call | asks? | does |
|---|---|---|
| `plugins.list()` | free | the list above |
| `plugins.describe(name)`, `plugins.validate(path)` | free | as before |
| `plugins.load(name)` | free | load a pending or failed plugin |
| `plugins.unload(name)` | free | unload it, dependents first; it stays unloaded until `load` or an edit |
| `plugins.reload(name)` | free | unload then load |
| `app.shutdown()`, `app.restart()` | always | unload everything and stop, or start again |

"Free" is about the call. Whether a plugin's *code* may run is still judged
when it loads: code the validator can't see inside needs its libraries on the
allowed-imports list, or a yes from the user — which `plugins.load` can get
when the user is there, and startup cannot.

A plugin cannot wait for its own stop, so an unload or reload that would stop
the caller is taken and carried out after the call returns (the answer says
`scheduled`).

## 6. The active workspace

The kernel setting `kernel.workspace` names the folder that is watched and
freely writable (empty: the default, inside the data folder). The watcher
watches the settings file too; when the setting changes, the next sync swaps
the workspace tree, unloads the old workspace's plugins and loads the new.

## 7. Not done yet

- The store (a plugin): fetching plugins from a source.
- Remembering across restarts that a plugin was unloaded on request.
- Choosing between two plugins that provide the same capability.
