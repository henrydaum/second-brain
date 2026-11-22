*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# Syscalls — implementation plan

The built-in SDK methods every plugin gets, provided by the floor itself
(renamed from "core"). What's in and out was settled in
[SDK_BUILTINS.md](SDK_BUILTINS.md), with Henry's changes: the plugin store is a
plugin (so no `plugins.install/uninstall`), the database is a plugin if
possible, config stays in the floor, `fs.mkdir` stays.

The security policy comes after this. This plan builds every syscall with
the ratings from the old appendix as *flat* placeholders, and leaves a hook
for the path- and host-aware rules the policy step will write.

## 1. The list

| capability | methods | notes |
|---|---|---|
| `log` | debug, info, warning, error | built; moves into the package |
| `fs` | read, read_bytes, write, write_bytes, stat, exists, list, search, move, delete, mkdir, temp | 12 |
| `net` | http | downloads with `to_file`; JSON with `parse="json"` |
| `proc` | run, start, status, stop | `start` returns a handle |
| `scripts` | run | runs a script in a fresh process box |
| `config` | read, write | settings, the floor's and plugins'; `secret_*` values come back as handles |
| `secrets` | reveal | plaintext of a secret setting, for libraries that open their own sockets |
| `paths` | get | workspace, scripts, temp, data, python, platform |
| `plugins` | list, describe, validate, load, unload | load/unload wait for the plugin manager (checkpoints 3–5) |
| `app` | stop | `restart=True` too |
| `stream` | next, close | built; internal (the SDK calls them) |

**Not included:** `env.read`, my call. A process box's environment is
scrubbed on purpose, and a credential belongs in a `secret_*` setting, which
already gets handles and `secrets.reveal`. If reading API keys from the
environment turns out to matter, a setting can fall back to an environment
variable of the same name — that keeps one door instead of two.

**`db` is not a syscall.** It becomes a bundled plugin, as you'd like (§5
covers what the floor stores without it).

## 2. Where the code goes

```
floor/syscalls/
  __init__.py     the registry: SYSCALLS, methods(), names(); the Caller passed to every method
  log.py          (moved from core.py)
  fs.py           ported from the old sandbox/handlers/fs_net.py + walk.py (list/search engine)
  net.py          ported from fs_net.py's net.http (gzip/deflate, caps, to_file, redirects)
  proc.py         ported from fs_net.py's proc.* and shell.py's invocation building
  scripts.py      wraps floor.boxes.run_script
  config.py       config.read/write + secrets.reveal; secret handles
  paths.py        paths.get
  plugins.py      list/describe/validate now; load/unload with the manager
  app.py          app.stop
floor/store.py    the floor's own persistence (§5)
```

One shape for every syscall — the pattern `core.py` already has, with one
change: a method receives a **Caller** instead of a bare name, because several
need more than a name (`scripts.run` runs the script as part of the caller's
chain; the policy will need the caller's tree):

```python
class Fs:
    name = "fs"
    rating = Rating.SAFE                       # flat placeholder until the policy step

    def read(self, caller: Caller, path: str) -> str: ...
    def write(self, caller: Caller, path: str, data: str, mode: str = "overwrite") -> None: ...
```

`Caller` = the plugin's name and key (`workspace:notes`), its tree, and the
chain. The plugin never supplies it; dispatch builds it.

## 3. What is ported, and what is left behind

The old handlers are sound and well tested; most of the work is porting them
onto the new shape and deleting what existed only for the old kernel.

- **fs** (old: ~700 lines across `fs_net.py` + `walk.py`): keep the behaviours
  the old docs promise — `write` creates parent folders; `list` and `search`
  have the plain and the tree-walking shapes (prunes `.git`, `node_modules`…,
  never follows symlinks, caps the walk, uses ripgrep when installed); read
  caps with `truncated`; `stat` / `exists` share one lookup; `temp` hands out
  paths under the data folder's `temp/`. Relative paths resolve against the
  agent workspace, never the box's working folder.
- **net** (~300 lines): one `http` with `{status, body, headers, truncated}`;
  HTTP error statuses are answers, not failures; gzip/deflate undone, bounded;
  `to_file` streams to disk with a size ceiling and deletes partial files;
  redirects returned, not followed (except same-host inside a download);
  secret handles substituted on the way out, after the policy decided.
- **proc** (~250 lines + the invocation part of `shell.py`): `run` returns
  `{code, stdout, stderr}`; `start` returns a handle (our handles replace the
  old integer ids), output teed to a log file; `status(handle, tail)`;
  `stop` escalates SIGTERM → SIGKILL on the process group. The old shell
  *recognizers* belong to the policy step.
- **Left behind**: the Request/Result classes, the 112-type enum and its
  mirrored SDK, `ledger` rows per request (a floor ledger comes back with the
  policy if wanted), per-user views, `proc.list`, `http_json`, `iter_bytes`.

## 4. Errors and retries

Every failure is `sdk.Failed` with a **code** (`not_found`, `too_large`,
`timeout`, `unavailable`…) and a **retryable** flag set by the syscall that
failed — a locked file or a network timeout says yes, a bad argument says no.
`retryable` is new on the wire (one field); it is what makes `retry` (§6)
work.

## 5. What the floor persists, with `db` as a plugin

**How the DeepSeek Harness does it** (a sub-agent read their code:
`~/research/dsh-persistence.md`): there is no JSONL, journal or install record
for plugins anywhere. Their JSONL is the conversation log — and it is a
plugin. What the floor persists is a handful of declarative files in the
profile folder (`package.json` with installed packages and the ordered list
of selected bundles, a YAML file of per-plugin settings, a small
compatibility file), each rewritten whole through a temp file and rename,
under a lock file holding the owner's PID. Their floor has no database at
all; SQLite exists only inside plugins. Install keeps a before-copy of the two
package files *in memory* and restores it if the install fails — so a crash
mid-install loses it; there is no startup recovery. Uninstall has no record of
what install did: it deselects, reloads (which undoes the runtime effects),
and removes the package. Plugin settings overrides, approvals and plugin data
are left behind.

**Proposal for us — the same idea, one step further:**

- **No SQLite in the floor.** `floor/store.py` keeps a few JSON files in the
  data folder, each rewritten atomically (temp file, fsync, rename):
  - `settings.json` — setting values, the floor's and each plugin's;
  - `approvals.json` — the grants the user gave (today in SQLite);
  - `plugins.json` — per plugin: where it came from, its digest, enabled or
    not, and an **install record**: the list of effects installation performed
    (files placed, pip packages added, settings defaults written). Uninstall
    walks it backwards and then drops the entry — your "undo the installation
    effects as they occurred", without replaying history.
- **A pending-operation file for crash safety**, which DeepSeek lacks: before
  an install or uninstall touches anything, write `pending.json` with the
  planned steps; delete it when done; at startup, finish or roll back the one
  operation it names.
- **JSONL only where history is the point** — the conversation log, later, in
  its own plugin, exactly as DeepSeek does.
- `floor/database.py` goes away; the `db` plugin owns its own SQLite file.
  The floor's files are protected from `fs` syscalls (the policy step).

This is the groundwork for checkpoints 3–4; this plan only builds `store.py`
with `settings.json` and `approvals.json`, because config and the policy
need them now.

## 6. The old helper methods — decided: not built

Henry, 2026-11-20: "ignore the helpers … they can be replicated fairly easily."
The analysis below is kept for the record.

These ran inside the box and never reached the kernel:

| old helper | what it did | proposal |
|---|---|---|
| `sdk.path.join / parent / name / stem / suffix / within / relative / normalize…` | path string arithmetic, cross-platform, never touching disk | **Keep.** Our validator sends any plugin importing `os` or `pathlib` to a process box, so plugins need path handling that doesn't. |
| `sdk.md.table / card / plain / align_tables` | build Markdown tables and cards for chat output | **Keep** — agents format results constantly. |
| `sdk.text.truncate` | shorten text with a marker | **Keep** (tiny). |
| `sdk.retry(fn, attempts=3, backoff=0.5)` | retry a call that failed *transiently*; never retries a refusal | **Keep**, with `retryable` on failures (§4). |
| `sdk.ok(data, llm_summary=, attachments=)` | attach "what to tell the model" and files for the user to a result | **Drop from the floor.** It's a convention between tools and the agent loop, so the agent plugin defines it. |
| `sdk.fail(msg)`, `sdk.respond(value)` | fail or return early | **Drop** — raise `sdk.Failed`, or return. |
| `sdk.budget()` | how much of the call's time is left | **Later**, as a syscall if long scripts need it (the floor knows the clock). |

**Where they live:** not on `sdk`. I'd make them a plain import —
`from secondbrain.helpers import path, md, text, retry` — so the rule an agent
learns is simple: *everything on `sdk` leaves the box and is checked;
everything imported runs locally and is free.* (The old SDK mixed the two and
needed a paragraph explaining `sdk.path` vs `sdk.paths`.) It also keeps the
grants list clean: the manifest would otherwise read `sdk.path.join` as a
call to a capability called `path`.

## 7. Order of work

1. Package skeleton: `floor/syscalls/`, `Caller`, move `log` and `stream` in;
   rename `core` everywhere; dispatch passes a Caller. Tests stay green.
2. `store.py` + `config` + `secrets` + `paths` (approvals move from SQLite to
   `approvals.json`; `floor/database.py` and main.py's plugins table go).
3. `fs` (the biggest piece), with the walk/search engine.
4. `net.http`, tested against a local HTTP server started by the tests.
5. `proc`, with handles for `start`.
6. `scripts.run`, `plugins.list / describe / validate`, `app.stop`.
7. `secondbrain/helpers.py` and `retryable`.
8. Each syscall tested twice: directly, and from a real plugin in a process
   box and inline (same answers, same errors). Then verifier sub-agents.
9. A first new `docs/SDK.md` — the agent's guide — written from the built
   code, since the old one is what agents read to write plugins.

Ratings stay flat placeholders throughout (reads safe, writes/deletes/
egress/processes ask). The policy step then replaces them with rules on
arguments: workspace vs elsewhere, allowed hosts, protected files, recognized
commands.

Rough size: ~1,300 lines of floor code (most of it ported), plus tests.
