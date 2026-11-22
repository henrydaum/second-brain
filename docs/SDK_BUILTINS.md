*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# The built-in SDK — proposal

> Decided 2026-11-20 (Henry): keep list agreed, except the plugin store becomes
> a plugin (no `plugins.install/uninstall`), `db` becomes a bundled plugin if
> possible, config stays in the floor, `fs.mkdir` stays, `env.read` dropped,
> name = **syscalls**. The build plan is [SYSCALLS_PLAN.md](SYSCALLS_PLAN.md).

Which methods the floor itself should provide to every plugin (today in
`floor/core.py`), chosen from the old Second Brain's 132 request types
(`sandbox/guest/requests.py`, documented in the old `docs/SDK.md` and
`docs/SECURITY_CONTRACT_APPENDIX.md`). A proposal for Henry to mark up; nothing
here is built yet.

## The test for "built in"

A method belongs in the floor only if at least one of these holds:

1. **It is a door to the outside world** — disk, network, processes, the
   environment. These must be built in because the security policy can only
   rule on what passes through it: if a plugin provided `fs.write`, the rating
   of every file write would be that plugin's to decide.
2. **It is about the floor's own state** — its settings, its paths, its
   database, its plugins. Only the floor can answer these honestly.
3. **Nothing can run without it** — logging, reading streams.

Everything else is a capability some plugin provides. That is what moves
conversations, sessions, the agent, LLMs, scheduling, the UI and the rest out
of the floor: once a plugin can add methods to the SDK, the floor no longer
has to anticipate them.

The old appendix already drew this line for its own reasons ("does it touch
disk, network, clock, or process? If yes, it is a Request"). The new rule is
narrower: the old kernel *also* owned conversations, sessions and models, so
those were Requests too. Now they are plugins.

## Keep: 38 methods (old: 132)

Ratings are from the old appendix; they become the first policy table.

### log — nothing can run without it (already built)
| method | rating | why |
|---|---|---|
| `log.debug / info / warning / error(message)` | always safe | A plugin in a process box has no other way to reach the log. The floor stamps who wrote it. |

### fs — the main door (12)
| method | rating (old appendix) | why keep |
|---|---|---|
| `fs.read(path)` | safe; refused for protected files (floor database, settings with secrets) | The commonest act of all. |
| `fs.read_bytes(path, offset, length)` | as `fs.read` | Text decoding mangles binaries; a separate pair, not a flag, so policy can't be dodged by encoding. |
| `fs.write(path, data, mode)` | safe in the agent workspace, temp, and user-opened folders; else asks | The thing the fine-grained policy is for. Creates parent folders. |
| `fs.write_bytes(path, data, mode)` | as `fs.write` | Same reason as read_bytes. |
| `fs.stat(path)` | as `fs.read` | One file's metadata without reading it. |
| `fs.exists(path)` | as `fs.read` | Was SDK sugar over stat; the new SDK is blank, so it is one cheap method. |
| `fs.list(path, pattern, recursive, …)` | safe | Directory listing; the pruned tree walk is worth keeping floor-side. |
| `fs.search(pattern, root, …)` | safe; protected files skipped | Derivable from list+read, but one round trip per file otherwise (and ripgrep when present). |
| `fs.move(src, dst, copy=False)` | safe only if both ends are freely writable | Also copy. |
| `fs.delete(path)` | safe in workspace/temp/user folders; else asks | Irreversible outside owned folders. |
| `fs.mkdir(path)` | as `fs.write` | Rare (write makes parents) — **could drop**; kept for "a folder must exist while empty". |
| `fs.temp(directory=False, suffix="")` | always safe | "Somewhere to put this" should never need a decision; also where big data goes to cross boxes by path. |

Dropped: `fs.iter_bytes` (was SDK-side chunking over read_bytes; a stream does it now).

### net — the one egress gate (1)
| `net.http(url, method, headers, body, params, json, to_file, max_bytes)` | safe for a host in the user's allowed list (and, with `to_file`, a freely writable destination); else asks | The appendix: "the single control that makes free filesystem and database reads safe". Secret handles are substituted here. |

Dropped: `net.http_json` — an argument (`parse="json"`), not a second method.

### proc — processes (4)
| `proc.run(argv, timeout, cwd, shell)` | asks, unless a narrow recognizer vouches | A process is outside every boundary; always the user's call. |
| `proc.start(argv, cwd, shell, label)` | as run | Long-running servers; returns a handle (our handles fit this exactly). |
| `proc.status(handle, tail)` | safe | Reads what was approved at start. |
| `proc.stop(handle)` | safe | Narrowing; an agent that can't stop what it started won't. |

Dropped: `proc.list` — `status()` without a handle can list.

### scripts (1)
| `scripts.run(path, entry="main", **kwargs)` | safe when stdlib/SDK only; asks for foreign imports | Starts a box, which only the floor can do. The old docs call it "the shell's job, moved somewhere it can be answered". |

Dropped for now: `scripts.collect` / `scripts.stop` (fan-out). With handles, a
later `scripts.start` returning a handle covers both.

### config, secrets, env, paths — the floor's own state (5)
| `config.read(key)` | safe; `secret_*` values come back as handles | Plugins read their own settings as `self.settings`; this is for floor settings and other plugins'. |
| `config.write(key, value)` | safe for the caller's own settings; asks for others'; the policy's own lists (allowed hosts, writable folders) always ask | A plugin that remembers a cursor needs it. |
| `secrets.reveal(name)` | asks, except the owning plugin | For libraries that open their own sockets (provider SDKs). |
| `env.read(name)` | safe; credential-looking names as handles | Process boxes get a scrubbed environment; this is the mediated way in. **Could fold into config.** |
| `paths.get(name)` | safe | workspace, scripts, temp, data, python, platform — facts only the floor knows. |

### db — shared storage (3) — **your call**
| `db.query(sql, params, max_rows)` | safe | Reads; capped answer. |
| `db.write(sql, params)` | safe; asks for DELETE on another plugin's table | Rows. |
| `db.define(ddl)` | safe for the caller's own tables; refused otherwise | Structure. |

Why built in rather than a "database" plugin: it is a door to disk (rule 1),
the conversation DAG at checkpoint 6 needs it, and the floor's own tables
(approvals, the plugins table) must stay out of reach — which only the floor
can enforce. I'd put plugin data in its own SQLite file, separate from the
floor's, with tables owned by the plugin that defined them. The alternative
is a bundled `database` plugin providing `db`, with the floor's file simply
not reachable through it; that also works, and is closer to "everything is a
plugin", but its ratings would then be a plugin's to set.

### plugins — the plugin manager's face (arrives with checkpoints 3–5)
| `plugins.list()` / `plugins.describe(name)` | safe | What is installed and active. |
| `plugins.validate(path)` | safe | The agent checks its own work after every edit; changes nothing. |
| `plugins.load(name)` / `plugins.unload(name)` | asks | Widening what the system can do. |
| `plugins.install(id)` / `plugins.uninstall(id)` | asks | Also where a store plugin's grants get approved. |

### app (1)
| `app.stop(restart=False)` | asks, always | Only the floor can end the floor; what /quit and /restart become. |

### stream — internal (already built)
`stream.next / stream.close` — the SDK calls these itself when a plugin
iterates a stream; plugin code never writes them.

## Drop from the floor, and where each goes

| old family | count | where it goes | why |
|---|---|---|---|
| `conv.*` | 11 | conversation plugin (checkpoint 6) | You said so; the DAG is a plugin. |
| `session.*` | 13 | agent-loop / conversation plugins | Sessions exist because of conversations. |
| `ui.*` | 4 | frontend plugins (REPL at checkpoint 7) | Asking and rendering are a frontend's job. One caveat below. |
| `frontend.*`, `console.*`, `http.*` (port) | 14 | the frontend plugins themselves | They existed to let boxed frontends reach kernel-held sockets and consoles. A frontend plugin now just provides capabilities; its own socket use runs in a process box, flagged by the validator. |
| `agent.*` | 5 | agent plugin | Subagents are conversations. |
| `llm.*` | 5 | LLM backend plugins (`llm.complete`, `llm.stream`) | Handles and streams replaced the per-call tokens (`proceed`, `delta`). |
| `tool.*`, `command.*`, `service.*` | 8 | gone | Calling another plugin is just `sdk.x.y(...)` now; listing tools is the agent plugin's job. |
| `cron.*` | 6 | Timekeeper plugin | The spec makes Timekeeper a plugin. |
| `event.*` | 2 | an events plugin | A bus is a capability like any other. |
| `task.*`, `file.*` | 10 | pipeline plugin | Same. |
| `parse.*` | 2 | parser plugins (`parse.text(path)`) | BOXES.md §5. |
| `widget.*`, `notification.*`, `usage.*` | 7 | web-UI / agent plugins | UI state. |
| `user.*` | 3 | later, if multi-user returns | Single user for now. |
| `ledger.*` | 2 | the floor *records* every call; no SDK methods yet | An audit trail is floor work; reading it can come later. |
| `self.*` (respond, budget) | 2 | dropped; budget maybe later | Returning is how a method ends. `budget` is worth re-adding if long scripts need it. |
| `sdk.ok / fail / retry`, `sdk.text / md / path` | — | not floor methods | Return or raise. Helpers are plain stdlib (`posixpath`, `textwrap`), so the SDK stays a pure door. |

## What this means for the policy (the next step)

- The old policy rated *requests with their arguments* — `fs.write` to the
  workspace is safe, to `~/Documents` it asks. Our policy today rates a
  method name only. So each built-in method needs to carry its own small rule
  (`rate(caller, args) -> rating`) beside its handler; plugin-provided
  methods keep the flat default.
- That also needs: the list of user-opened folders and allowed hosts
  (floor settings, writable only through a prompt), and the protected-file
  list (the floor database, settings holding secrets).
- **One caveat on `ui`:** approval questions must reach the user through
  something the floor trusts, or a plugin could answer its own prompts. The
  floor's approver will be provided by a bundled frontend (the REPL at
  checkpoint 7), never by whatever plugin happens to provide `ui`.

## A name for core.py

It is the set of calls a plugin makes to reach anything outside itself —
which, in the floor/kernel picture, is what **system calls** are. Options:

- **`floor/syscalls.py`** (or a `floor/syscalls/` package with `fs.py`,
  `net.py`, `proc.py`…, since fs alone will be a few hundred lines) — my pick:
  it says exactly what they are and why only the floor may provide them.
- `floor/stdlib.py` — your analogy; clear, but "stdlib" suggests pure helpers
  a plugin could do without, which is the opposite of these.
- `floor/builtins.py` — clear to agents ("built-in SDK methods"), but shadows
  Python's own `builtins` in conversation if not in code.
