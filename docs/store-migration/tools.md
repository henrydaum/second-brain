# Store tools on the new kernel — can each be rebuilt?

Share: the 31 files in `second-brain-store/tools/` plus `tools/helpers/`. I read every
file (marked "read") and rebuilt seven of them on a scratch floor (marked "ran";
code and output under `~/research/store-migration/store-tools/`). Nothing in the repo or the uploads was changed.

Verdicts over the 31 tools: **FITS 21, FITS WITH WORKAROUND 9, GAP 1** (packages). Almost every tool
also needs a bundled plugin that is not built yet; "needs X" names it.

## The table

| plugin | what it is | verdict | the one-line reason |
|---|---|---|---|
| add_layer | add a canvas layer | FITS; needs canvas | `services.call("canvas",…)` → `sdk.canvas.*`; `for_session` needs the context argument (gap 1) |
| ask_question | ask the person, typed | WORKAROUND | `dialog.ask` has no array/object type and no per-call timeout (gap 3); ran |
| download | fetch a URL into the workspace | FITS; needs parsers | `net.http(to_file=)`, `fs.move`, `fs.stat`; `parse.modality` is the parser kind's meta |
| edit_file | exact-text file edits | WORKAROUND | read-before-edit gate is per conversation (gap 1); `sdk.path.*` → `posixpath`; helpers → folder plugin |
| email_check | list mail | FITS; needs gmail, conversations | `conv.read` needs the conversation id (gap 1) |
| email_mark_read | mark mail read | FITS; needs gmail | same |
| email_modify_labels | relabel mail | FITS; needs gmail | same |
| email_send | send mail after a yes | WORKAROUND; needs gmail | `dialog.approve(reason)` takes 200 chars, no body: the preview goes in `dialog.ask(type="boolean")` (gap 3) |
| glob | list files | FITS | `fs.list(glob=, recursive=)` |
| grep | search file contents | FITS | `fs.search`; `sdk.md.table` is ten lines of your own |
| hybrid_search | RRF over the two searches | WORKAROUND | imports `tool_lexical_search` as a sibling: fold the three into one folder plugin; `tools.call` → `kinds.call("tool",…)` |
| info | docs and roster lookup | WORKAROUND; needs db | no docs root in `paths.get` (dirname of "bundled" works); `tool.list` → `kinds.list`, `plugins.list`, `scripts.list`, `kinds.defined` |
| lexical_search | FTS over the index | FITS; needs db, index task | `db.query` only |
| manage_layers | edit the layer chain | FITS; needs canvas | as add_layer |
| memory | notes/skills under workspace/memory | WORKAROUND; needs db, rlcd, notify | `attended` is per call (gap 1); `session.push(notify=True)` → a notify capability |
| packages | browse/install the store | **GAP** | `installed/` is never-writable for plugins; no pip (gap 2) |
| probe | typed corpus questions | FITS; needs db, rlcd, events/task runner | `events.emit` → an events plugin; session key (gap 1) |
| read_file | one door for every file type | FITS; needs parsers | `parse.file` → `sdk.parse.file`; `session.add_attachment` → return `attachments` |
| render_canvas | render layers to PNG | FITS; needs canvas | scripts import PIL/numpy: untrusted, "always" once |
| run_command | shell with sticky cwd, background jobs | FITS | all of `proc.*` is there; ran. cwd sticks per plugin, not per conversation (gap 1) |
| run_script | run an SDK script | FITS | `scripts.run(path, entry, **args)`; the floor validates on run |
| schedule_subagent | cron-driven subagents | FITS; needs timekeeper, subagents | `croniter` → `pip` + untrusted, or a `cron.next` capability |
| search_techniques | technique catalogue | FITS | one `scripts.run` |
| semantic_search | vector search | WORKAROUND; needs embed, db | `services.call(svc, method_var)` is a computed name: make embedders a kind |
| show_files | show files to the person | FITS | `fs.stat`; return `{"attachments": [...]}` |
| slash_command | run a /command | FITS; needs commands | `kinds.call("command", name, args)`; the commands plugin's `@policy` asks |
| spawn_subagent | run a child agent now | FITS; needs subagents, agent | ran in miniature: `min_approval_mode="lockdown"` gives the "child can't ask" rule for free |
| sql_query | raw SQL | FITS; needs db | ran. `my_`/ownership rules need the caller's name (gap 1) |
| todo | per-conversation checklist | WORKAROUND | conversation id via the context argument; ran |
| validate | check a file before loading | FITS | `plugins.validate` + `approvals.in_force`; ran |
| web_search | search via a provider | WORKAROUND; needs provider | computed method name → a `web_search_provider` kind |
| helpers/* | shared files | FITS | become files inside a folder plugin; nothing shared across plugins |

Everything every old tool did with `sdk.ok(data, llm_summary, attachments)` / `sdk.fail`
is a convention the "tool" kind's definer sets: return `{"text", ..., "attachments"}`,
raise `sdk.Failed` to fail. `narration` is stripped by the agent before `kinds.call`.
A hand-written JSON schema (`parameters`) goes in a meta keyword `schema`. None of that is kernel.

## The gaps, ranked

### 1. A method cannot tell who is calling, or on whose behalf (13 plugins)
The old `sdk.session.get()` gave every tool the conversation id, session key,
`attended` and the mode; `session.state_get/set` was per-conversation state. The
floor keeps a chain (`user → agent → todo`) but hands a method only its arguments
(`floor/boxes.py:91`, `dispatch.py:225`); there is no `sdk.caller` (PLUGIN_TYPES.md
names it as "the one piece I expect to need soon").
**Needs it:** todo, run_command, edit_file, read_file, memory, email ×4, probe,
add_layer, manage_layers, render_canvas — and the database plugin itself, to know
whose table a CREATE makes (sql_query's `my_` rule).
**Smallest kernel addition:** `sdk.context()` → `{"root", "links", "context"}`: the
chain as it stands, plus a JSON dict the chain's root (front end or agent) attached
with `sdk.call(..., context={...})` once and that rides every call beneath.
**Can a plugin do it instead?** Mostly. Convention I ran: a tool that declares a
`context` parameter gets it from the agent, and the agent drops it from the schema
the model sees. Cost: every such tool declares it; a script calling the tool
directly gets none; a caller can forge it, so ownership checks stay unverifiable.

### 2. No way to install: `installed/` is never-writable, and `pip` installs nothing (1 plugin + every plugin with `pip`)
`rules.py:66` makes everything under the data folder but workspace/temp a "never";
`pip = [...]` is a declaration only. **Needs it:** packages; render_canvas and
schedule_subagent declare pip packages. **Kernel:** the planned install system
(`plugins.install/uninstall`, an install record). **Plugin instead?** Partly: copy
store files into `workspace/plugins` (free, and the workspace tree wins on lookup)
and run `python -m pip` through `proc.run`, which asks every time (an interpreter
can never be always-allowed). Verdict GAP because "installed" is the tree the
store is meant to own.

### 3. `dialog.ask` is narrower than `ui.ask` (2 plugins)
No `timeout=` (fixed 300 s, `floor/dialogs.py:49`; the old tool offered up to
3600), no array/object type, cancel and timeout both come back `None`;
`dialog.approve(reason)` takes 200 characters and no body, so email_send cannot
show the draft in the approval. **Kernel:** `timeout=` on `ask`, `body=` on
`approve`. **Plugin instead?** Ask for JSON as text and parse it (ran); put the
preview in a boolean `ask` — which still asks under yolo and raises under lockdown.

### 4. Small things that are not gaps but cost a line
- `paths.get` has no checkout/docs root (info): `posixpath.dirname(sdk.paths.get("bundled"))`.
- A dynamic `agent_prompt(self, sdk)` (run_command, run_script, read_file, glob,
  grep, hybrid_search): static text fits a meta keyword; a live one is a second
  kind (`kind="tool_prompt"`) the agent calls each turn.
- `proc.status()` lists only the caller's own processes, so the agent cannot see
  the shell plugin's; the shell tool lists them itself (ran).
- `python`/`pip` lines always ask and cannot be always-allowed; run_command's
  "pip install x" therefore asks each time.

## Workarounds worth noting
- **Context by argument** (gap 1): ran with todo; two conversations kept separate lists; a call without context was refused cleanly.
- **Subagent as a re-entrant tool**: a tool that calls `sdk.agent.call` again works (chain `user → agent → spawner → agent → shell`, 4 of the 8 allowed links), and `min_approval_mode = "lockdown"` on the spawner refused the child's command without asking — the old "cannot use tools that require approval" rule, with no code. Nested subagents would hit `MAX_DEPTH` after two more levels.
- **Untrusted db plugin**: `sqlite3` made it pending "needs your approval"; `lifecycle.load(..., chain=Chain("user"))` with "once" loaded it, and then every `db.query` from sql_query asked again until "always sqlite3". A bundled db would not ask. This is as documented, but worth knowing for the planned database plugin.
- **Computed method names** (semantic_search, web_search): the floor refuses them by design; a kind with a computed member name is the replacement.
- **Sibling imports across tools** (hybrid/semantic/lexical): one folder plugin with three `kind="tool"` methods.

## What I ran
Scratch floor at `~/research/store-migration/store-tools/data` (`SECOND_BRAIN_DATA`), driver `try.py`
and `try2.py`, plugins in `data/workspace/plugins/`: `agent.py` (defines the kind
"tool", passes context), `todo.py`, `shell.py` (run_command: run, cd, spill to
temp, background start/check/stop/list, python retarget), `asker.py`
(ask_question over dialog.ask: text, choice, integer, JSON-as-array), `checker.py`
(validate: a good file and a bad one with the line reported), `database.py` +
`sql.py` (sql_query: create, insert, select, sqlite_master), `spawner.py`
(spawn_subagent in miniature). All 26 calls behaved as intended after two driver
bugs of mine (a PosixPath sent across the box wall; listing processes as the
wrong caller). Nothing else was run against the kernel.

Also seen, not mine: `git status` in `/home/model/second-brain` shows README.md and
`demos/` modified or deleted in the working tree.
