# The old store on the new kernel — a migration study

*Since this was written (2026-11-22, later the same day): gaps 2, 4, 5, 6, 7 and
8 are built — `sdk.timers.every` (2); folder scripts with helpers (4);
`net.http(stream=True, timeout=)` (5); streams that deliver what is ready (6);
`on_load` allowed the plugin's own `timeout` (7); and dialogs that wait until
answered, with no time limit (8 — the rest of 8, `body=` and richer answers,
is not). Gaps 1, 3, 9 and 10 are open. The reports in `docs/store-migration/`
still describe the kernel as it was. The SDK reference is docs/SDK.md.*

*2026-11-22. Henry asked whether every plugin in the old Second Brain store could be written on the new kernel, and where it cannot, what the kernel lacks. Three sub-agents each took a share of the store's ~70 entries, walked each through a rewrite, and built a few on scratch floors. Their full reports, with a verdict for every plugin, are in `docs/store-migration/`; the scratch plugins they ran are in `~/research/store-migration/`. No kernel code was changed. "Ran" means it was tried on a real floor; the rest was judged from the source.*

## The short version

Nearly everything can be rewritten. Of 69 entries, 35 fit as a clean rewrite, 31 fit with a workaround, and 3 cannot be done today: the package manager (`tool_packages`), its bundles, and the image-editing scripts, which share a helper module between script files. Most entries also depend on a bundled plugin that is not built yet (database, agent loop, conversations, LLM router, parsers, events, timekeeper, notifications); none of those is blocked by the kernel.

Two gaps come up again and again and are not fillable by any plugin: a method cannot learn who called it or which conversation it is working for, and nothing can run a plugin on a clock without making it untrusted. Both were already on the retrospective's list. The rest are narrower.

| share | fits | with workaround | cannot |
|---|---|---|---|
| tools (31) | 21 | 9 | 1 (packages) |
| services, tasks, parsers (31) | 14 | 17 | 0 |
| LLM backends, command, front end, scripts, bundles (7 entries; the 54 technique scripts count as one) | 0 | 5 | 2 (the script family, the store) |

## The gaps, ranked by how many plugins hit them

Each entry says what the kernel lacks, who needs it, the smallest addition that would close it, and whether a plugin could do it instead.

**1. A method cannot tell who is calling, or for which conversation.** (About 20 plugins: todo, run_command, edit_file, read_file, memory, the four email tools, probe, the three canvas tools, canvas, update_titles — and the database plugin itself, which must know whose table a CREATE makes.) The old `sdk.session.get()` gave every tool the conversation id, whether a person was present, and the mode; `session.state_get/set` held per-conversation state. The floor keeps a chain but hands a method only its arguments. *Smallest addition:* `sdk.caller` (the calling plugin's name and tree) and a context dict attached once at the root of the chain by whoever starts the work and readable by everything beneath. *Plugin instead?* Only by convention: the agent passes `context` to every tool and strips it from the model's schema (ran). A direct or script caller gets none, and a caller can forge it, so ownership checks stay unverifiable.

**2. Nothing runs a plugin on a clock.** (About 8: codex_auth's token refresh, drive and gmail polling, update_titles' sweep, probe, location, the Telegram long poll, schedule_subagent.) A thread makes a plugin untrusted; FLOOR.md §6 promises "timers" that do not exist. *Smallest addition:* a floor-defined kind `periodic` (keyword `every`) driven by one floor thread, cleared on unload — or `sdk.timers.every(seconds, "cap.method")`. *Plugin instead?* Yes: a bundled timekeeper with a thread defining that kind (ran: it ticked a trusted plugin's `poll`). Every loop then routes through it.

**3. Nothing installs.** (The package manager, the bundles, and every plugin that declares `pip`: render_canvas, schedule_subagent, and all the untrusted ones.) Writing under `installed/` is never allowed, `pip = [...]` installs nothing, `pip install` through `proc.run` asks every time, and there is no install record and no `on_install`/`on_uninstall` (rlcd pre-allowed a host, update_titles created its cron job, memory_retrieve dropped its table). This is the deferred half of checkpoints 3–4. *Plugin instead?* No: the install tree belongs to the floor.

**4. Scripts cannot share a helper file.** (56 files: art_kit, canvas_catalog, canvas_render and 53 technique scripts.) A script is one file; `from .art_kit import ...` is refused at read time (ran). *Smallest addition:* let a script be a folder (`scripts/<name>/main.py` plus helpers, the plugin-folder rule reused). *Plugin instead?* Half: art_kit as a folder plugin working on PNG paths, every technique rewritten as a thin script, every pixel through a file.

**5. `net.http` cannot stream and has no `timeout=`.** (Every trusted LLM backend; long polls.) The reply is buffered whole (ran: first token ready at 0.02 s, returned at 2.5 s) and a 30 s read cap kills a slow first byte (ran: 32 s → timeout); a reasoning model often takes longer. *Smallest addition:* `timeout=` capped by the floor, and a streaming form returning a stream of chunks. *Plugin instead?* As the old store did: an untrusted library with `secrets.reveal`, so the key and the socket leave the floor's sight.

**6. Streams arrive in batches of 64.** (Every streaming backend and every front end that shows tokens.) Iterating a 50 ms-per-token stream showed the first token at 3.26 s (ran). *Workaround today:* `sdk.stream.next(handle, max_items=1)` — 64 ms to the first token, 5 ms per token (ran). *Smallest addition:* return after the first item plus whatever is ready.

**7. `on_load` is 60 s and unattended.** (6: embed, whisper, ocr, drive, gmail, location.) Heavy model weights, OAuth and network at load do not fit. *Workaround:* lazy initialisation on the first call, which leaves a plugin "active" but not ready. *Smallest addition:* a `load_timeout` attribute or a `warm(sdk)` hook run after load, with a ready flag in `plugins.list`.

**8. Dialogs are narrower than the old `ui.ask`.** (ask_question, email_send, command_codex, the Telegram banners.) No `timeout=` (fixed 300 s), no array or object answers, `dialog.approve(reason)` takes 200 characters and no body, so email_send cannot show the draft; and there is no one-way notice (`ui.progress`). *Smallest addition:* `timeout=` on `ask`, `body=` on `approve`. A notice is a front-end plugin's capability, not the floor's.

**9. A front end cannot mark work as the person's.** The Telegram front end's turns get chain root "plugin", so approvals say "started by a plugin on its own". Cosmetic until policy reads the root; kernel-only.

**10. Secrets are per declarer.** A router holding profiles with keys cannot lend a key to a backend as a handle (ran). *Workaround:* each backend declares its own secrets; the Codex backend and its auth service become one plugin. *Possible addition:* a handle the owner may lend to one callee for one call.

**Small things** (each costs a line or a convention): no "time left in this call" (`sdk.budget()`); `paths.get` has no checkout or docs root; `proc.status` lists only the caller's own processes; a member of a kind with fixed `params` may not give defaults (the old parsers all had `config=None`); `self.settings` is a load-time snapshot; `python` and `pip` lines can never be always-allowed, so "pip install" asks each time; no shared helper files across plugins (by design — a folder plugin shares within itself).

**Not a kernel gap, but a contract to write:** live objects (PIL images, DataFrames, numpy arrays) do not cross between plugins by design. Parsers must answer bytes, paths or JSON, or keep the object and offer accessor methods. Ten parsers and tasks are affected; the parser kind's definition should say so.

## What the rewrite looks like

- **Families become kinds.** Tools, commands, parsers, tasks, LLM backends, front ends and hooks are members of kinds that a definer plugin lists and calls (agent, commands, parsers, pipeline, llm, chat). Ran: a pipeline of three tasks over a parser kind and a SQLite database wrote 2/7/7 rows; a `/codex login` command with device-code polling; a trusted Telegram front end on `net.http` that answered an `fs.write` approval from the chat.
- **Old base-class conveniences become conventions of the definer:** `sdk.ok(data, llm_summary, attachments)` is a returned dict; `narration` is stripped by the agent; a hand-written schema is a meta keyword; `agent_prompt` is a meta keyword (static) or a second kind (live).
- **Computed method names** (web_search's provider, semantic_search's embedder, `services.call(name, method)`) become kinds with a computed member name.
- **Sibling imports** (hybrid/lexical/semantic search; the tasks' `rows.py`) become one folder plugin, or a capability.
- **Secrets** work as designed: declare `secret_*`, put the handle in a header or URL, the floor swaps it on the way out, and other plugins see only the handle (ran).
- **Subagents** fall out of the chain: a tool that calls the agent again works, and `min_approval_mode = "lockdown"` on it gives the old "a child cannot use tools that need approval" rule with no code (ran). Nesting hits `MAX_DEPTH` (8) after a few levels.
- **Untrusted is cheap once paid:** a plugin that imports torch or the Google libraries may also use threads, sqlite3 and zipfile at no extra cost.

## Suggested order

Gaps 1 and 2 decide how every plugin is written and cannot be filled by plugins; do them before the bundled plugins. Gap 3 is the deferred install system, best done once the database plugin exists. Gaps 4–8 are additive and can wait for the plugin that needs them.
