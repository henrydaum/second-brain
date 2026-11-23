# Store migration study: services, tasks, parsers (31 plugins)

Researcher: a sub-agent. Old store read at /home/model/Uploads/second-brain-store; new kernel read at /home/model/second-brain (docs FLOOR, SDK, POLICY, AGENT_GUIDE, LIMITS; floor/syscalls, floor/kinds.py, floor/syscalls/config.py, secondbrain/box.py). Nothing in either tree was changed. Scratch work is under ~/research/store-migration/store-services/ (plugins in data/workspace/plugins, harness.py, run1.py, run2.py, outputs run2.out).

"Ran" = I loaded it on a scratch floor and called it. "Read" = I traced the code and docs.

Assumed bundled plugins (not built yet): **db** (SQLite), **agent** (turn hooks, prompt blocks, tools), **llm**, **conversations**, **notifications** (the old session.push), **events** (a bus), **timekeeper**, **pipeline** (the task runner).

## Verdict table

FITS = a clean rewrite once the assumed plugins exist. WORKAROUND = the plugin's shape must change; G-numbers point at the gaps below.

| plugin | what it is | verdict | reason |
|---|---|---|---|
| service_canvas | layer-chain state machine, undo/redo, per-session binding, prompt block | WORKAROUND (G2) | `_session_key` reads the ambient session (service_canvas.py, `_session_key`); a provider gets no caller. Pass `session` as an argument. Needs db, agent. |
| service_codex_auth | OAuth token refresh every 60 s; reveals and rewrites its own secret | FITS (ran) | secrets.reveal + config.write of an own `secret_` setting work; the 60 s poll becomes a `periodic` member or refresh-on-demand (it already does both). |
| service_drive | Google OAuth in a browser on the poll thread; export Docs/Sheets | WORKAROUND (G1, G3) | Untrusted (google libs). Sign-in can't be in on_load (60 s, unattended): make it a `drive.sign_in` capability the person calls, or the plugin's own thread (free once untrusted). Notifications → needs notifications plugin. |
| service_embed | two sentence-transformer models in one process; vectors as float32 bytes | WORKAROUND (G3) | One plugin, two capabilities (`text_embedder`, `image_embedder`). Weights download/load must leave on_load (60 s): load lazily in the first `encode` (call timeout up to 3600 s). Bytes cross natively (ran with a fake). |
| service_gmail | same OAuth dance + read/send/label mail | WORKAROUND (G1, G3) | As drive. `send_message` deserves a `@policy` that asks. |
| service_location | IP lookup at start → prompt block | WORKAROUND (G3) | net.http in on_load runs unattended at startup → refused unless the host is already allowed (read: SDK.md "Approvals"). Resolve on the first prompt-block call instead. Needs agent's prompt kind. |
| service_memory_retrieve | turn_start/end_turn hooks, Jev shortlist, prompt slot, usage table | FITS | Needs agent (hook kinds with `ctx` passed as an argument, prompt slots, a "send back" answer), db, rlcd. Nothing kernel-level missing. |
| service_ocr | platform OCR engine (winrt / Vision / EasyOCR) | FITS | Untrusted; `paths.get("platform")` exists; EasyOCR weights → lazy (G3). Temp PNGs via fs.temp are readable by any plugin. |
| service_rlcd | Jev decisions over net.http with a secret handle | FITS | Exactly the new secret design. Its `on_install` (pre-allow the host) has no equivalent (G5): a task's first unattended call is refused until the person allows the host once. |
| service_web_search | Brave/DDG search, fetch page, links | FITS (ran) | Pure stdlib + net.http; the handle was swapped for the key on the way out and the approval dialog showed only the handle. |
| service_whisper | faster-whisper transcription | WORKAROUND (G3) | Untrusted; model load lazily; `timeout = 3600` beats the old 600 s ceiling. |
| task_extract_text | parse → extracted_text | FITS (ran) | Member of kind `task`; calls `parse.file`. |
| task_chunk_text | chunking; reads two settings | FITS (ran) | Settings declared on the plugin; `sdk.config.read`. |
| task_embed_text | pool chunks, one encode, bytes rows | FITS (ran) | `requires` meta on the kind replaces requires_services; pipeline skips it when no embedder is active. |
| task_embed_images | stage images to temp, CLIP encode | WORKAROUND (G4) | The image parser must answer PNG paths/bytes (or handles + its own `thumbnail`/`save` methods); a PIL object can't cross. |
| task_extract_container | unpack archives, discovered_paths | FITS | Parser answers child paths; pipeline re-registers them. |
| task_lexical_index | FTS5 table + triggers | FITS | db plugin must allow DDL (`db.define`); tasks/helpers/rows.py becomes a `db.query_all` capability or 15 copied lines (no shared helper files across plugins). |
| task_ocr_images | images → OCR service by path | WORKAROUND (G4) | As embed_images. |
| task_probe | event-triggered Jev slices, durable queue, `sdk.budget()` | WORKAROUND (G1, G6) | Event trigger → events plugin with a db-backed queue; no "wall time left" call — track time against the plugin's own `timeout`; notify → notifications plugin. |
| task_textualize_tabular | DataFrames → markdown | WORKAROUND (G4) | The tabular parser must render text (or JSON rows) itself. |
| task_transcribe_audio | path → whisper → text | FITS | A one-call member. |
| task_update_titles | cron sweep, conv.read, llm, my_conversations, emits event | WORKAROUND (G1, G2, G5) | `periodic` member (meta `every`) instead of on_install creating a cron job; per-user scoping needs a person id nobody passes; needs conversations, llm, events, timekeeper. |
| parse_audio | waveform + ffprobe | WORKAROUND (G4) | numpy waveform can't cross: answer a WAV path or float32 bytes + rate; ffprobe via proc.run asks once ("always"). |
| parse_container | zip/tar/7z/rar/eml → child paths | FITS | Untrusted (zipfile/tarfile); `fs.write_bytes` closes the old "binary attachments skipped" limitation. |
| parse_gdoc | .gdoc → drive.download_text | FITS | `sdk.available()` replaces services.list(). |
| parse_image | PIL image | WORKAROUND (G4) | Answer PNG bytes/paths or `handle(img)` plus accessor methods. |
| parse_office | docx/pptx text, images, tables | WORKAROUND (G4) | Text fits; images/tables as bytes/JSON. |
| parse_pdf | PyMuPDF text/images/tables, also_contains | WORKAROUND (G4) | Same; `also_contains` is just a key in the answer. |
| parse_tabular | csv/xlsx/parquet/sqlite/gsheet → DataFrame | WORKAROUND (G4) | Answer CSV text / JSON rows. |
| parse_video | av.Container handle, audio track | WORKAROUND (G4) | `handle(container)` works only with the plugin that made it: put the accessors (`audio_to_wav`) in the same plugin. |
| parse_voice | audio → whisper text | FITS | One call. |

Counts: FITS 14 (services 5, tasks 6, parsers 3), WORKAROUND 17, impossible 0. Two of the workarounds (G1, G2) paper over real kernel holes.

## Gaps, ranked by plugins hit

**G1 — no floor-owned timer or periodic tick** (7: codex_auth, drive, gmail, update_titles, probe, location's refresh, and the pipeline's own file trigger). The old kernel owned a poll thread per service and a cron service. The floor has neither; `threading` makes a plugin untrusted, and FLOOR.md §6 promises "timers… undone on unload" that do not exist. *A plugin can do it*: I ran a `timekeeper` plugin (threading loop → `sdk.kinds.call("periodic", …)`) that ticked a trusted `codex_auth.poll` three times in three seconds; calls from a plugin's own thread reach the floor on the chain `plugin → name` (secondbrain/box.py, `transport`, `call: None`). Cost: the timekeeper is untrusted unless bundled, and every loop must route through it. *Smallest kernel addition*: a floor-defined kind `periodic` (meta `every`) driven by one floor thread, or `sdk.timers.every(seconds, "cap.method")` cleared on unload.

**G2 — a provider cannot learn who called it or for which conversation** (3–4: canvas, update_titles, probe's notify target, any db "whose table" question). Syscalls get a `Caller`; plugin methods get `(self, sdk, …)` only (read: floor/boxes.py, secondbrain/box.py). *No plugin can fill this*: only the floor sees the chain. Workaround: the agent passes `session`/`conversation_id` explicitly to every tool and hook — a convention all 70 plugins must follow. *Smallest addition*: `sdk.caller()` → `{name, tree, chain, context}` with `context` a dict set at the root of the chain by whoever starts the work (front end, timekeeper) and read-only below.

**G3 — on_load is 60 s and unattended** (6: embed, whisper, ocr-linux, drive, gmail, location). Heavy weights, OAuth and network at load don't fit. Workaround: lazy init on first call (call timeout up to 3600 s), which leaves a plugin "active" but not ready and makes the first call slow. *Smallest addition*: a `load_timeout` class attribute, or a floor-run `warm(sdk)` hook after load with the call timeout, and a `ready` flag in `plugins.list`. Plugin-fillable: no.

**G4 — live objects between plugins** (10: every binary parser and the three tasks that consume them). Not a kernel gap: `handle()` exists but only the maker can use it, and bytes cross natively. The cost is design: parsers answer bytes/paths/JSON, or keep the object and offer accessors. Recommend a kind `parser` contract that says so.

**G5 — no install/uninstall hooks** (3: rlcd's host pre-allow, update_titles' cron job, memory_retrieve's table drop). Install isn't built; note that a plugin also cannot add to the person's allow lists by design, so unattended pipeline tasks fail until the person has answered "always" for each host and library once.

**G6 — no "time left in this call"** (1: probe). Tiny: `sdk.info.deadline()`.

Smaller frictions (ran into them): a member of a kind with fixed `params` may not give defaults (the old parsers all had `config=None`); `self.settings` is a load-time snapshot (read settings with `sdk.config.read`); no shared helper files across plugins (tasks/helpers/rows.py becomes a capability).

## Workarounds worth noting

- **Task graph**: a `pipeline` plugin defines kind `task` with meta `modalities, reads, writes, output_schema, batch_size, requires`; it orders tasks by reads/writes, runs `db.define(output_schema)`, and inserts each task's `per_path[].data` rows. Ran: extract_text → chunk_text → embed_text over two files wrote 2/7/7 rows. What triggers it (a corpus watcher) needs G1.
- **Parsers**: a `parsers` plugin defines kind `parser` (params `path, config`; meta `extensions, modality`) and routes by extension; several modalities per extension are several members. Ran.
- **Secrets**: declare `secret_*`, put the handle in headers, let the floor swap it (ran); `config.write` of one's own secret persists a refreshed token (ran); another plugin reading it sees only the handle (ran).
- **Untrusted is cheap once paid**: a plugin that already imports torch or google libs may also use threading, zipfile, sqlite3 at no extra cost; drive/gmail can keep their own sign-in thread.
- **Background loops via a periodic kind** rather than per-plugin threads (ran); a bundled timekeeper loads without asking.

## What you ran
~/research/store-migration/store-services/run1.py (8 plugins: db, parsers, textparse, pipeline, extract_text, chunk_text, embed_text, fake_embedder) and run2.py (timekeeper, codex_auth, web_search against a loopback echo server on 127.0.0.1:8765, echo_server.py). All eleven loaded; the untrusted ones (sqlite3, threading) needed one "always" each. Everything else above is read.
