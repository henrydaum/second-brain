# Store plugins on the new floor — share: llm, command_codex, frontend_telegram, scripts, bundles

"Read" = judged from the source. "Ran" = tried on a scratch floor under ~/research/store-migration/store-rest/.

## Verdicts

| plugin | what it is | verdict | the one-line reason |
|---|---|---|---|
| llm/llm_litellm.py | LLM backend over the litellm library; streams tokens with `sdk.llm.delta`; inlines images with Pillow (llm_litellm.py:445, :1285) | FITS WITH WORKAROUND | Untrusted plugin (litellm, PIL), member of an `llm_backend` kind; `chat` yields chunks. Live tokens need the consumer to pull one at a time (`sdk.stream.next(h, max_items=1)`, ran: 64 ms to first token vs 3.26 s when iterating). Keys must be the backend's own secrets, not a router profile's. |
| llm/llm_codex.py | Codex Responses-API backend; gets its OAuth token from the `codex_auth` service (llm_codex.py:50) | FITS WITH WORKAROUND | Same shape. The token can't be lent by another plugin as a handle (secrets are per declarer), so backend and auth service merge into one plugin, or the service passes plaintext. Ran a merged version. |
| commands/command_codex.py | `/codex` slash command: device-code login (7½ min poll), status, usage, logout; a multi-step form (command_codex.py:61, :374) | FITS WITH WORKAROUND | Member of a plugin-defined kind `command`; form steps become `sdk.dialog.ask(type="choice")`; `timeout = 600` covers the poll. No one-way "progress" notice exists: `sdk.ui.progress` becomes a blocking dialog or a front-end capability. Ran. |
| frontends/frontend_telegram.py (+helpers) | Telegram front end: long polling, rendering 9 kinds, answering approvals, albums, streaming edits (frontend_telegram.py:471, :833, :984) | FITS WITH WORKAROUND | Stdlib version on `sdk.net.http` is *trusted*: token handle goes in the URL path, `kind="dialog"` member answers approvals, `agent.submit` starts turns. Ran end to end. Needs something to call `poll` forever (a thread makes it untrusted; a Timekeeper plugin is cleaner). Chain root is "plugin", not "user". |
| scripts/art_kit.py, canvas_catalog.py | Shared helper modules for the techniques (no entry) | GAP | A script is one file; `from .art_kit import …` is refused (ran: "a single-file plugin has no files beside it to import"). |
| scripts/canvas_render.py | The renderer: hashes recipes, runs one script per layer with `sdk.scripts.run` (canvas_render.py:139), talks to the canvas service | FITS WITH WORKAROUND | Nested `scripts.run` works (ran, 0.19 s per layer, fresh process). Needs `box="image_editing"` gone (no warm pool: numpy+PIL import per layer). Must run installed scripts by full path (bare names resolve only in the workspace; ran). Canvas service → a plugin. |
| scripts/technique_*.py (53) + template | One technique each: literal TECHNIQUE dict, `apply`, `main(sdk, kind, input_path, …)` | GAP (same as art_kit) | Each imports art_kit and canvas_catalog relatively. Everything else fits: literal `timeout`, `sdk.fs.read_bytes/write_bytes`, numpy/PIL make the run need a library approval once. |
| bundles/*.json (7) | Lists of store files to install together | needs plugin "store", plus kernel | A store plugin can read a git branch and pip-install with approval, but cannot write `installed/` (never: "belongs to Second Brain itself", rules.py:66) and there is no install record. |
| IMAGE_EDITING.md | Contract of the suite | read only | Nothing kernel-specific beyond the scripts above; "no kernel changes required" no longer holds because of sibling imports. |

Counts: FITS WITH WORKAROUND 5, GAP 2 (the script family: art_kit + 54 technique files), needs plugin + kernel 1.

## Gaps, ranked by how many plugins hit them

**1. Scripts cannot share a helper file (56 files: art_kit, canvas_catalog, canvas_render, template, 53 techniques).**
What the kernel lacks: a script is exactly one file in a scripts folder; relative imports are refused at read time (manifest.py:291). The old `box = "image_editing"` let siblings import each other.
Smallest addition: let a script be a folder too (`scripts/<name>/main.py` + helpers, the plugin-folder rule reused), or let a scripts folder hold helper modules that scripts may import relatively (already parsed and hashed by `_collect`).
Could a plugin do it instead? Partly: art_kit as a folder plugin whose capability works on PNG paths, each technique a thin script. That rewrites every technique and pushes every pixel through files; or inline art_kit's 1,300 lines into 54 files.

**2. No live stream through net.http, and a 30 s read cap (llm_litellm, llm_codex, any trusted backend; also Telegram long polls longer than 30 s).**
What the kernel lacks: `sdk.net.http` buffers the whole reply (ran: first SSE token ready at 0.02 s, call returned at 2.53 s) and has no `timeout=`; `TIMEOUT = 30` per read (net.py:29; ran: "no reply within 30 seconds" on a 32 s first byte). A reasoning model often takes longer than 30 s to its first byte.
Smallest addition: `timeout=` on `net.http` (capped by the floor), and a streaming form — `sdk.net.stream(url, …)` yielding lines/chunks, or `stream=True` making the answer a stream handle.
Could a plugin do it? Yes, as the old store did: an untrusted library (httpx/litellm) with `sdk.secrets.reveal`. The key and the socket then leave the floor's sight.

**3. Stream batches block until 64 items (every streaming backend, every front end that shows tokens).**
What the kernel lacks: `Owned.next` pulls `max_items` from the generator before answering (box.py:74), and the SDK's iterator always asks for 64. Iterating a 50 ms-per-token stream showed the first token at 3.26 s.
Smallest addition: return after the first item plus whatever the generator already has (drive it on a thread into a queue), or a `batch=` the provider may declare (`@capability(..., stream_batch=1)`).
Could a plugin do it? Yes, today: the consumer calls `sdk.stream.next(stream.handle, max_items=1)` (ran: 64 ms to first token, ~5 ms per item), or the backend pushes tokens into a sink capability (ran: 4.7 ms per call). A workaround, not a gap — but the documented `for chunk in stream` is the wrong tool for tokens and nothing says so.

**4. No way to say "this work is the person's" (frontend_telegram; every front end).**
What the kernel lacks: a call a plugin starts on its own gets `Chain("plugin", (name,))` (boxes.py:294, :421); only the harness can mint `Chain("user")`. Questions then read "started by a plugin on its own, through telegram and agent". Nothing in policy treats root "user" differently today (read), so this is cosmetic until something does.
Smallest addition: a `frontend` kind the floor knows, whose members may pass `as_person=True` (or a token from the dialog system) so the chain root becomes "user". A plugin cannot do this.

**5. Nothing runs a plugin continuously (frontend_telegram; the old `poll` loop).**
`on_load` has one minute. Workarounds: `from threading import Thread` (the module is off the pure list, so the plugin becomes untrusted and needs one "always"), or a Timekeeper plugin that calls `telegram.poll()` every second. Needs plugin Timekeeper. Related: a call into a plugin blocks its caller for the whole turn (`telegram.poll` waited for `agent.submit`); the agent must start turns on its own thread, as there is no fire-and-forget plugin call.

**6. Installing: the store (bundles; every installed package).**
What the kernel lacks: writing under `DATA_DIR/installed` is *never* allowed (rules.py:66), `pip = [...]` installs nothing, `pip install` through `proc.run` always asks (it names the floor's own interpreter), there is no install record and no `on_install`/`on_uninstall`. Otherwise bundles map cleanly: `dependencies_files` → `requires` plus the store pulling the providers; `dependencies_pip` → `pip`; a bundle is a list.
Smallest addition: a `store` syscall (install/uninstall/installed) that copies files into `installed/`, runs pip into the floor's interpreter with one approval, and writes the record — the part of checkpoint 3–4 already planned. A plugin cannot do it.

**7. No one-way notice to the person (command_codex's `ui.progress`; Telegram's tool banners).** `dialog.ask` waits for an answer. Needs plugin: the front-end definer provides `chat.notify`.

**8. Secrets are per declarer (llm_codex ↔ codex_auth; any router that holds profiles with keys).**
A router holding profiles with `secret_llm_api_key` cannot hand a key to a backend as a handle. Workarounds: each backend declares its own secrets (ran); or reveal and pass plaintext as a JSON argument. A kernel option: a handle the owner may *lend* to one callee for one call.

## Workarounds worth noting

- Token by token today: `h = sdk.kinds.call("llm_backend", name, {...}); sdk.stream.next(h.handle, max_items=1)` — the validator allows `sdk.stream.next` in plugin code; 5 ms per token.
- A front end that is trusted: stdlib only, `sdk.net.http` with the bot token as a handle in the URL path (`/bot<secret:telegram.secret_bot_token>/getUpdates`), one `kind="dialog"` member. The person answered an `fs.write` approval from the chat; `user → telegram → agent` worked.
- Slash commands: a `commands` plugin defines the kind `command` (`params: ["args"]`, meta `category`, `usage`); `/codex login` dispatches by `kinds.call`. The old `form()` steps are dialogs.
- Device-code login: `timeout = 600` on the class, `time.sleep` in the loop (pure module), tokens written to the plugin's own `secret_*` settings, then used as handles by its own `llm_backend` member.
- Installed scripts: run them by the full path from `sdk.scripts.list()`; bare names resolve only in the workspace.
- Image techniques without sibling imports: one folder plugin with `techniques/*.py` as helpers, each technique a `kind="technique"` member (meta = the TECHNIQUE dict). Keeps art_kit shared and imports warm; loses "drop a file in scripts/".

## What you ran

All under ~/research/store-migration/store-rest/ (harness.py, fakeapi.py on 127.0.0.1:18931 — a fake SSE model, device-code auth and Telegram API — exp1–exp5.py, data/workspace/plugins/*.py).
- exp1 (ran): mockllm yields a token per 50 ms; router iterating: first item 3.26 s; `stream.next(max_items=1)`: 64 ms, 101 items in 5.5 s; push to a sink: 4.7 ms mean per call.
- exp2 (ran): trusted `openai_http` backend; another plugin reads the key as `<secret:openai_http.secret_api_key>`; approval text shows the handle; SSE body buffered 2.53 s; 32 s first byte → `timeout`.
- exp3 (ran): Telegram on net.http: "please save this" → poll → agent writes outside the workspace → approval reaches `telegram.show` → person answers "1" → file written, reply sent.
- exp4 (ran): `commands` definer + `codex` plugin: `/codex login` completed in 3.1 s against the fake auth (one dialog, three polls), token stored as the plugin's secret, `codex.chat` used it.
- exp5 (ran): sibling import refused; bare installed name not found; full path runs; 5 nested layer runs at ~0.19 s each.
- Not run: Pillow/numpy are not in the floor's venv, so no real technique was rendered; the chain-root wording with a thread-started poll is read from boxes.py, not run.

Note: /home/model/second-brain has uncommitted changes (README.md, demos/) that were there before I started; I touched nothing there or in Uploads. Port 8765 is held by some other local server.
