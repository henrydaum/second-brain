# Audit: box machinery and the plugin-facing package (`secondbrain/`)

Repo `/home/model/second-brain` at HEAD 9be130c. Read every file below in full; ran the area's tests; ran small experiments (scripts under `/tmp/audit/boxes/`). No linter is installed in `.venv` (no ruff/pyflakes), so static checks were by reading.

## 1. Scope

| file | lines | longest function |
|---|---|---|
| floor/boxes.py | 536 | open_plugin 36, _read 30, run_script 29 |
| floor/handles.py | 139 | drop 19 |
| secondbrain/manifest.py | 609 | read 79, _grants 54, _methods 43, read_script 35 |
| secondbrain/box.py | 309 | Child.run 41, invoke 35 |
| secondbrain/sdk.py | 189 | — (all ≤ 10) |
| secondbrain/plugin.py | 181 | — |
| secondbrain/wire.py | 157 | encode 31 |
| secondbrain/loader.py | 117 | — |
| secondbrain/__init__.py | 9 | — |
| tests: test_boxes.py 552, test_box_edges.py 299, test_plugin_contract.py 378, test_handles.py 166, test_wire.py 58 | 1453 | — |

No test_manifest*/test_sdk*/test_wire* beyond test_wire.py; manifest and SDK tests live in test_plugin_contract.py; script-limit parsing is pinned in tests/test_scripts.py, min_approval_mode in tests/test_modes_in_force.py (outside my area, read for coverage only).

Tests run: `pytest tests/test_boxes.py tests/test_box_edges.py tests/test_plugin_contract.py tests/test_handles.py tests/test_wire.py` → **159 passed in 21.5 s**.

## 2. Ratings (1–5)

- **Correctness 4** — the core paths (wire, crash containment, timeouts with paused clocks, handle ownership) hold up under experiment; the bugs found are at edges (inline timeouts ignored, one inconsistent `busy`, a TypeError that escapes the manifest reader).
- **Design/structure 4** — two box kinds behind one small interface, one dispatch path, JSON-normalised values on both kinds, AST-read manifests: the architecture is clean and explained; the main weaknesses are a 13-parameter `Box.__init__` duplicating the Manifest, and floor-side code living in the plugin-facing package.
- **Readability 4** — module docstrings explain intent well; names mostly say what; a few functions (`manifest.read`, `_grants`) are long but linear.
- **Error handling 4** — every error crosses with kind/code/retryable; messages name the file, line and fix; a few gaps (reader thread dies on TypeError, `busy` not retryable in one place, literal_eval TypeError escapes).
- **Tests 4** — end-to-end with real subprocesses, run twice (process/inline) for parity, edge cases pinned; gaps: no test of inline call timeout (which is why the bug survives), MAX_REQUESTS path, plugin-side timeout/memory_mb/autoload/subprocess parse errors, Handles.drop on plain handles.
- **Docs 4** — BOXES.md/LIMITS.md/SDK.md match code on numbers; one real disagreement (inline timeouts) and one undocumented behaviour (stream.close releases plain handles; floor-held handles never freed).
- **Security 3** — consistent with the owner's "stop stupid bots" goal; but `_refuse_aliases` misses `import x as capability`, the plugin-facing package ships the floor's own loader/manifest code into the box, and the SDK object exposes `update()`/`_transport` to plugin code. None is a hole (the floor re-checks at dispatch), all are tripwires a new contributor may misjudge as walls.
- **Performance 3** — `ProcessBox._call` polls every 50 ms per in-flight call; values are JSON-encoded twice per answer (once to check, once to send) on both sides; `Handles.export` scans all entries per mint.

## 3. Strengths

- **One interface, two kinds, real parity testing.** `Box.call` (boxes.py:91-112) does localize → busy cap → `_call` → export identically for both kinds; `InlineBox._call` round-trips args and result through `wire.roundtrip` (boxes.py:399) so an inline plugin sees the same data as a process one. Tests run most cases under both `where` values (test_boxes.py:23, test_handles.py all four a×b combinations).
- **The wire refuses in the sender** (wire.py:47-77): a non-crossable value raises `Failed('not_crossable')` with a message saying what to send instead, before a byte is written; surrogate text is caught (wire.py:50-53) and pinned (test_box_edges.py:84). `serve` packs the answer once before sending so a bad return becomes an error answer, not a hang (box.py:258, boxes.py:300).
- **Errors keep their kind and code across any number of boxes** (wire.py:145-157; test_wire.py:52, test_boxes.py:485).
- **Clocks that pause while the person is asked** (`_Call` boxes.py:150-179, nested pause counting; `Chain.timed`; tested test_boxes.py:497 and test_box_edges.py:213 for "a script's timeout includes the plugins it calls").
- **Crash containment with a useful message**: `_stopped()` reports exit code and last stderr lines (boxes.py:321-326), pinned by test_box_edges.py:70.
- **Loader checks bytes against the manifest's sha at exec time** (loader.py:78-80) and `_where` re-checks before the validator runs (boxes.py:453-458): TOCTOU is closed and tested (test_boxes.py:323).
- **Handle tokens are minted by the floor, scoped to holders** (handles.py:48-77); a forged or borrowed token is refused (test_handles.py:140); tokens die with the owner and orphaned streams are closed (handles.py:104-122).
- **Manifest errors name file:line and the fix** — 50+ refusal cases pinned with their messages (test_plugin_contract.py:184-246).
- **Process hygiene**: private stdin/stdout copies, fd 1 redirected to stderr (box.py:292-304), env whitelist, `MALLOC_ARENA_MAX`, temp cwd removed on stop (boxes.py:202-209, 369; test_box_edges.py:235).

## 4. Problems, ranked

### Must fix

1. **Inline calls ignore `timeout` entirely — doc says they are abandoned.** boxes.py:393-399: only `on_load`/`on_unload` go through `_with_grace`; every other method runs to completion whatever `timeout` says. `Dispatcher.dispatch` passes `timeout=box.timeout or CALL_TIMEOUT` (dispatch.py:185), which is silently dropped. docs/BOXES.md:103 says "an inline call can only be abandoned (it keeps its thread)", SDK.md:438 says a call that runs too long "is stopped". Experiment: inline `slow.wait(1.5)` with `timeout=0.2` returned `done` after 1.50 s. Why it matters: a bundled plugin that hangs hangs every caller (and the floor's lifecycle thread) with no limit; the manifest `timeout` attribute means nothing inline. Smallest fix: route every inline call through `_with_grace` (it already exists) when `timeout` is set, or change the two docs to say inline calls have no timeout. Add a parametrized test (`test_a_runaway_call_is_killed` runs process-only, test_boxes.py:269).

2. **`ast.literal_eval` TypeError escapes the manifest reader as a bare TypeError.** manifest.py:355-358, 246-249, 489-492 catch only `ValueError`; `name = {[]: 1}` or a default `n={[]: 1}` raises `TypeError: unhashable type: 'list'` out of `manifest.read()` (experiment confirmed). Callers (discovery, `plugins.validate`) expect ManifestError. Fix: `except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)` in one shared helper (see 6).

3. **Busy from MAX_REQUESTS is not retryable, unlike the other two busy errors.** boxes.py:276-277 builds `{"kind":"failed","code":"busy"}` without `retryable`; boxes.py:104 and box.py:236-238 set `retryable=True`; SDK.md:451 promises "busy (retryable)". Experiment: `busy retryable=False`. One-word fix.

### Should fix

4. **The process box's reader thread dies silently on anything but the four listed exceptions.** boxes.py:283-289 catches ProtocolError/Failed/OSError/ValueError; `wire.decode` can raise TypeError (`{"__bytes__": 5}` → experiment: TypeError from b64decode), and `message.get("id")` etc. can be wrong-typed. The thread then exits without `_died()`: every call in flight waits until its timeout (300 s default), and the box is neither dead nor serving. Same pattern in box.py:246 (child side; there the main thread exits, so the floor at least sees EOF). Fix: `except Exception` as the last arm, treating it like ProtocolError. Also `Failed` in that except list is dead (nothing in the loop raises it: `_answer` swallows it).

5. **`Handles` has no release for plain handles; `stream.close` secretly is one; floor-held handles leak.** handles.py:97-102 `close` does not check `entry.stream`, so `stream.close(doc)` releases a `handle(obj)` (experiment: it works, then `use` → unknown_handle). Nothing documents that, and there is no `handle.release`. Handles exported to the floor itself (holder "floor"/"user", e.g. `box.call` from a syscall or the UI) are never dropped because `drop()` runs only when a box stops (handles.py:104). Experiment: after `docs.open` from the floor, `_entries` holds `('docs', {'floor'})` for the life of the owner. Why it matters: the 1000-per-owner LIMIT (handles.py:42) is reachable by a long-running owner with no way out except restart. Fix: either document `stream.close` as `release` and rename (`Handles.METHODS = ("stream.next", "stream.close", "handle.release")`), and/or let `Box.call` for non-plugin holders release on return.

6. **Duplication between plugin and script manifest validation.** manifest.py:194-198 vs 250-254 (timeout/memory_mb checks, verbatim); 235-249 vs 344-358 (read literal assignments from a body, verbatim); `_dialog` 425-432 vs `_mode` 440-458 (decorator-count, reserved-name and `(self, sdk, x)` signature checks). Each attribute now needs changes in five places: `Plugin` class attrs (plugin.py:139-148), its docstring (plugin.py:106-120), `DECLARATIONS` (manifest.py:36), `Manifest` fields (manifest.py:110-114), `read()` (manifest.py:191-202). No test pins that `DECLARATIONS` equals the Plugin class's attributes. Fix: one `_literals(path, body, keys)` and one `_limits(path, decl)` used by both readers; one `_hook_like(at, node, decorator, third_arg)` for dialog/mode; derive `DECLARATIONS` from `Plugin.__annotations__`.

7. **`ProcessBox._end()` reports a normal stop as a death.** boxes.py:348-368 `_end` always calls `_died()` (boxes.py:328-341), which calls `dispatcher.died(box)` → `lifecycle.box_died` → `_died` on the lifecycle thread (lifecycle.py:89-92, 204). It is harmless only because `_unload` sets `State.UNLOADING` first (lifecycle.py:268) and `_died` checks `ACTIVE`. `InlineBox._end` does not report. A clean stop should not go through a function named `_died`; pass a flag or split "mark dead + settle calls" from "report a crash".

8. **`_refuse_aliases` checks the wrong side of `as`.** manifest.py:570 tests `alias.name in CONTRACT_NAMES`, so `import json as capability` passes the manifest (experiment: manifest accepted `a.go`; the box then fails to start with "TypeError: 'module' object is not callable"). It also misses AnnAssign/AugAssign/for/with targets. The consequence is a confusing start-up error instead of a file:line refusal. Fix: test `alias.asname` too.

9. **`Box.__init__` takes 13 parameters that are all Manifest fields, then `box.manifest` is set afterwards** (boxes.py:67-85, 484-489). `_start_message` reads `self.methods` and `self.manifest.modes` for the same kind of fact (boxes.py:140-145) and must guard `if self.manifest`. Two ways to know one thing. Fix: give `Box` the manifest (or a small `Code` record shared by plugin and script manifests) and derive the rest.

10. **The plugin-facing package carries the floor's parser and loader.** `secondbrain/__init__.py` says it is "what a plugin is allowed to import", but `secondbrain.manifest` (floor-only, imports `ast`), `secondbrain.loader` (can `unload()` any package) and `secondbrain.box` (`Child`) are importable by plugin code in either box. MAX_TIMEOUT/MAX_MEMORY_MB/BUILTIN_MODES live in plugin.py (plugin.py:38-40) though they are floor policy. Not a security wall by the docs' own admission, but a new contributor will read "stdlib-only package that crosses into a box" and assume the parser is not in it. Fix: move manifest.py to floor/ (box.py and loader must stay; they run inside the box).

11. **`SDK` exposes floor-facing surface to plugin code.** sdk.py:164 `update()` and `_transport` are public/obvious on the object the plugin holds; `sdk.plugin` exists (sdk.py:159) but the manifest refuses reading it (manifest.py:553; experiment: "use 'sdk.plugin.<method>(...)' directly"). `SDK_NAMES` (manifest.py:45) and `RESERVED_CAPABILITIES` (manifest.py:51) are two lists that must agree with the SDK class by hand. Fix: drop `plugin` or add it to `SDK_NAMES`; make `update` `_update`.

12. **`Stream` objects are never closed if the caller does not iterate.** sdk.py:91-119: a method result discarded (`sdk.docs.words(doc)` with no loop) keeps the provider's generator open until either box stops; no `__del__`, no context manager. Documented nowhere. Either document or make `Stream` a context manager and say so in SDK.md.

13. **`Owned.export` skips tuples; the wire accepts them.** box.py:51-61 walks list/dict only; a tuple containing a generator reaches `wire.encode`, which iterates tuples (wire.py:65) and fails with "a generator cannot cross" (experiment), while the same value in a list works. One-line fix: `isinstance(value, (list, tuple))`.

14. **Missing tests** (each is a behaviour a change could break silently): inline timeout (item 1); MAX_REQUESTS refusal (boxes.py:273-277); `table` messages reaching a process box after another plugin loads (`sdk.available()` changes; box.py:244-245); plugin-side parse errors for `timeout`/`memory_mb`/`autoload`/`subprocess` (manifest.py:191-198 — only the script side is pinned, tests/test_scripts.py:66-74); `Handles.drop` releasing an orphaned plain handle (handles.py:117-122); `wire.walk`; a `_with_grace` on_load that finishes with an exception.

### Nits

15. `ProcessBox._call` polls `state.done.wait(0.05)` (boxes.py:231): 20 wake-ups/s per in-flight call, up to 128 per box. Wait on the remaining time instead (recompute after each wake; pause makes it at most one extra wake per prompt).
16. Every answer is JSON-encoded twice (box.py:258 then 266; boxes.py:300 then 305-311). Pack once, send the bytes.
17. `Handles.export` counts the owner's entries with a full scan under the lock per minted handle (handles.py:60). Keep a per-owner count.
18. `run_script` hands out `box._kill` (boxes.py:533), a private method, as the public stop callback.
19. `ProcessBox.start`: if `_send` of the start message fails, `_died()` runs but `_end()` does not — pipes and the temp cwd are left to the GC (boxes.py:214, 348-369).
20. `_grants` refuses any string literal that starts with `"sdk."` with the message "looks like a way round the SDK rules" (manifest.py:519-521) — a help text like `"sdk.db.query takes..."` is refused while `"see sdk.db.query"` passes. The rule is fine; the message should say what it actually forbids.
21. `_streams` in sdk.py:121-129 re-implements `wire.walk` (wire imports sdk, so the helper would have to move to sdk).
22. `Box.refresh` for a process box can raise `Failed(box_exited)` from `_send` (boxes.py:247) into lifecycle `_tables`; lifecycle wraps it (lifecycle.py:284) — hidden coupling worth a comment on `refresh`.
23. Test hygiene: stray `print` in test_box_edges.py:288; `d.opened = boxes` in test_boxes.py:117-119 is unused; timing asserts like `< 1.5` (test_boxes.py:288) and `< 5` will flake on a loaded machine.
24. `MODE = "mode:"` / `DIALOG = "dialog:"` method names (box.py:29-30) are a third naming scheme next to `capability.method` and `__dunder__`; `Box.call` treats only `__` as a floor call (boxes.py:97), so `mode:x`/`dialog:` calls count against MAX_CALLS and go through `localize` — probably intended, but undocumented in wire.py's message table (wire.py:17-19 lists only `__stream_next__`/`__release__`).

## 5. Open design questions for the owner

1. Should inline plugins have a timeout at all? If "inline means trusted" extends to "trusted not to hang", say so in BOXES.md and drop `timeout` from the inline path; otherwise `_with_grace` for every inline call.
2. A timeout kills the whole process box, taking every concurrent caller's call with it (boxes.py:233-236; BOXES.md:63 acknowledges). Is that the intended price of thread-per-call, or should a box with other calls in flight be given a grace before the kill?
3. Plain handles: is there meant to be a release call, or do handles live until the owner stops by design? If the latter, LIMIT=1000 needs to be documented as a per-lifetime budget for long-running owners.
4. Where should floor-only code live? `secondbrain.manifest` is the floor's parser but ships in the box's import space; moving it to `floor/` would make `secondbrain/` exactly "what crosses".
5. Declarations are defined in five places by hand (item 6); is a single source (the `Plugin` class annotations driving `DECLARATIONS` and `Manifest`) acceptable, or is the explicit list preferred for readability?

## 6. Could not check

- No linter available in `.venv`; unused imports/variables were checked by eye only.
- Memory-limit behaviour (`_apply_limits`, box.py:271-289) beyond the existing test; RLIMIT_AS on this machine was not probed.
- Behaviour under many boxes (thread/fd counts with 128 calls × N boxes) — not load-tested.
- `dialogs.py` / `dispatch.py` pause/resume callers were read only for the call sites, not audited (another area).
- Windows paths (`SYSTEMROOT` in ENV_KEEP suggests intent) — not tested.
