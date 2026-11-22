# Audit: the kernel's housekeeping (floor/paths, store, log, discovery, validator, registry, watcher, lifecycle, run, main, templates, bundled)

Repo /home/model/second-brain at 9be130c. Nothing in the repo was changed. Scratch files: /tmp/audit/core/.
Every claim below was read in the file named or run; where I only inferred, I say so.

## 1. Scope

| file | lines | | file | lines |
|---|---|---|---|---|
| floor/validator.py | 676 | | floor/store.py | 88 |
| floor/lifecycle.py | 293 | | main.py | 78 |
| floor/registry.py | 183 | | floor/discovery.py | 68 |
| floor/paths.py | 153 | | floor/run.py | 64 |
| floor/watcher.py | 135 | | floor/log.py | 50 |
| templates/plugin.py | 34 | | bundled/ | two .gitkeep files, no code |

Tests read: tests/test_validator.py (382), test_lifecycle.py (414, also covers the registry and the watcher), test_paths.py (41), test_bootstrap.py (44), conftest.py (38). There are no test_registry*/test_watcher*/test_discovery* files; those parts are pinned only through test_lifecycle.py and test_bootstrap.py.
Ran: the four test files — 278 passed in 28 s. No linter is installed in .venv (no ruff/pyflakes), so none was run.
Longest functions in the area: Lifecycle._sync 36 lines, discover 33, validator._resolve 27, Watcher.check 26, Lifecycle._load 26 — nothing overlong.

## 2. Ratings (1–5)

- Correctness: 4 — everything tested holds and the experiments I ran behaved as the docs say, except one silent failure (a damaged settings.json stops hot-reload with no log line, §4.1) and a handful of validator false verdicts (§4.3–4.5).
- Design/structure: 4 — registry/watcher/lifecycle is a clean three-way split with one worker thread and one settle rule; the validator is the weak spot: four hand-written tables plus run-time introspection of the floor's own interpreter, which is not the plain allow-list its header claims.
- Readability: 4 — intention comments are the best I have seen in a codebase this size; the validator's visitor has several 3-line boolean conditions that need a second read (validator.py:512–514, 517, 531–532, 466).
- Error handling: 3 — messages say what to do instead (store.py:38, validator fixes, registry.waiting), but fire-and-forget lifecycle orders swallow Failed silently (lifecycle.py:140–143), discovery drops OSErrors from the boot report, and Ctrl-C during startup skips shutdown.
- Tests: 4 — behaviour-level and thorough for the validator and the settle rule; gaps: the RESYNC hash path, main.run, store atomicity, damaged settings, folder plugins that are still being written; two watcher tests set private fields.
- Docs: 4 — accurate on the whole; LIFECYCLE.md:94 names a parameter that does not exist, KERNEL_REVIEW.md line counts are stale, store.py advertises a file that does not exist.
- Security (validator only): 3 — sound for "stupid, not malicious" code, with clear fixes; but its verdicts depend on the floor's interpreter state and it refuses some harmless code (§4.3–4.5). It is explicitly not a sandbox (validator.py:21–23), which is honest.
- Performance: 4 — validate() is 2 ms warm (60 ms and 109 stdlib imports on first call); plugins.list() re-reads settings.json twice per plugin (registry.py:175–176); _tables() broadcasts to every box after every single load (lifecycle.py:260, 278), O(N²) messages at startup. Fine at the intended scale.

## 3. Strengths

- One thread changes state (lifecycle.py:118–145): orders go through a queue, orders given from the worker run inline (line 121–122), and can_wait (102–115) stops a plugin from deadlocking on its own stop. test_plugins_manage_plugins_through_the_sdk pins the "scheduled" answer.
- The settle rule is four lines (lifecycle.py:222–232) and the registry answers exactly the two questions it needs (provider, dependents). test_lifecycle pins load order, unload order, cycles, stale providers, shadowing, crashes and shutdown — by behaviour, not by internals.
- The watcher's stability rule (watcher.py:108–119) is simple and right: per-plugin, two identical looks, "changing" handed to the lifecycle as hold. I verified the RESYNC blind-spot story end to end: an edit with the same size and mtime is invisible to plain looks and picked up by a forced look (/tmp/audit/core/resync.py).
- paths.py is the one place paths are spelled; I grepped floor/, secondbrain/ and main.py: every reader uses paths.X at call time, none copies a name at import (the rule at paths.py:27–28 is actually kept). use_workspace refuses to nest the data folder or the checkout (paths.py:94–96), and test_modes_in_force.py:427–431 pins that.
- store.write is a proper atomic replace with fsync of file and directory (store.py:56–66), and read's error says exactly which file to fix or delete.
- Validator errors name the replacement ("use sdk.fs.read / sdk.fs.write instead"), and test_effect_modules_are_errors_that_name_the_sdk_way pins that every refusal names an SDK way. test_every_pure_module_is_trusted pins the whole PURE_MODULES table. test_files_are_never_executed pins the core promise.
- Lifecycle._work catches BaseException so one bad order cannot kill the worker (lifecycle.py:140); the watcher does the same per look (watcher.py:134).

## 4. Problems, ranked

### 4.1 A damaged settings.json silently disables hot-reload — must fix
lifecycle.py:140–143: the worker logs an order's exception only if it is not a Failed; store.read raises Failed for a damaged file (store.py:38). The watcher calls sync(wait=False) (run.py:28), so nobody waits on the slot and nobody logs. Verified (/tmp/audit/core/settings_damage.py): with "{not json" in settings.json, a new plugin dropped in the workspace is never registered and the log has no line about it; an explicit sync() raises the right message. lifecycle.list() also raises through registry.describe → policy.always → store.read, so plugins.list() is down too.
Smallest fix: in _work, log every error of an order that nobody waits for (pass wait into the slot and log when not waited), or catch Failed in _sync around store.read and log it once.

### 4.2 Ctrl-C during startup skips shutdown — should fix
main.py:61–62 installs the signal handlers after floor.start() (line 57). Loading runs process boxes and on_load hooks, so startup can take seconds; a Ctrl-C then raises KeyboardInterrupt in the main thread and floor.stop() (line 66) never runs: no on_unload, no "stopped" log. (Inferred from reading; not run.) Fix: install the handlers before floor.start(), or wrap start..stop in try/finally.

### 4.3 The validator's "opaque" attribute names are whatever the floor's interpreter happens to hold — should fix
validator.py:314–331 builds _REACH_NAMES from vars() of every pure module loaded in the floor's process (109 modules imported at first call). On Python 3.12.3 that set contains ordinary words: stat, platform, sys, os, socket, urllib, threading, inspect, linecache, copyreg, quopri (/tmp/audit/core/exp1 output). So `x = result.stat` or `x = thing.sys` on any non-sdk object marks a plugin untrusted (verified), and the list changes with the Python patch level. Fix: freeze the list into a literal table (it is 32 names) and keep the introspection as a test that the table is still complete — the table then reads like the rest of the file and verdicts stop depending on the interpreter.

### 4.4 The allow-list is four tables plus reflection, and the tables disagree with each other — should fix
- IMPURE_NAMES blocks ("mimetypes","init") and tells the author to use guess_type "without init" (validator.py:107) — but guess_type calls init() itself (/usr/lib/python3.12/mimetypes.py:326–327); the rule cannot be obeyed and blocks nothing. Drop the entry.
- PURE_NAMES (line 53) lets `from threading import Lock` through but `import threading; threading.Lock()` is untrusted (verified) — same code, two verdicts, documented in SDK.md:449 as if intended. Either accept threading.<lock> attribute chains via _resolve or say in the table why not.
- _impure_objects (294–311) is keyed by id() of live objects and also guesses "main/_main/_test" entry points by name. Together with _reach_names the verdict comes from the running floor rather than from the tables, which is the opposite of the header's "it is an allow-list" (line 19). The doc is half right; the code is half introspection.
- _resolve (350–376) and _object (382–400) are the same walk written twice; _object even calls _resolve first and then walks again. Fold _object into _resolve returning the object too.
- _classify line 273: `(top == "secondbrain" and dotted.count(".") == 0)` can only be true when dotted == "secondbrain", which is already in PLUGIN_API. Dead clause.
- validate() line 243 catches UnicodeDecodeError and ValueError; the first is a subclass of the second.

### 4.5 Validator false refusals on harmless code — nit each, but a refused plugin cannot load
All verified with /tmp/audit/core/exp1.py:
- `if __debug__:` → error "reaches interpreter internals" (not in ALLOWED_DUNDERS, line 155).
- Any non-docstring string containing __dict__/__code__/etc. is an error (visit_Constant, 592–596): `description = "returns the object __dict__ as a mapping"` refuses the plugin.
- Aliases are file-wide, not scoped (426, 537–543): `import json` then `def f(json): json.x = 1` is "changes json.x, which is shared with the app".
- `def f(open): return open` is an error because open is not in SHADOWABLE (164); conversely SHADOWABLE uses the file-wide bound set (653–665), so `def g(input=None)` anywhere makes a top-level `input('password: ')` trusted. Both follow from _bound_names having no scope.
- visit_Call marks Name nodes with a private attribute `func._called = True` (556) that visit_Name reads back (500): state smuggled through the AST rather than through the visitor. Works, but nobody will find it.

### 4.6 discovery reports the same fact twice, and not always — should fix
discovery.py:53–59: a ManifestError goes into both found.errors and found.broken; an OSError goes only into broken. main.boot logs errors (main.py:36) and the registry reads broken (registry.py:103), so an unreadable file is a FAILED record but never logged at boot. One collection (broken, path → why) is enough; errors is redundant. Also lines 60 and 64 are two consecutive ifs on the same condition (`m.name not in found.plugins` / `in`), and line 47–49 raises ManifestError purely to reuse the except below.

### 4.7 Lifecycle reaches into a private of one Box subclass — should fix
lifecycle.py:210: `box._stopped() if hasattr(box, "_stopped") else ...`. _stopped exists on ProcessBox (boxes.py:321) and not on InlineBox, hence the hasattr. Give Box one public method (e.g. why_stopped()) with the inline default, and drop the guard.

### 4.8 Wiring of back-references is done two ways — nit
Lifecycle.__init__ sets dispatcher.lifecycle = self (lifecycle.py:50); Floor.__init__ sets dispatcher.on_stop = self.request_stop (run.py:30); dispatch.py:53–54 declares both as "set by whoever". A reader of Dispatcher cannot see who fills them without grepping. Pick one direction (Floor wires both) and say so in one place.

### 4.9 Shutdown: orders queued after the sentinel are dropped silently — nit
lifecycle.py:68–69: stop() enqueues _unload_all then None. Any wait=False order put after None (box_died from dispatcher.close(), a late watcher sync if someone uses Lifecycle without Floor, as the tests' `life` fixture does) is never run and never logged; a wait=True one would block forever. Floor.stop stops the watcher first (run.py:61), so in production only box_died is affected and it is harmless. Worth one comment at line 69, or a check in _order that the queue is closed.

### 4.10 Watcher baseline is taken after the lifecycle's first scan — nit
run.py:37–38: lifecycle.start() scans; watcher.start() then calls look() and treats what it sees as already reported (watcher.py:88–89). A file written between the two is missed until the next RESYNC (≤30 s). Inferred from reading. Taking the baseline before the scan (or passing the first look into sync) closes it.

### 4.11 store.write's hard-link branch breaks its own promise — nit / design question
store.py:51–53 truncates the existing file in place when st_nlink > 1, before writing the temp file. The module docstring promises "either the old file or the new one, never half of each"; in that branch a crash between truncate and replace leaves an empty file, which read() then reports as damaged. The comment says why (a link holder would keep the old contents) but not who would hard-link settings.json. For the stated taste ("stupid bots, not malicious") this looks like a corner worth deleting. Also read() imports Failed lazily twice (lines 37, 40) though policy.py:53 imports secondbrain.sdk at module level, so there is no cycle to avoid.

### 4.12 plugins.list() cost — nit
registry.describe (175–176) calls policy.always twice, each a store.read (file read + JSON parse, under an RLock), per plugin per list(). list() is "free" for plugins (POLICY.md:37), so a polling plugin makes 2N disk reads per call. Read settings once per list().

### 4.13 main.py duplicates boot — nit
main.py:53–55 repeats 23–25 (ensure_layout, log.setup, "starting" line), and Floor.start() calls paths.ensure_layout() again (run.py:36). run() could call boot() and lose the repetition; the plugin table print at 58–59 is the only thing boot does not do.

### 4.14 Tests: what is not pinned
- The RESYNC hash-compare path (the stated reason RESYNC exists, watcher.py:18–20): test_lifecycle.py:327 only checks the empty report shape. My resync.py shows the behaviour is right; nothing in the suite would notice if it regressed.
- Nothing runs main.run(): signals, the 0.5 s wait loop, restart via execv.
- store.py has no test of its own (write/replace, the damaged-file message, update); test_syscalls.py covers it sideways.
- No test for 4.1 (obviously), nor for a folder plugin that is still being written (hold with a folder path).
- test_lifecycle.py:314–315 and 334–335 set Watcher._previous/_reported directly instead of calling start(); a tiny public prime() (or a start(thread=False)) would remove the implementation pin.
- test_lifecycle pins load/unload order by parsing log lines ("floor.boxes: loaded", "floor.lifecycle: unloaded", lines 80, 196, 303) — a change of wording breaks three tests; a list of events on the lifecycle would pin the same behaviour without the log.
- conftest's logfile fixture resets the level but leaves the file handler attached to a deleted tmp dir for the next tests (conftest.py:25). Harmless today.

### 4.15 Docs that disagree with the code — nit
- LIFECYCLE.md:94 `Floor(approver=ask)` — the parameter is answerer (run.py:24).
- KERNEL_REVIEW.md:24 "660 lines", :91 "175 lines" — 676 and 183 now; trivial but it is the document that claims to be a review.
- store.py:9 lists plugins.json "(checkpoints 3–4)" — no such file exists anywhere (KERNEL_REVIEW.md:97 already says so; the docstring should not advertise it).
- validator.py:1–2 "never imports them" is true of plugin files; the validator does import ~109 stdlib modules and secondbrain into the floor process on first use (335–347, 356, 483). Worth one sentence so nobody is surprised by the import side effect.
- registry.py:21–22 says FAILED is "not a loadable plugin, or its last load failed"; LIFECYCLE.md:56 adds "or its box died", which _died does (lifecycle.py:209). Registry docstring is incomplete.
- registry.py:58 and :75 quote annotations ("Box | None", "Record") in a file that already has `from __future__ import annotations`; the quotes are noise.

## 5. Open design questions for the owner

1. Validator: freeze the introspected tables (_reach_names, _impure_objects) into literal tables checked by a test, or keep deriving them from the running interpreter? Today the verdict on `x = result.stat` depends on which Python the floor runs.
2. Should a fire-and-forget lifecycle order ever fail silently? I would say never: every order's failure is logged unless someone is waiting to be told.
3. Is "trusted" meant to be a property of the code or of the code plus the interpreter version? PURE_MODULES and IMPURE_NAMES are per-version judgement calls (tomllib, graphlib, posixpath names); nothing records which Python they were judged against.
4. store.py's hard-link guard (4.11): keep, given the "stupid not malicious" policy?
5. Should plugins.list() stay "free" while it reads settings.json twice per plugin, or should the registry cache the always-allow/deny lists and invalidate on settings change (the watcher already watches that file)?

## 6. What I could not check

- Windows/macOS paths (paths.default_data_dir, _fsync_dir's Windows branch, signals in main.run) — Linux only here.
- Long runs: log rotation under load, the watcher's cost with many plugins, leaks across many reloads.
- Whether a process box dies cleanly when the floor is killed mid-startup (4.2) — inferred from the stdin pipe in boxes.py:210, not exercised.
- An adversarial pass on the validator beyond the false-verdict probes in exp1.py; its own header says determined code gets through, and I did not try.
- demos/ and docs beyond the ones named in the brief.
