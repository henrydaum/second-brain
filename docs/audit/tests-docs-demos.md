# Audit: tests/, docs/, demos/ (Second Brain rewrite, HEAD 9be130c)

Everything below was read in full or run on this machine on 2026-11-22; "verified" means I ran it, "read" means I read the file. Nothing in the repo was changed; scratch files are under /tmp/audit/.

## 1. Scope

| area | files | lines |
|---|---|---|
| tests/ | 23 files (conftest + 22 test files), 805 tests | 5,482 |
| docs/ | 17 Markdown files | 3,296 |
| demos/ | checkpoint2/3/4.py, tour/ (tour.py, common.py, present.py, security.py, sdk_tour.py, kernel.py, 9 plugins, 12 scripts, TRANSCRIPT.md), 4 .mp4 (20 MB) | 3,271 py (401 checkpoints, 1,769 tour drivers, 1,101 tour plugins+scripts) + 1,742 transcript |

Biggest files: tests/test_boxes.py 552, test_modes_in_force.py 488, test_lifecycle.py 414; demos/tour/kernel.py 683; docs/SDK.md 524, AGENT_GUIDE.md 404.

Verified: `pytest tests/` → **805 passed in 101 s** (108 s on a first run with other work on the box); `demos/tour/tour.py` → 442 checks, 0 failed, 30 s; all three checkpoint demos exit 0 with `--fast`. No ruff/pyflakes in the venv; I ran pyflakes from a scratch install (/tmp/audit/pylib): 9 unused imports in tests, none in demos.

## 2. Ratings (1–5)

- **Correctness: 4** — the suite passes, the tour passes, the demos run; but the first thing a newcomer is told to run (AGENT_GUIDE §4) crashes (see P1).
- **Design/structure: 3** — tests are organised by system and read well, but test_boxes.py doubles as a second conftest (7 files import from it), the same 5-line fixtures are copied 7 times, and the suite runs the whole demo tour as three tests.
- **Readability: 4** — test names are sentences that say the behaviour; plugin sources are inline and short; comments say why. Some tests are 40–50 lines of sequential asserts (test_modes_in_force.py:310-355) that fail as a block.
- **Error handling (in tests/tour): 4** — refusals are asserted by code, rarely by full message; `wait_for` helpers time out with a reason.
- **Tests: 4** — broad, behaviour-first, real subprocesses. Gaps: chain-depth limit, log rotation, watcher resync and every dialog/fs size cap are untested (§4 P6).
- **Docs: 3** — SDK.md, LIMITS.md, POLICY.md, BOXES.md are current and good; AGENT_GUIDE.md is broken at its one runnable example; 9 of 17 files are plans/research kept without a clear "historical" mark, and three of them contradict the current docs.
- **Performance (suite): 3** — 101 s, of which 32 s (32 %) is the tour run as tests; the rest is dominated by per-test Lifecycle startup with 3–4 process boxes (test_modes_in_force: 16 tests, 10.7 s, ~0.4 s setup each).

## 3. Strengths

- **Tests pin behaviour through the public surface.** Plugins are written as source strings and run in real boxes; assertions are on return values and error *codes* (`err.value.code == "unattended"`), not messages — e.g. test_boxes.py:172-186, test_syscall_fs.py:132-140, test_scripts.py:165-177. The WHERE parametrisation (process vs inline, test_boxes.py:23) cheaply proves "a plugin behaves the same wherever it runs".
- **Refusal tables are thorough and readable.** test_plugin_contract.py:184-246 (49 manifest refusals, each with the message a user would see), test_validator.py, test_commands.py:59-82 (the lexer-vs-sh disagreements) are exactly the kind of table that catches regressions in a security allow-list.
- **Verifier findings are pinned.** test_box_edges.py and the "verifiers' cases" in test_syscall_fs.py:176-233 (symlinks, hardlinks, /proc/self/root, fifos) keep real attacks fixed.
- **The tour is genuinely useful**: 442 checks, a readable transcript, and a coverage gate (sdk_tour.py:194-214) that fails if a built-in method is added without a tour line.
- **conftest is tiny and sound**: the autouse `data_dir` fixture (conftest.py:13-18) relocates the data *and* bundled trees to tmp_path, so no test can touch the real data folder, and `log_lines` gives one way to read the log.
- **LIMITS.md is accurate**: every constant I checked (boxes.py:51-57, dispatch.py:36-37, net.py:27-31, proc.py:33-37, scripts.py:25-27, dialogs.py:47-50, handles.py:42, policy.py:55, log.py:21-22) matches the table.

## 4. Problems, ranked

**P1 — must fix. docs/AGENT_GUIDE.md §4 harness does not run.** AGENT_GUIDE.md:171 `Floor(approver=ask)` → `TypeError: Floor.__init__() got an unexpected keyword argument 'approver'` (floor/run.py:25 takes `answerer`; renamed at e5c267c, the guide was last edited at HEAD and not updated). After fixing that, line 165 `question.describe()` raises `AttributeError: 'Dialog' object has no attribute 'describe'` — the answerer now receives a `Dialog` (dialogs.py:58), not a `Question`; the exception is swallowed by Dialogs (logged as "native #1 failed") and the call is refused. Verified by running the guide's four code blocks verbatim (/tmp/audit/guide/try.py, try2.py). The same stale `approver=` is in LIFECYCLE.md:94 and BOXES.md:22 (`Dispatcher(approver=...)` — dispatch.py:41 takes `answerer`), and AGENT_GUIDE.md:212-217 describes the fields of the wrong object. Fix: `Floor(answerer=ask)`, `print(dialog.question.describe())` (or `dialog.body`), and say the answerer gets a Dialog whose `.question` carries who/call/args/chain. Note for the lead: the "two fresh sub-agents built a plugin from the guide" result predates e5c267c.

**P2 — should fix. The demo tour is run as three tests and is a third of the suite.** test_tour.py runs `tour.py --part security|sdk|kernel` as subprocesses: 32.0 s of 101 s (verified with --durations). Its kernel part re-proves what test_lifecycle/test_box_edges/test_dialogs already pin (load order, hot reload, broken plugins, crash, busy, two answerers, nobody answers) and its speed chapter (kernel.py:647-683: 1,000 serial calls + 64×5 concurrent) runs on every `pytest`. It also carries timing asserts (median < 50 ms, kernel.py:672; took < 2.0 s, :471; < 1.5 s, :487) that will fail the *unit* suite on a loaded machine. Smallest fix: mark it `@pytest.mark.slow` and deselect by default (`addopts = -m "not slow"` in pyproject), or keep only `--part security` in the suite. Separately, test_tour.py:16 wraps each part in `timeout=600`: a hung tour costs 10 minutes before it reports.

**P3 — should fix. test_boxes.py is a second conftest.** `from test_boxes import WHERE, plugin, Asker, Danger` appears in 7 files (test_box_edges:16, handles:9, scripts:14, syscall_fs:12, syscall_net:20, syscall_proc:15, syscalls:14); importing it also executes test_boxes' module-level fixtures. Meanwhile the same `d` fixture (Dispatcher + stop every box) is copied 7 times (box_edges:20, handles:97, scripts:21, syscall_fs:16, syscall_net:108, syscall_proc:21, syscalls:18), the `life` fixture 4 times (approval_modes:65, modes_in_force:114, info:30, lifecycle:53), `write/put/plugin` 7 times, `wait_for` 4 times with two different contracts (lifecycle:360 and proc:57 assert; scripts:43 and dialogs:109 return bool), `code(fn)` 3 times, and a scripted person 6 times under 2 names with 3 different behaviours (Asker pops and IndexErrors when empty: boxes:39, lifecycle:44, policy:19; Person defaults to "no": approval_modes:50, modes_in_force:101; Person defaults to None with delay+cancel: dialogs:65). Smallest fix: move `plugin()`, `WHERE`, the `d`/`life` fixtures, one `Person(*answers, default=...)` and one `wait_for` into conftest.py; delete the copies.

**P4 — should fix. Tests reach into private attributes.** `d._check = lambda ...` to switch the policy off (test_boxes:154, syscall_fs:26, syscall_net:110, syscall_proc:38, syscalls:193,205); `Watcher._previous/_reported` set by hand (test_lifecycle:314-315, 334-335); `life.dispatcher.dialogs.native[0]` (test_lifecycle:269); `._runs` (test_scripts:40); `._stop_all()` (test_syscall_proc:27,180); test_syscall_net:236 plants a `SimpleNamespace(declared=..., stop=...)` into `d.boxes` to fake a plugin's settings declaration. Each is a rename away from breaking 6 files at once. Smallest fix: a `Dispatcher(policy=None)` or `Policy.off()` for "judge nothing"; a `Watcher.prime()`; a public `Proc.stop_all()` (dispatcher.close already calls it).

**P5 — should fix. Tests that pin log lines and wall-clock time.** Ordering is proven by parsing log text: test_lifecycle.py:80-81 ("floor.boxes: loaded"), :196-197 and :303-304 ("floor.lifecycle: unloaded"), test_boxes.py:137-138, :255-256; a wording change in a logger call breaks them. Timing asserts that assume an idle 4-CPU box: test_boxes.py:288 (4 concurrent 0.5 s calls < 1.5 s), test_scripts.py:118 (4 script boxes spawned and finished < 1.5 s), test_syscall_proc.py:142 (`GRACE <= elapsed < GRACE+3`), test_dialogs.py:235 (< 0.9 s), test_scripts.py:94,188,250, test_box_edges.py:101,130,222. test_box_edges.py:272-299 depends on the child *running out of threads* at memory_mb=256 with 150 callers — environment-dependent (ulimit -u, overcommit); and it leaves a debug `print("first round:", ...)` at line 288. Smallest fix: assert order from `lifecycle.list()`/a hook instead of the log; widen the windows or assert only the upper bound that matters (killed, not waited for).

**P6 — should fix. Things only the tour tests, or nobody.** The chain-depth limit (dispatch.py:161-182, code `too_deep`, MAX_DEPTH) is exercised only by demos/tour/kernel.py:572-592 — `grep too_deep tests/` finds nothing. Also untested anywhere: watcher RESYNC (the every-30-looks hash compare LIFECYCLE.md:28 promises), log rotation (log.py:21-22), dialog caps MAX_TITLE/MAX_BODY/MAX_OPTIONS/MAX_TEXT, fs MAX_SCAN/MAX_HITS/`scan_truncated`/`skipped_large`/`multiline`, proc KEEP_ENV/SSH_AUTH_SOCK, boxes MAX_REQUESTS/START_TIMEOUT, scripts STOP_WAIT. Modules with no owning test file, tested only through others: floor/registry.py, store.py (one test, test_syscalls:139), discovery.py (two), log.py (two), run.py (three in test_lifecycle), secondbrain/loader.py and box.py (only via test_boxes). Smallest fix: a test_dispatch.py holding the too_deep case (two plugins calling each other, as kernel.py does) and a test_store.py.

**P7 — should fix. Plan/research docs are kept as if current, and three contradict the code or each other.** APPROVAL_MODES_PLAN.md:13 "the mode resets to ask at every start" vs SDK.md:272/POLICY.md:150 "outlasts a restart" (test_approval_modes.py:172 proves the latter). UI_PLAN.md:11-12 says a "silence" answer and `floor.silenced_plugins` were built; APPROVALS_PLAN.md:4 says "silence is gone" (grep: no such setting in floor/). POLICY.md:203-204 lists "never offering always for shells and interpreters" as not done; test_commands.py:322-329 shows it is done. FLOOR.md:110 names a `security` syscall that does not exist and omits `info`, `approvals`, `dialog` (syscalls/__init__.py:98). FLOOR.md:26,149-150 and BOXES.md:5 still speak in "checkpoint 2/3/4/5" terms that mean nothing to a reader of the repo. KERNEL_REVIEW.md:5 says 538 tests (now 805) and its own suggestion #3 ("retire the plan documents or mark them historical") is still open. SDK_BUILTINS.md:9 says the syscalls live "today in floor/core.py" and "nothing here is built yet". Five docs cite `~/research/...` (BOXES.md:10, FLOOR.md:12, CHECKPOINT3_RESEARCH.md:4, PERFORMANCE.md:7, SYSCALLS_PLAN.md:109) — a folder outside the repo. LIMITS.md:71 says "Nine" floor settings and omits `floor.approval_mode_from` (policy.py:57). Smallest fix: a docs/README (or a 6-line index at the top of FLOOR.md) naming the four current docs, and a one-line "Historical (YYYY-MM-DD): superseded by X" banner on the rest; fix the six stale lines named above.

**P8 — nit. demos/tour/TRANSCRIPT.md and the .mp4s are committed build artefacts.** The transcript is regenerated by every `tour.py` run and differs run to run (148 differing lines between the committed one and my run: timings, random ids, `ls -la` dates, "proc calls received 13 vs 12"); its first line still carries the *previous* tour.py wording ("matched what docs/TOUR_PLAN.md expects" vs tour.py:34-36 at HEAD), so it was not regenerated after the last edit. demos/tour.mp4 is 18.7 MB in a 22 MB .git. Smallest fix: .gitignore the transcript (test_tour already writes its own to tmp) or commit it deliberately on release; keep videos out of git.

**P9 — nit. Dead and odd code in tests/demos.** test_boxes.py:117-119 `boxes = []; d.opened = boxes` is never read (grep `.opened` → only that line). security.py:32 sets EXPECTED["A10"] = None with a comment, then :42 overwrites it unconditionally. common.py:248 `_dialogs = dialogs` aliases a public method under a private name and kernel.py/sdk_tour.py call the private one (kernel.py:362,371,553). present.py:123-134 calls security.`_round`, `_four_answers`, `_mode_as_minimum`, `_impostor`, `_restart` — a second copy of security.run()'s sequence that must be kept in step by hand. Unused imports (pyflakes): test_box_edges.py:2,7,14; test_handles.py:7; test_paths.py:2; test_syscalls.py:13; test_boxes.py:20; test_policy.py:2,10. `row()`, `code_of()`, `main()` are copied verbatim into 10 of the 12 tour scripts (sdk_basics.py:66-80 etc.) — forced by the single-file script contract, but worth a note in the folder.

**P10 — nit. Two test files for one subject, with a plugin of the same name and different body.** test_approval_modes.py and test_modes_in_force.py both define `CAREFUL` (approval_modes:14 allows /tmp writes; modes_in_force:47 allows paths containing "yes"), both a `Person`, both a `life` fixture that loads plugins into a Lifecycle; the split is "the decorator and choosing" vs "the mode at work", which the reader only learns from the docstrings. Their `life` fixture starts 2–4 process boxes per test: 4.1 s + 10.7 s for 28 tests. Smallest fix: merge, or share one module-scoped Lifecycle where tests do not change the plugin set.

**P11 — nit. sdk_tour.py:243 replaces `dispatcher.dispatch` with a counting wrapper** to find out which methods the scripts called — a monkeypatch of the kernel's one entrance inside a demo that doubles as a test. A `Dispatcher.on_call` hook (or reading the log, which already names every call) would not break when dispatch grows a parameter.

**P12 — nit. A test that can write the real data folder.** test_paths.py:9-11 `test_data_folder_is_never_inside_the_checkout` calls `paths.relocate()` with no argument, pointing the module globals at ~/.local/share/second-brain for the rest of the test; it only reads, but the pattern is one line from a test writing into the person's data.

## 5. Docs table

| file | purpose | status | suggestion |
|---|---|---|---|
| FLOOR.md | the map of the kernel | current, with stale lines: :110 (`security` syscall; missing info/approvals/dialog), :26/:149-150 checkpoint vocabulary, :12 `~/research/` | keep; fix the three lines; make it the docs index |
| BOXES.md | process/inline boxes, loading, calls, handles | current; stale :22 `Dispatcher(approver=...)`, :10-12 `~/research/` reports, :5 "checkpoint 2" | keep; fix :22 |
| POLICY.md | verdicts, rules, standing answers, modes | current; stale :203-204 ("never offering always for shells" is done) | keep; drop that bullet |
| LIFECYCLE.md | registry/watcher/lifecycle | current; stale :94 `Floor(approver=ask)` | keep; fix :94 |
| SDK.md | the plugin author's reference | current (checked every limit and method list against code) | keep |
| AGENT_GUIDE.md | newcomer walkthrough | **broken**: :171 `approver=`, :165 `question.describe()`, :212-217 wrong object; dated "as it stands on 2026-11-21" | keep; fix §4; re-run the four blocks after every kernel API change (or make tests/test_agent_guide.py run them) |
| LIMITS.md | every fixed number | current; :71 "Nine" omits approval_mode_from | keep |
| TOUR_PLAN.md | tour design + expected tables | current as a record; says itself the code's EXPECTED table wins | keep, mark "design record" |
| KERNEL_REVIEW.md | a dated review | historical (538 tests → 805; suggestions 1,3,4,6 open, 2 done) | mark historical or turn into a living TODO |
| PERFORMANCE.md | measurements 2026-11-21 | historical with a status note; cites /tmp and ~/research paths | mark historical |
| APPROVAL_MODES_PLAN.md | plan | historical; :13 contradicts SDK.md/POLICY.md on restart | mark historical + one-line correction, or delete |
| APPROVALS_PLAN.md | plan | historical with status note; part 3 open | merge the open part into POLICY.md §7, delete |
| UI_PLAN.md | plan for dialogs | historical; :11-12 "silence" contradicts APPROVALS_PLAN.md:4 and the code | fix status note, mark historical |
| FRONTEND_RESEARCH.md | research | historical | mark or delete |
| CHECKPOINT3_RESEARCH.md | research for install/load | historical; install not built | mark or delete |
| SYSCALLS_PLAN.md | plan | historical ("ratings", core.py) | delete; SDK.md/SDK_BUILTINS cover it |
| SDK_BUILTINS.md | proposal + decision record | historical (":9 nothing here is built yet") | keep the decision paragraph in FLOOR.md §3, delete the rest |

Missing: a docs index; a tests/README (what each file owns, how to run without the tour); a note on where a contributor runs the floor with a real person answering (main.py has none — AGENT_GUIDE:227).

## 6. Open design questions for the owner

1. Is the tour a test or a demo? Today it is both, and the "both" costs a third of every test run and brings wall-clock asserts into the unit suite.
2. Should tests be allowed to switch the policy off (`_check = lambda`) at all, or should syscall tests run under a policy with "yolo" chosen — which would also test that yolo really covers them?
3. One scripted person for all tests: what should it do when its answers run out — raise (Asker), say no (Person), stay silent (dialogs.Person)? The three behaviours exist because nobody decided.
4. Which docs are the contract? If SDK.md + LIMITS.md + POLICY.md + FLOOR.md are, the other 13 should say so in their first line, or go.
5. Should committed artefacts (TRANSCRIPT.md, 20 MB of .mp4) live in the repo at all?

## 7. Not checked

- Windows/macOS paths (the suite skips proc on nt; nothing else is conditional).
- Flakiness over many runs: I ran the suite twice (both green); the timing asserts in P5 are judged by reading, not by observed failures.
- docs/CHECKS_PLAN.md: untracked, created at 14:58 local during this audit by someone else on the box; not at HEAD, not read.
- The four .mp4 files.
- `~/research/` notes the docs cite (outside the repo).
