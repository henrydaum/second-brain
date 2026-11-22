# Audit: security policy and built-in SDK (floor/policy.py, rules.py, commands.py, dialogs.py, dispatch.py, floor/syscalls/*)

Repo /home/model/second-brain at 9be130c. Nothing in the repo was changed; scratch files in /tmp/audit/.
Everything below marked "ran" was executed; "read" is from reading the code.

## 1. Scope

| file | lines | | file | lines |
|---|---|---|---|---|
| floor/policy.py | 439 | | floor/syscalls/fs.py | 408 |
| floor/commands.py | 374 | | floor/syscalls/net.py | 358 |
| floor/dispatch.py | 262 | | floor/syscalls/proc.py | 292 |
| floor/rules.py | 236 | | floor/syscalls/scripts.py | 193 |
| floor/dialogs.py | 196 | | floor/syscalls/config.py | 147 |
| floor/syscalls/__init__.py | 98 | | floor/syscalls/dialog.py | 103 |
| floor/syscalls/plugins.py | 98 | | floor/syscalls/info.py | 73 |
| floor/syscalls/approvals.py | 69 | | floor/syscalls/log.py | 42 |
| floor/syscalls/paths.py | 31 | | floor/syscalls/app.py | 28 |

Code: 3,447 lines. Tests for the area: 3,025 lines in 11 files (test_modes_in_force 488, test_commands 367, test_syscall_net 336, test_scripts 318, test_dialogs 311, test_syscall_proc 257, test_syscalls 264, test_syscall_fs 233, test_policy 230, test_approval_modes 213, test_info_docs 8).
Ran: all 363 tests pass in 48 s. Ran pyflakes (installed to /tmp/audit/pf, not the venv): 5 findings, listed below. No ruff in the venv.
Longest functions (ran an AST count): Policy.check 74 lines, Net.http 73, Fs.search 66, commands._sh_segments 46, Scripts.run 35, Question.data 33, commands.command_prefix 33.

## 2. Ratings (1–5)

- **Correctness: 4.** The policy does what POLICY.md says in every combination I tried (mode × chain minimum × always lists × person-only); what I found wrong is at the edges (a question asked for a setting that then can't be written; unvalidated arguments that end as a generic `error`).
- **Design / structure: 3.** The shape (verdict → rule beside the syscall → one check → dialog) is right and small, but policy.py carries five concerns, the dialog syscall re-decides lockdown and always-deny on its own, and the same idea is written twice in several places (`_own_secrets`, `_protected`, "capability from call", the NOT_ALWAYS_ALLOWED test).
- **Readability: 4.** The module docstrings and intention comments are the best I have seen in a codebase this size; `Policy.check` is the one place that has grown by accretion and reads as a list of exceptions.
- **Error handling: 4.** Messages say what and what to do instead; codes are consistent, with three leaks into a generic `error` and one `invalid` vs `invalid_argument` split.
- **Tests: 4.** They pin behaviour, not implementation, and cover the combinations well; missing are the clocks-pause promise, `too_deep`, the allow→deny swap, two dialogs at once.
- **Docs: 3.** POLICY.md is accurate in the main but wrong in one paragraph; FLOOR.md names a syscall that doesn't exist; SDK_BUILTINS.md is a stale plan that two places point at as "what's here".
- **Security (for "stupid bots, not malicious ones"): 4.** The always-deny, chain lockdown, person-only and protected-files rules hold under every path I tried, including symlinks; the known holes are accepted ones (any plugin may lock down the app for free; @dialog plugins are trusted).
- **Performance: 4.** Ran: store.read is ~35 µs; a judged call does 3 reads in Policy.check plus 1 in the rule. Nothing to fix.

## 3. Strengths

- **One door, one question.** dispatch.py:160-186 is the only path; the rule runs on the bound, defaulted arguments (`_named`, dispatch.py:252) so "what the rule judged is what runs". rules.py:49-59 resolves symlinks before judging; test_policy.py:108-109 pins it.
- **The verdict model is tiny and honest.** policy.py:83-109: FREE/Ask/Never and `strictest`. A rule is a plain function; a syscall names its rules in two lines (fs.py:41-42).
- **commands.py is exemplary.** It says what it cannot know and abstains (commands.py:17-19, 70-89, 193-210); every doubtful lexer case is refused up front and each is pinned by a test (test_commands.py:59-82). `command_prefix` both stores and matches names so they can't drift (commands.py:146-149).
- **Messages explain.** E.g. proc.py:70-74 distinguishes "finished but something it started kept the pipe open" from "did not finish"; fs.py:351-353 adds "relative paths are in the workspace: <path>".
- **The tests read as a specification**: test_modes_in_force.py:258-288 walks the ask/yolo/picky × careful table from POLICY.md §6 step by step; test_commands.py:5 states the asymmetry ("a wrong ask gets noticed, a wrong free does not") and tests accordingly.
- **The person's own lockdown still lets them out** (policy.py:361-367, test_modes_in_force.py:149-153) — a detail that is easy to get wrong and is both coded and pinned.

## 4. Problems, ranked

### Should fix

1. **policy.py:335-408 — `Policy.check` is a 74-line ladder of special cases.** Free/Never, always-deny, modes, lockdown-with-two-exceptions, always-allow, four option-building branches, mode answers, attendance, clocks, four answer branches. Readers must hold `subject`, `allowed`, `verdict.person`, `m.by_chain` in their head at once. Smallest fix: split into three named steps — `_standing_answer(subject, verdict) -> allow|deny|None`, `_options(...)`, `_ask_person(question)` — and keep `check` as the eight-line ordering the docstring (340-344) already describes. Also: 381-384 scans `answers` twice for the same refuser (`any(mode for mode, answer ...)` tests a string's truthiness); 358-360 loops over all modes to find lockdowns with `continue`.

2. **policy.py:378-379 — `Question` is built with 12 positional arguments.** `Question(who, call, verdict.title, verdict.detail, dict(args or {}), chain, tuple(options), verdict.person, verdict.always, dict(caller or {}), summary, subject)`: reordering or inserting a field in the dataclass (policy.py:198-210) silently swaps values (e.g. `mode` and `subject` are both defaulted). Use keywords.

3. **syscalls/dialog.py:91-103 — a second, hand-written policy.** `_ask` re-decides lockdown (loop over `in_force`), always-deny (`always("always_deny", ...)`) and attendance (`chain.attended`, `can_answer`) — the same three decisions as policy.py:352, 358-367, 387. Its lockdown message and code are built separately (95-96). When the ordering in `check` changes, this must change by hand. Smallest fix: give Policy one method `may_ask(chain, who, title)` that these three rules share, and call it from both.

4. **Duplicated logic under the same name.**
   - `_own_secrets`: rules.py:108-116 (returns `Never`) and net.py:170-177 (raises `Denied("never")`) — same regex, same chain test, two places to keep aligned.
   - `_protected`: rules.py:62-66 ("the app's code and the data folder") and fs.py:256-276 ("the floor's record files, by inode") mean different things; rules.py:180 and commands.py:363 call both by the same name (`_protected(target) or fs._protected(target)`). Rename one (`_second_brains_own` vs `_floor_record`).
   - "capability from call": `call.partition(".")[0] if " " not in call else ""` at policy.py:235 and :350 — the "a space means running code" convention lives in two expressions. One helper.
   - `capability not in NOT_ALWAYS_ALLOWED` is tested three times in one function (policy.py:357, 373, 402).

5. **Two ways to read the chosen mode.** `Policy.mode` (policy.py:288-293, raw setting) and `Policy.chosen()` (301-311, the effective one). `mode` is used only by rules.py:223 and one test; `chosen` everywhere else. The default "ask" is spelled in three places (policy.py:292, 305; config.py:35). Smallest fix: drop `mode`, have `switches_mode` use `chosen()` (behaviour is the same: only "lockdown" matters there, and a plugin's mode is never "lockdown").

6. **The settings keys have one writer but not one declaration.** `floor.approval_mode_from` (policy.py:57) is written by `Policy.choose` but declared nowhere: config.FLOOR_SETTINGS (config.py:31-39) lists the other nine. Ran: a plugin writing `config.write("floor.approval_mode_from", ...)` is first *asked the person* ("Change another plugin's setting: floor.approval_mode_from", rules.py:201) and then fails `not_found` (config.py:65) — a question asked for nothing. Smallest fix: in `writes_setting`, refuse `Never` for any undeclared floor key, or add MODE_FROM to the Never list at rules.py:194. LIMITS.md:72 says "Nine … all the floor's own" — it is ten keys on disk.

7. **Argument validation is uneven across syscalls** (ran each):
   - `fs.list(glob=3)`, `fs.search(glob=3)` → `Failed('error')` "AttributeError: 'int' object has no attribute 'replace'" with a traceback in the log (fs.py:107-108, 137-138, 378).
   - `plugins.describe(["x"])` → `Failed('error')` "unhashable type" (plugins.py:41). `plugins.load/unload/reload(name)` likewise pass `name` straight to `life.get`.
   - By contrast net.http (net.py:79-107), proc (proc.py:54, 108, 148-167), scripts (48-50, 84-91), dialog (61-81) and info/paths check every argument with an explanatory `invalid_argument`. Smallest fix: `_text(value, name)` helper in syscalls/__init__.py beside `resolve_path`, used by fs.list/search (glob, sort) and plugins.* (name).
   - Booleans are coerced silently: `fs.list(recursive="yes")`, `fs.mkdir(exist_ok="no")` (→ True), `fs.temp(directory="x")`; scripts.run checks `wait` strictly (scripts.py:48). Pick one convention.

8. **Error-code naming.** scripts.py:193, boxes.py:461/478, lifecycle.py:195 use `"invalid"`; every syscall uses `"invalid_argument"`. AGENT_GUIDE.md:258-260 lists the Denied codes without `lockdown` (SDK.md:518-521 has it).

9. **Docs that disagree with the code.**
   - POLICY.md:191-193: "a @dialog plugin … such a request would wait behind the very dialog it is answering, until that times out." Ran (/tmp/audit/exp2.py): the @dialog method runs on `Chain("floor")` (dialogs.py:175), so a syscall needing approval from inside it is refused `unattended` in 10 ms. The code is the better behaviour; the paragraph is stale.
   - FLOOR.md:110 lists a `security` syscall; there is none (syscalls/__init__.py:98), and `info`, `approvals`, `dialog` are missing from that list.
   - SDK_BUILTINS.md is a plan, not a description: it has `env.read`, `db.*` (don't exist), says scripts.collect/stop were "dropped for now" (they exist, scripts.py:73, 102), and says config.write of the lists "always asks" (code: Never, rules.py:193). syscalls/__init__.py:13-14 and FLOOR.md:112 point at it as "the list of what's here and why".
   - POLICY.md:132 says a floor-chain question "waits instead"; policy.py:40-42 and the code say it is refused. (Lifecycle may re-ask later — outside my area — but the sentence reads as if the call blocks.)
   - approvals.py:5-6: "choosing one is not [free]: tightening is free" contradicts itself in one sentence.

10. **Missing tests** (in my area):
   - Nothing pins that a pending question pauses the caller's clock (policy.py:390-396, dialogs.py:130-138, dispatch.py:111-120 — three places pause, `_Call.pause` is counted). A process-box plugin with `timeout = 1` asking a question answered after 2 s would pin it.
   - `too_deep` (dispatch.py:161-162, 181-182) has no test; the two checks use `>` and `>=` and a reader can't tell which fires when.
   - `remember_always` dropping the opposite entry (policy.py:160-180) — no test answers "always" then "never" for the same plugin and capability.
   - Two dialogs raised at once (the `_lock` at dialogs.py:109, 134): nothing pins that the second waits, or that its timeout starts after it gets the lock.
   - always_allow with a chain minimum of "ask" (policy.py:368-369 claims "outranks every other mode"; only the person's lockdown and a plugin mode are tested, test_modes_in_force.py:324-334).
   - `Question.data()` shortening of long args (policy.py:237, 255-257) — untested.

### Nits

11. policy.py:144 `_lists_lock` wraps `store.update`, which already holds `store._lock` (an RLock, store.py:22, 72-77). Redundant lock; delete it.
12. policy.py:437 f-string without placeholders (pyflakes). plugins.py:9 `from floor import rules` unused. test_policy.py:2, :10 and test_syscalls.py:13 unused imports.
13. rules.py:151 `command_prefix = commands.command_prefix` exists only for test_policy.py:143-144 (test_commands imports it from commands). proc.py:129 `_stop_all = _close` exists only for test_syscall_proc.py:27, 180. Aliases kept for tests are dead code in disguise.
14. policy.py:410-416 `_answer` returns `(mode, answer)` so the caller can zip them back; returning the answer and zipping at the call site (381) is plainer.
15. Ran: `approvals.set_mode("yolo")` while already in yolo asks the person "Switch the approval mode to yolo" (rules.py:229-231); the no-change shortcut exists only for "ask" (224).
16. Ran: `Policy.check` accepts the answer "always" when the question offered no such option (person-only or opaque-code questions) and treats it as "once" (policy.py:400-408). Through the Dispatcher `Dialog.fits` (dialogs.py:89-90) filters it, so only a raw approver (the tests' `Asker`) can hit it — but `check` should not rely on the caller for that.
17. dispatch.py:98 builds the dialog body as `describe()` minus its last line — coupling to the line layout of `Question.describe` (policy.py:246-252). Give `describe` a `buttons=False` flag or a separate `summary()`.
18. dialogs.py:117, dispatch.py:137, approvals.py:41 iterate `dispatcher.offering` (a set mutated under `dispatcher._lock`) without the lock; `list(set)` can raise "set changed size during iteration" if a plugin is provided at that instant. Rare, but it is the kind of thing that bites once.
19. dialogs.py:121 `can_answer(chain)` ignores `chain`. Chain is also a dependency leak: policy.Chain carries `clocks` (policy.py:121), a box concept the policy only pauses.
20. syscalls/__init__.py:98 `NAMES` hard-codes what `names(standard())` computes; test_syscalls.py:35 pins them equal, which is the tell that there are two sources.
21. syscalls/__init__.py:84-88 `methods()` exposes every public callable on a syscall class as an SDK method. Today nothing accidental is exposed; a future helper named without an underscore becomes a syscall with the class's default rule.
22. net.py:170 and rules.py:108 scan `repr(args)` for secret handles — correct but it means a handle inside a byte string or a nested object's repr is judged by repr formatting; a comment saying "repr on purpose, so nested dicts and lists are covered" would stop the next reader from "fixing" it.
23. Three representations of the asker reach `Policy.check`: `who` ("workspace:cleaner"), `chain.links[-1]` (plugin name), and `caller` (facts dict). `who` is derivable from the others (dispatch.py:231 passes `caller.key`).

## 5. Open design questions for the owner

1. Should `floor/policy.py` be one module? It holds the verdict types, `Chain`, the settings-backed standing lists, `Question`, the mode machinery (`choose/chosen/in_force`) and `code()`. A split into `policy.py` (verdicts, Question, Policy.check) and `standing.py` (the lists and tables, the chosen mode — everything that touches settings.json) would make "who writes the floor's settings" one file.
2. `dialog.ask` is "free but refused under lockdown and always-deny": is that a fourth verdict kind (an Ask that yolo and plugin modes cannot answer), or should it stay a special case? Right now it is the latter and written by hand (problem 3).
3. Any plugin may switch the app to lockdown for free (rules.py:224, POLICY.md:152). Intended as "tightening is harmless"; but a buggy bundled plugin can silently make every other plugin's requests fail with `lockdown` until the person notices. Is a log line enough, or should a plugin-initiated lockdown be shown to the person once?
4. The "always" answer for fs/net/proc adds to lists that apply to **every** plugin (POLICY.md:112); the per-plugin tables apply only to the other capabilities. Is "always allow this folder for this plugin" wanted, or is "for everyone" the intended simplicity?
5. Should SDK_BUILTINS.md be retired or rewritten? Two places call it the list of what exists.

## 6. Not checked

- Windows paths in commands.py/proc.py (`WINDOWS` branches) — only the monkeypatched test ran.
- The dialog/approval flow against a real front end; only native callables and @dialog plugins from the tests.
- Clock pausing end to end (no test exists; I did not write a timing experiment).
- Lifecycle's handling of `unattended` at boot (outside my area) — relevant to POLICY.md:132.
- Whether anything outside my files depends on `Policy.mode`, `rules.command_prefix` or `Proc._stop_all` (grep says only the tests listed).
