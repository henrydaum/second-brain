# Code audit — 2026-11-22

Four independent reviewers each took one area of the repository at commit
9be130c, read every file in it, ran the tests and small experiments, and
wrote a report. Their reports are in docs/audit/ (about 70 pages in all; each
finding cites file and line). This page is the summary, weighed by me, with
nothing softened. Ratings are 1–5.

| area | correct | design | readable | errors | tests | docs | security | speed |
|---|---|---|---|---|---|---|---|---|
| kernel housekeeping (paths, store, validator, registry, watcher, lifecycle, run) | 4 | 4 | 4 | 3 | 4 | 4 | 3 | 4 |
| boxes and the plugin package (boxes, handles, secondbrain/) | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 3 |
| policy and built-ins (policy, rules, commands, dialogs, dispatch, syscalls) | 4 | 3 | 4 | 4 | 4 | 3 | 4 | 4 |
| tests, docs, demos | 4 | 3 | 4 | 4 | 4 | 3 | — | 3 |

**The short version.** The kernel is correct in what it does: 805 tests and
the 442-check tour pass, and none of the four reviewers found a way to make
it do the wrong thing on purpose. The code is plain and well commented; the
one-call-path design, the FREE/ask/never model and the lifecycle's single
worker are the strong bones. The weaknesses are the ones a fast-growing
codebase gets: a few real bugs in corners (below), one central function
that grew by accretion, duplication between plugin and script handling and
between test files, an allow-list in the validator that is partly derived
from the running interpreter rather than written down, and documentation
where plans and history sit beside the truth without being marked.

## 1. Bugs found (fixed the same day unless marked)

| | where | what |
|---|---|---|
| must | floor/lifecycle.py | A damaged settings.json silently disabled hot reload: the watcher's sync swallowed the error. Now logged. |
| must | floor/boxes.py | A plugin running inside the app (inline) ignored its `timeout` for ordinary calls; only on_load/on_unload were limited. Now every inline call is. |
| must | floor/boxes.py | The "busy" refusal for a box with 64 requests waiting wasn't marked retryable, unlike the other two. Now it is. |
| must | secondbrain/manifest.py | A declaration like `name = {[]: 1}` crashed the manifest reader instead of giving a clear error. |
| must | docs/AGENT_GUIDE.md | The one runnable example for newcomers used `Floor(approver=...)`, renamed to `answerer` a day earlier, so it crashed; and its answerer treated the dialog as a question. Same stale word in LIFECYCLE.md and BOXES.md. |
| should | floor/boxes.py | A malformed message from a plugin process (e.g. bytes given as a number) killed the floor's reader thread silently; the box then neither died nor answered until timeouts. Now treated like any protocol error: the box is stopped with a reason. |
| should | floor/syscalls/config.py, floor/rules.py | `floor.approval_mode_from` was written by the floor but declared nowhere, so a plugin writing it was asked and then told "not found". Declared and protected. |
| should | docs/ | FLOOR.md named a "security" syscall that doesn't exist; POLICY.md claimed a @dialog plugin's own approval waits behind the dialog (it is refused at once); POLICY.md §7 listed as not done what is done. |
| should, open | floor/validator.py | Whether an attribute name counts as "reaching an impure module" is derived from the floor's own interpreter at run time; on this machine that makes `x = result.stat` untrusted. Should be a written table with a test. |
| should, open | floor/main.py | Signal handlers are installed after `floor.start()`, so Ctrl-C during a slow start skips the clean stop. |
| should, open | floor/handles.py | Plain handles are never released (only streams), and handles the floor itself holds never drop; the 1,000-per-owner limit is reachable with no way out. |

## 2. What is strong

- **One path.** Every SDK call, from any box, goes through `Dispatcher.dispatch` →
  rule → `Policy.check` → the act. Reviewers could answer "can X happen?"
  by reading one function.
- **The verdict model.** Three verdicts, argument-aware rules beside each
  built-in, and the "strictest answer wins" combination of modes. Small
  enough to hold in your head; the tests read as a specification of it.
- **Boxes.** One interface, two kinds, with parity tests; errors keep their
  kind and code across process boundaries; crash reports carry the exit code
  and the last lines of stderr; clocks stop while you are being asked.
- **Refusal tables.** The validator, the manifest reader and the command
  parser are pinned by long tables of inputs and the exact message a person
  would see; the command parser's tests include the cases where the Python
  lexer and /bin/sh disagree.
- **Messages.** Nearly every refusal says what to do instead
  ("use sdk.fs.write instead of >"), and the floor's notes in `plugins.list`
  say why a plugin isn't running.
- **Intention comments** throughout — reviewers called them excellent.

## 3. What needs work, ranked

1. **`Policy.check` grew by accretion** (floor/policy.py, ~75 lines): free/never,
   always-deny, chain lockdown, always-allow, person-only, modes' answers,
   the dialog, the four answers. Correct, tested, but a ladder; and
   `floor/syscalls/dialog.py` re-implements part of it by hand for
   `dialog.ask`. Worth one careful rewrite into named steps, with
   `dialog.ask` going through the same steps. policy.py also holds five
   things (chain, standing lists, question, policy, code verdict); the
   settings-backed parts could move out.
2. **Duplication.** Plugin and script manifests validate `timeout`/`memory_mb`
   and read literals in two copies; each declaration is kept in about five
   hand-maintained places; `_own_secrets` and `_protected` exist twice with
   different meanings; in the tests, `test_boxes.py` acts as a second
   conftest for seven files and the same fixtures (a dispatcher, a
   lifecycle, a scripted person, `wait_for`) are copied up to seven times with
   small differences; the tour's plugins are a third copy.
3. **The validator's allow-list** is coherent in intent but uneven at the
   edges: run-time-derived "reach" names (above); `mimetypes.init` is
   banned while the recommended `guess_type` calls it; `from threading
   import Lock` is trusted but `threading.Lock()` is not; a file-wide (not
   scoped) view of names; any string containing `__dict__` refuses a plugin.
   None of it is unsafe in the wrong direction, all of it will surprise
   plugin authors.
4. **Uneven argument checking in the built-ins.** net, proc, scripts and dialog
   check everything and say so; `fs.list(glob=3)` or
   `plugins.describe(["x"])` end in a generic error with a traceback.
5. **Tests: speed and what they pin.** The suite takes ~100 s, a third of it
   the tour run as three tests (re-proving what unit tests pin, with
   wall-clock assertions that could flake on a slow machine); per-test
   lifecycle start-up with several process boxes is the rest. Some tests
   reach into private attributes (`d._check`, `Watcher._previous`,
   `dialogs.native[0]`) or parse log lines for ordering. Untested: the
   watcher's 30-look hash check, log rotation, most size caps, and the
   chain-depth limit outside the tour.
6. **Docs.** SDK.md, POLICY.md, BOXES.md, LIMITS.md and the plugin guide are
   current and good. Nine of seventeen files are plans or research notes
   kept without a "historical" mark, three of which contradict the current
   docs (APPROVAL_MODES_PLAN says the mode resets at start; UI_PLAN says
   "silence" was built; SDK_BUILTINS is a stale plan that FLOOR.md points to
   as the list of what exists). A regenerated transcript and 20 MB of video
   are committed.
7. **Small things worth a sweep:** the 50 ms poll per call in flight; every
   answer JSON-encoded twice on each side; `store.write`'s truncate breaks
   its own "old or new, never half" promise on hard links; `plugins.list`
   reads settings.json twice per plugin; a stray `print` in a test; nine
   unused imports.

## 4. Questions the reviewers would put to you

1. Any plugin may switch the mode to lockdown, silently and for free. Intended?
2. The four "always allow" lists are global (a folder allowed for one plugin is
   allowed for all). Intended, or should they be per plugin like always_deny?
3. Is `dialog.ask` a fourth kind of verdict (it needs attendance and lockdown
   checks of its own) or should it be expressed as an ask?
4. Retire SDK_BUILTINS.md, SYSCALLS_PLAN.md and the other plans, or move them
   under docs/history/?
5. Should the tour stay in the test suite (30 s) or run on demand?
