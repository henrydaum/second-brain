# Retrospective: where Project Sinnoh stands against the spec

Researcher: a sub-agent · repo /home/model/second-brain @ a956797 (clean) · 2026-11-22.
What I ran: the full test suite, the tour, and one small experiment of my own (/tmp/retro/retro-state/exp.py, using a throwaway data folder). Everything else comes from reading the spec PDF, docs/*.md and the code. Where a point is my inference rather than something I ran, I say so.

## 1. Spec checkpoints

| # | Spec wording (short) | Status | Evidence |
|---|---|---|---|
| prep | folder layout, **SQL database**, git | **partly** | Layout and git are done (FLOOR.md §7). There is no SQL database: store.py:3 says "The floor keeps no database (the 'db' capability is a plugin)" and keeps JSON files instead. A `floor/__pycache__/database.cpython-312.pyc` is left over from a database.py that was removed. |
| 1 | Base class: name, **pip installs**, requires, provides; blank SDK; main.py | **done** | secondbrain/plugin.py and manifest.py. The manifest is read by parsing the file, not importing it (FLOOR.md §2, with 7 rules). sdk.py is blank: every call goes out through one transport. main.py is 78 lines, with `--check`. `pip` is declared and its format checked (manifest.py:191-194), but nothing acts on it (see CP3). |
| 2 | Subprocess with SDK injected; policy intercepts by danger; approval "wired in at least on a basic level" | **done, and well beyond the brief** | floor/boxes.py and secondbrain/box.py run `python -I` and talk JSON lines over pipes. dispatch.py is the one call path; policy.py has FREE/ask/never, standing answers and approval modes; dialogs.py handles questions to the person. demos/checkpoint2.py. Commit ed64e2b "Checkpoint 2 done". |
| 3 | Install: fake plugins depending on each other load in order; **pip deps installed**; watcher → loader; **install recorded in SQL** | **partly (about half)** | Done: the watcher (watcher.py, 135 lines), dependency-ordered loading (lifecycle.py; the "one settle rule" in LIFECYCLE.md) and demos/checkpoint3.py. **Not done: pip install and the install record.** store.py:9 reads "plugins.json (checkpoints 3–4) … install records", but that file does not exist. LIFECYCLE.md:3 says "Installation — pip packages, the store, the install record — is not here; … a later and separate system". I tested it: a plugin with `pip=["…"]` that imports the package is not installed; it sits PENDING with "needs your approval … can't see inside", and if approved it would fail at import. |
| 4 | Uninstall cleanly **from the install record** ("no trace"; e.g. remove config settings); plugin disposer; dependents unload; safe shutdown | **partly** | Done: unloading. Dependents unload first, deletion disposes the plugin, and shutdown unloads everything dependents-first (demos/checkpoint4.py; commit 916137b "Plugin lifecycle completed"). **Not done: uninstall from a record.** I tested it: after `keeper.py` is deleted, `settings.json` still holds `{"keeper.color": "blue"}`. This is exactly the spec's example of a trace that should have been removed. |
| 5 | A capability declared → SDK updated; dependents reload on edit; deletion removes capability | **done** | The demos named "checkpoint3/4" actually show this. Edits reload and deletions dispose (LIFECYCLE.md). `sdk.available()` changes as plugins come and go. The tour §"lifecycle" checks it. |
| 6 | Conversation state machine (DAG) + agent loop **as plugins**; done when a conversation persists in SQL | **not started** | bundled/plugins/ holds only .gitkeep. There is no db plugin. |
| 7 | REPL plugin + mock LLM plugin; the LLM creates a plugin via a tool; a dangerous tool needs approval in the REPL | **not started, and blocked by a contract question** | See §3 item 1. |

**Numbering drift:** the repo's demos "checkpoint3" and "checkpoint4" are the spec's CP5 and half of CP4. The spec's CP3 and CP4, which are the install record and uninstall, were put off by decision (KERNEL_REVIEW "Not built, by decision": "Henry: a separate system, later"). That was Henry's own call, but from the outside it reads as "CP3–5 done" when the record/pip/uninstall half is not.

## 2. What works well

1. **One call path.** Every SDK call from any box goes dispatch → rule → `Policy.check` → act (AUDIT.md §2). The four audit reviewers could answer "can X happen?" by reading one function.
2. **It is tested, and it passes.** The suite gave **891 passed in 118 s** (my run). The tour gave **472 checks, 0 failed** in 36 s (my run; transcript /tmp/retro/retro-state/tour.md).
3. **Static manifest.** The floor never imports plugin code to learn about it. It derives provides, grants and file hashes by parsing (FLOOR.md §2). Refusals name the file and line.
4. **The lifecycle is simple.** One worker thread, Cordis states, and one rule: "a plugin runs only while every capability it requires is provided by an ACTIVE plugin" (LIFECYCLE.md). Edits, deletions, crashes and shutdown are all handled by that rule.
5. **Boxes are sturdy.** Process boxes and inline boxes share one interface, with parity tests. Error codes survive the process boundary. Timeouts pause while the person is being asked. A runaway box is killed (BOXES.md; AUDIT ratings 4/4/4/4).
6. **Error messages teach.** Refusals say what to write instead: "use sdk.fs.write instead of >", and `input` gives "an argument or a setting (a plugin can't read the terminal)" (validator.py:145).
7. **Pure stdlib, small.** The floor plus the plugin package come to about 8k lines with no third-party dependencies, against the old app's 40k-line kernel.
8. **Audit discipline.** Bugs the audit found were fixed the same day. `Policy.check` has since been split into named steps (policy.py:410-527: `_lockdown`, `_modes_decide`, `_ask_person`, `_record`, `_answer`). The "never offer always-allow for shells/interpreters" item is done (rules.py:139-140). Plan documents now carry a *Historical* banner.

## 3. Unfinished or rough (ranked by how much a plugin author or the next checkpoint will feel it)

1. **A REPL cannot be a plugin under today's contract.** The validator refuses `input()` (validator.py:145). A process box's stdin is /dev/null and its stdout is redirected (secondbrain/box.py:337-338). There is no terminal syscall. The docs disagree with each other: FLOOR.md:5 and the spec say the REPL is a plugin, while UI_PLAN.md §5 (historical) says "the REPL will be floor code". This has to be settled *before* CP7, and probably before CP6, because it decides how any frontend gets user input into the agent loop.
2. **There is no event, subscription or push mechanism.** Plugins can only *call* each other. FLOOR.md:146 mentions "listeners, timers" being undone on unload, but there is no listener or event API in floor/ or secondbrain/ (a grep for subscribe/emit/listener found nothing). An agent loop that streams to several frontends, a Timekeeper, or a "conversation changed" signal will need one. The spec names the old event bus as "overburdened", so this is a contract-level decision to take now, not an add-on later.
3. **pip is a declared field that nothing honours** (see CP3 above; the template says "installed before loading", templates/plugin.py:16). A day-one author who writes `pip=["requests"]` gets an approval prompt, then an ImportError.
4. **There is no install record and no uninstall.** Settings outlive their plugin (my experiment above). The spec also wants the record in **SQL**, while the floor's design says "no database". Henry should confirm that this substitution is intended, or say where the record lives if the db is a plugin that loads *after* the floor needs it.
5. **Standing answers are keyed by method name and are global.** POLICY.md §4: "allowing `calculator.add` once means no plugin is asked about it again." *Inference, not tested:* a later plugin that provides the same capability name would inherit the person's earlier "always allow". AUDIT.md §4 Q2 raises the global scope, and it is still unanswered in the docs.
6. **Audit items still open.** I checked each in the code:
   - Signal handlers are installed after `floor.start()` (main.py:57-62).
   - Plain handles are never released: handles.py only has `drop(box)` (line 105), and the 1,000-per-owner limit can be hit with no way out.
   - The validator's "reach" names are still derived from the running interpreter (validator.py:300-319).
   - `_protected` is defined twice (fs.py:293, rules.py:66), and so is `_own_secrets` (net.py:178, rules.py:119).
   - Manifest-reading code is duplicated between plugins and scripts.
   - The tour runs inside the suite (about 30 s of the 118 s).
   - The five questions in AUDIT.md §4 are not answered anywhere I found.
7. **Things a CP6/CP7 plugin author will hit:**
   - `sqlite3` and `threading` (beyond Lock/Event/…) make a plugin "untrusted", so it needs approval (SDK.md:521-565). A db plugin and any background loop will trigger this unless bundled.
   - No async (SDK.md:540).
   - `sdk` cannot be stored and there is no `self.sdk` (FLOOR.md §2 rule 6), so threads must be handed `sdk`.
   - KERNEL_REVIEW notes that code needing approval stays PENDING at startup because `main.py` has no answerer. So today `python main.py` refuses every ask, and there is nobody to ask until a frontend exists.
8. **Things the docs call "later":**
   - a /permissions command to list and revoke standing answers (POLICY.md:131, §7);
   - broader answer scopes (POLICY.md:113);
   - a plugin monitor and auto-restart (POLICY.md §7);
   - two providers of one capability are decided by name order (KERNEL_REVIEW, lifecycle);
   - no run on Windows or macOS yet (KERNEL_REVIEW suggestion 4);
   - `hooks` recorded but unused.
9. **Repo hygiene:**
   - About 21 MB of .mp4 is committed (demos/tour.mp4 is 20 MB), plus a 96 KB regenerated TRANSCRIPT.md.
   - A stale `database.cpython-312.pyc` and `core.cpython-312.pyc` sit in floor/__pycache__. They are git-ignored, but confusing.
   - CHECKS_PLAN/POLICY_DECORATOR_PLAN/TOUR_PLAN are plans without the standard Historical banner. CHECKS_PLAN has its own "Superseded" banner. POLICY_DECORATOR_PLAN and TOUR_PLAN have no banner.
10. **The spec's other core systems have no design yet:** subagent conversations, the Timekeeper, the system prompt / prompt caching, skills, and workspace version control. The spec expects these to become plugins. Nothing in docs/ sketches them against the current contract.

## 4. Built but not asked for

- **Approval modes** (lockdown/ask/yolo/plugin-provided, strictest wins), **`@policy`** (a plugin's own rule, tighten-only), **`@approval_mode`**, **`@dialog`** broadcast answerers, and **argument-aware rules**, including a shell command parser (commands.py, ported from the old app). The spec only asked for approval "on a basic level" at CP2. This is the largest extra. It is justified by the spec's "auto permission mode / Jev-type models", but it is where most of the last 4 commits went (34c9650…a956797: +4.4k/−1.3k lines), and it is contract surface that plugins will have to keep supporting. **This is mild scope creep in a sensitive place:** every decorator added now is one Henry will have to keep.
- **Handles and streams** for live objects and generators across the box wall. These are needed for an agent loop that streams, so this is fine.
- **Secrets** with handle substitution in `net.http`. A good idea, and the old app had secrets, so it is fine.
- **A 472-check narrated tour, videos, and a four-reviewer audit.** Useful as proof, but expensive to keep up to date. The tour duplicates unit tests (AUDIT §3.5).
- **The static validator** (about 660+ lines, the largest file). The spec asks for a sandbox; the allow-list is the price of doing that without OS isolation. AUDIT §3.3 lists the surprises it gives authors.

## 5. Numbers (my counts at a956797, `wc -l` including blanks and comments)

| package | files | lines |
|---|---|---|
| floor/ (kernel, excluding syscalls) | 17 | 4,157 |
| floor/syscalls/ | 13 | 2,099 |
| secondbrain/ (what plugins import) | 7 | 1,737 |
| main.py | 1 | 78 |
| **runtime total** | | **≈ 8,070** |
| tests/ | 25 | 6,702 |
| demos/tour/ (py) | 6 | 1,846 |
| docs/*.md + docs/audit/*.md | 20 + 4 | 3,915 + 450 |
| bundled/plugins | 0 plugins | — |

- **Tests:** 891 passed in 117.98 s.
- **Tour:** 472 checks, 0 failed, 36 s.
- **History:** 14 commits. The first 10 built CP1, CP2 and the lifecycle. The last 4 (on 2026-11-22) were policy and approval changes.
- **Untested** (AUDIT §3.5, KERNEL_REVIEW): Windows and macOS, real pip packages, long soak runs, many plugins at once.
