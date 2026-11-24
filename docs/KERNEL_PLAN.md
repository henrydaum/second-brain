# Kernel plan — November 2026

> **Built, 2026-11-24.** Points 1–8, the safe cuts, the prose trim, and four of the moderate cuts (the pushed method table, the hard-link defences, `sdk.call("a.b")`, `main.py --check`) are in the working tree. The kernel went from 9,611 lines to **9,261**. What was built, against this plan:
>
> | part | planned | built |
> |---|---|---|
> | `sdk.threading` (timers now use the same path) | +103 | +100 |
> | Pull streams | −112 | −76 |
> | Scripts: value and print; `scripts.run_code` | +24 | +35 |
> | `lockdown = True`; the new order | −58 | −54 |
> | Small changes (5–8) | +31 | +39 |
> | Safe and moderate cuts | about −270 | −250 |
> | Prose trim | about −300 | −204 |
> | Fixes from the independent review | — | +60 |
>
> Three reviewers then read the whole change and ran experiments against it; their findings and the fixes are in `~/research/kernel-plan/REVIEW-*.md` and `DONE-*.md`. The text below is the plan as written and is kept as the record; where it and the code differ, the code and `docs/SDK.md` are right.

*A plan, not code. Four sub-agents researched it; each built its part in a scratch copy of the kernel to **measure** the line counts, and nothing in the repository was changed. Their reports, with file and line for every edit, are in `~/research/kernel-plan/` (the spike diffs for threading and streams are there too). Lines are kernel lines only — `floor/`, `secondbrain/`, `main.py`, counted with `wc -l`. The kernel is 9,611 today; the cap is 10,000.*

## The budget at a glance

| # | change | net lines | how known |
|---|---|---|---|
| 1 | `sdk.threading` | +103 | measured |
| 2 | Streams: a read runs the generator on the reader's own thread | −112 | −119 measured, +7 estimated |
| 3 | Scripts return what they print; `scripts.run_code` | +24 | measured |
| 4 | `lockdown = True`; "always allow" beats a lockdown | −58 | measured |
| 5 | Protect only the floor's own files in the data folder | +2 | measured |
| 6 | Feedback for a plugin-writing agent (validate) | +12 | 9 measured, 3 estimated |
| 7 | Settings: live `self.settings`, typed, "is the secret set", own folder | +17 | measured |
| 8 | `kinds.list` with a computed name; `posixpath.relpath` | 0 | measured |
| | **All the changes** | **−12 → about 9,600** | |
| 9 | Safe cuts (nothing anyone uses) | −138 | measured |
| 10 | Prose trim (docstrings that repeat the docs) | about −300 | by rule |
| | **With both** | **about 9,160** | |

So the changes pay for themselves, and the safe cuts leave about 840 lines of room. Optional extras and deeper cuts follow in their sections.

## 1. `sdk.threading` (+103)

**What we found on the way.** A plugin's own `Thread` drops the chain and the tags: its calls become "a plugin on its own". The agent runs parallel tool calls on plain threads, so when a helper's turn calls two tools at once, those calls lose the link to the `subagents` plugin that its lockdown rests on. The mechanism is measured; the agent case follows from it. That is a real hole, and this change closes it.

**The API: two calls, mirroring `Thread.start` and `Thread.join`.**

    id = sdk.threading.start("_poll", {"folder": "inbox"})   # self._poll(sdk, folder="inbox") on a floor thread
    values = sdk.threading.join(ids, timeout=None)           # the results in order; None if time ran out

- **The target is any method of the plugin's own class, by bare name, private ones included.** Every thread target in the bundled plugins today is a private helper; making them capability methods would turn them into public API.
- **A thread is one more call into the plugin's box, made by the floor** — what a timer's tick already is. So it works the same in a process and inline, and the floor can see it.
- **It runs on its starter's exact chain**: same root, links, tags and clocks. `sdk.caller` and `sdk.context` read the same in the thread as in the call that started it, and keep doing so after that call returns.
- **Results and failures:** `join` returns the values in order; the first failure is raised there with its code. A thread nobody joins has its failure logged.
- **Lifetime:** a plugin's threads are forgotten when it unloads. A process box's die with the process; an inline one ends at its next SDK call. Stopping a plugin does not wait for background threads.
- **Limit:** 32 per plugin. Not a setting.
- **The validator keeps its rule** (Thread is untrusted) and its message points at `sdk.threading`. A workspace plugin can then work in the background and stay trusted.

**Edits (measured):** new `floor/syscalls/threads.py` +99; `secondbrain/box.py` +7; `floor/boxes.py` +1; `floor/syscalls/__init__.py` +1; `secondbrain/manifest.py` −5 (the allowance for `Thread(args=(sdk,))`).

**Plugins:** agent, subagents and console drop `Thread` and `contextvars` (a few lines each; done in the spike, whole suite green with 8 new tests). **Later:** cancellation is about 15–20 lines on top of this (a flag on the chain that dispatch refuses), plus 20–40 to make waits already under way give up.

## 2. Streams (−112)

**What we found: LLM streaming does not stream today.** With the real router and the mock, forty words sent 20 ms apart reach the caller in one lump at 0.82 s. Through two relays, the first token is 2.1 s late. The cause is the design: a feeder thread runs each generator ahead of its reader, and a generator that makes SDK calls (a relay reading another stream) slips each call under the reader's still-open read, so that read returns only when the stream ends. Also measured: a generator ran all 200 of its steps before its reader saw item 0; the agent's `time.sleep(0)` still let it run ahead in 4 of 9 runs; a quiet stretch longer than the provider's timeout (300 s) fails the read, and for a process plugin **kills the provider** — a six-minute tool inside a turn would do it; a blocked generator never learns its reader left, which is why `follow()` sends a fake heartbeat every 30 s.

**The plan: drop the feeder thread.** A read runs the generator to its next `yield` on the reader's own call thread, and returns that one item. No thread, no queue, no "borrowing" the reader's chain — the generator's SDK calls are the reader's by construction. The state per stream falls from eleven fields to six.

With three small rules:
- **No time limit on a read.** The reader decides how long to wait. (`net.http` keeps its own.) The trade: a process plugin stuck inside a stream is no longer killed at 300 s; its reader must close.
- **`when_closed` becomes public** (`from secondbrain import when_closed`), so a body that waits can be woken when its reader leaves. The heartbeat goes.
- **Closing cascades:** closing a turn closes the model stream, the backend stream and the socket together; a stopped plugin's streams are closed so their `finally` runs.

**Measured on the spike:** tokens 0.5 ms apart over three inline hops (3.5 ms over three processes); the router streams word by word; whole suite 432 pass, 3 fail (two assert the old batches, one plugin race that the change exposes). **The cost:** no batching — about 4,700 items a second inline against 36,000 today. Ample for tokens and events; bulk data should be returned as a list.

**Edits:** `secondbrain/box.py` +52/−157; `floor/boxes.py` +1/−15; `floor/handles.py` +2/−3 then +4; `secondbrain/__init__.py` +1; `secondbrain/sdk.py` +3. **Plugins:** the agent loses `time.sleep(0)`; conversations loses the heartbeat; the console loses its wake-up trick.

*If you want the bug gone before the redesign:* one line in `box.py` fixes the lump and the run-ahead, and nothing else.

## 3. Scripts return what they print (+24)

You asked whether printing to the log has a practical use. For a script, no: whoever ran it wants the output. (A *plugin's* prints should keep going to the log; that is how its author debugs it.)

- `scripts.run` returns `{"value": ..., "printed": "..."}`, always. `secondbrain/box.py` +7/−1.
- `scripts.run_code(source, entry="main", **kwargs)` runs text under the same contract, through a temporary folder the floor makes and removes. `floor/syscalls/scripts.py` +18.
- No persistent session, as you said.

The code plugin then drops its print wrapper and stops writing into your scripts folder. About twenty call sites in tests read a script's value and change.

## 4. `lockdown = True` (−58, including the new order)

- The plugin attribute becomes `lockdown = True`. "Several modes in force, the strictest wins" collapses to "the person's mode, or lockdown if a plugin in the chain says so". `InForce`, `in_force`, and three helpers in `floor/policy.py` go, and so does the `approvals.in_force` call, which no plugin uses. `policy.py` +38/−79; small edits in five other files.
- **The new order:** free or never → your standing "always deny" → **your standing "always allow"** → a lockdown, a plugin's or your own → your mode → ask. Today a plugin's lockdown comes before "always allow"; that is what broke the checkpoint in helpers' turns. One difference stays between the two lockdowns: yours still lets through the questions only you may answer, so you can switch it off.
- Plugins' own approval modes (the `approval_mode` kind) are not touched by this.

## 5. The data folder and "always allow" (+2)

Your instinct is right. What needs protecting is the floor's own records: `settings.json` holds your standing answers and every secret in plain text, so "always allow cat" must never cover `cat settings.json`. Today the rule protects the *whole* data folder, which sweeps in the database and anything a plugin keeps there — that is why the git repository could not live there.

**Plan:** protect only the floor's own — the app's code, the `*.json` files in the data folder, `logs/`, `installed/`, `uninstall/`. Everything else in the data folder behaves like any folder outside the workspace: it asks, and you may always-allow it. `floor/rules.py` +6/−4. A per-plugin data folder (+15–20) is then unnecessary, and I would not build it.

## 6–8. The small ones (+29)

- **`plugins.validate` tells more** (+12): warns when a method's kind is defined by nobody (a typo); accepts `folder/plugin.py`; says "trusted" for a bundled plugin; declaration errors get line numbers; a module-level `timeout = ...` in a plugin file is refused with where to put it.
- **Settings** (+17): `self.settings` is kept current when a setting is written (+15) — the name stays, and nothing is stored that the manifest rules forbid; plugin settings are type-checked against their default, as the floor's are (0); an unset secret reads as empty, so `if not sdk.config.read("secret_key")` is the check (0); `sdk.paths.get("self")` is the plugin's own folder (+2).
- **`kinds.list` takes a computed name** (0): calling stays literal. **`posixpath.relpath` is allowed** (0).
- **Hook failures** are not the kernel's: the conversations plugin's `fire()` logs them and says nothing. One plugin line makes it tell the conversation.
- **Test speed** needs no kernel change: a temporary bundled tree holding links to just the plugins a test needs starts in 0.2–0.3 s instead of 2–3 s. A ten-line helper in the tests.

**Optional, not in the total:** `terminal.cancel` (+15) withdraws a waiting read when a question was answered elsewhere, ending "press Enter". Line editing is not cheap in the kernel; `rlwrap python main.py` gives it for nothing.

## 9–10. Cuts

The kernel is 69% code, 15% docstrings, 2% comments, 14% blank.

**Safe (−138, measured; nothing anyone uses is lost):** the migration for settings shapes from the first two days (−40); dead code — seven things set or defined and never read (−31); one reader for plugin and script limits (−16); one helper for the five copies of "pause the clocks" (−14); four duplicated helpers (−34); one double-built request (−3). Seven tests go with them, each a test of a removed thing.

**Prose (about −300):** module docstrings capped at 12 lines and others at 8, leaving alone the syscall docstrings (plugins read them through `info.describe`) and `plugin.py` (the authoring reference). The long ones repeat POLICY.md and BOXES.md.

**Moderate — features no bundled plugin uses; each is your call:**

| cut | lines | what is lost | my view |
|---|---|---|---|
| The method table pushed to every box on every load (`sdk.available()`) | −61 | nothing bundled calls it; `sdk.info.list()` answers live | cut |
| `ls` and `cat` as special cases in the command parser | −56 | rare flag mixes of `ls` ask once | cut |
| `scripts.list` | −34 | `fs.list` on the scripts folder does it | cut |
| `app.restart` | −21 | nothing calls it | cut |
| Hard-link defences | −19 | protection against malice only | cut |
| `autoload`, `subprocess` attributes | −17 | no plugin sets either | cut |
| `sdk.call("a.b")` | −9 | `sdk.a.b()` is the same call | cut |
| `main.py --check` | −43 | the dry-run listing | keep if you use it |
| `proc.start` / `status` / `stop` | −125 | background programs, such as a dev server | keep — an agent will want it, and it needs a tool |
| Rename tracking for installs | −39 | a renamed plugin's settings reset | keep — you asked for it |

The ones I would cut come to **−217**.

**Deep — each rethinks something:**

| cut | lines | what is lost |
|---|---|---|
| The validator as an honest-mistake linter | about −270 | the guards against deliberate escapes (names reached through other modules, frame tricks, string annotations). Its own header calls it "a linter for honest code written in a hurry", and every non-bundled plugin runs in its own process whatever it says. |
| JSON Schema and `Args:` parsing move to the agent plugin | −102 | nothing; only the agent and the info tool read them |
| Plugins offering approval modes | −110 | a future "auto" mode where a plugin answers approvals; no bundled plugin offers one |
| `net.http` stops undoing gzip | −35 | bigger transfers |
| Windows branches | about −30 | Windows |

## Other things the research turned up

1. **Nobody can approve an untrusted plugin's load.** A workspace plugin that imports, say, matplotlib waits as "needs your approval" for ever: only `plugins.load` on your chain can ask, and no bundled plugin calls it. Verified by running. The fix is a console command — plugin work.
2. `plugins.describe` re-reads every plugin on each call (over a second). +1 line to use the last scan.
3. `timers.every` could run ticks through the same own-method path as threads (−7), and a tick would no longer have to be a public capability.
4. A plugin being stopped is told only *after* the floor has waited out its calls in flight, so a plugin with a long call (the console) takes the full five seconds to stop.
5. Every inline call with a timeout starts a thread to watch it; a cheaper watchdog could roughly triple inline call speed.
6. `fs` still lists two record files that no longer exist and misses `installed.json`, which is write-protected but readable.

## Order of work

1. **Streams** — it fixes a bug in the product's main path and frees lines.
2. **`sdk.threading`**, then convert agent, subagents and console.
3. **`lockdown = True`** and the new order; then un-skip the checkpoint for helpers.
4. **Scripts**, then simplify the code plugin.
5. The small ones, the data-folder rule, the safe cuts and the prose trim.
6. Whatever you choose from the moderate and deep cuts.

Each step lands with its tests, on the tenets in `tests/README.md`, and is reviewed before the next.

## Decisions I need

1. **Streams:** the pull design, and no time limit on a read?
2. **`sdk.threading.start` / `join`** with own methods by bare name — is that the API you had in mind?
3. **`scripts.run` always returns `{"value", "printed"}`** — a change of shape for every caller. Yes?
4. **The data folder:** protect only the floor's own files?
5. **Cuts:** safe and prose — yes? Which of the moderate and deep ones?
