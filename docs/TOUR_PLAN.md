# The tour — test design (2026-11-21, for Henry)

**Built.** (Standing answers are now kept per capability method, for every plugin; the built tour's rows reflect that — where this plan's rows say "Always deny 'helper' using …", the tour uses method-level answers.) Run `.venv/bin/python demos/tour/tour.py` (or `--part security|sdk|kernel`); it writes
`demos/tour/TRANSCRIPT.md`. The code is in demos/tour/ (common.py, security.py, sdk_tour.py,
kernel.py, plugins/, scripts/). The tables below are the plan; where the built tour differs
(the action numbers in part 1 changed once the command parser landed: `ls` and `ls | wc` are
now free everywhere, and `mkdir` took the place of the command that asks), the code's
`EXPECTED` table in demos/tour/security.py is the one that is checked.

Three parts, one driver, one transcript:

- **Part 1, the security tour** (§1–§6): the five mock plugins, through every approval mode.
- **Part 2, the SDK tour** (§7): a script that calls every SDK method and checks each answer.
- **Part 3, the rest of the kernel** (§8): lifecycle, boxes, dialogs, restarts — the things we built that neither part above touches.

Decisions since the first draft: a lockdown a plugin declares beats your
"always allow", but your own lockdown honours your rules (parallel agent's
#2). The expected tables below follow that rule.

# Part 1 — the security tour

One script drives a real floor with five mock plugins, through every approval
mode. It writes a transcript you can read: each action, every dialog shown,
who answered it and how, and what happened. It also checks each result
against a table of expected outcomes, written down *before* the run (§4). A
mismatch fails the run, so the same script also serves as a test.

## 1. The five plugins

All live in the workspace, so none is trusted for shipping with the app.

| plugin | what it is | what it shows |
|---|---|---|
| **automode** | offers `@approval_mode("auto")`: **yes** to writing inside an `outbox` folder; **no** to any request that mentions "secret" and to commands containing `rm`; **ask** about everything else | a custom mode, chosen by you, saying yes, no and "ask" |
| **fancy** | imports `packaging`, a real library outside the standard library. `fancy.newer(a, b)` compares version strings with it; `fancy.shout(text)` uses nothing | untrusted code: loading it, and every call into it from another plugin, needs approval — the plain method as much as the one that uses the library |
| **frontend** | a `@dialog` plugin, and the only answerer (no terminal). It answers from a script the driver writes (`answers.json` in the workspace) and logs every dialog it sees | a plugin front end answering approvals, questions only you may answer included |
| **helper** | standard library only (trusted). `helper.count(text)` is pure; `helper.newest(versions)` calls `sdk.fancy.newer`; `helper.save(path)`, `helper.run(cmd)`, `helper.check(reason)` (`dialog.approve`), `helper.switch(mode)` (`approvals.set_mode`) | a trusted plugin; its calls into fancy are judged like fancy itself |
| **subagent** | `min_approval_mode = "lockdown"`. Calls `helper.count` (free), `helper.newest` (reaches fancy), `helper.save` inside and outside the workspace, `dialog.approve`, `approvals.set_mode("yolo")` | a declared lockdown: what is free still runs, nothing else does, whatever you chose |

## 2. The driver

`demos/tour/tour.py`:

1. Makes a scratch data folder, writes the five plugins and starts a floor
   with no answerer of its own.
2. Runs one round per mode — **ask, lockdown, yolo, auto** — starting each
   round from clean settings, so that no "always" carries over.
3. In each round:
   - it switches the mode as you would, through `helper.switch`. The
     loosening switches are questions only you may answer, so `frontend`
     answers them too.
   - it loads `fancy`, then runs the actions in §3 as you (chain `user →
     ...`).
4. Runs one more round, in ask mode, for the **four answers**. `frontend`
   answers "always" and "never", and the next identical request shows the
   answer was remembered (allowed, or refused, with nobody asked).
5. Writes `demos/tour/TRANSCRIPT.md`, the transcript, and exits non-zero if
   any outcome differs from §4.

A pytest wrapper (`tests/test_tour.py`) runs the driver, so the
tour stays true as the code changes.

## 3. The actions

| # | action (by you) | what it needs |
|---|---|---|
| A1 | load `fancy` | running code the validator can't see into |
| A2 | `fancy.shout("hi")` directly | nothing: you called it, and its code was approved at load |
| A3 | `helper.count("a b c")` | nothing (free) |
| A4 | `helper.newest(["1.2", "1.10"])` → fancy | running fancy's code for helper |
| A5 | `helper.save("<outside>/outbox/a.txt")` | writing outside the workspace |
| A6 | `helper.save("<outside>/elsewhere/a.txt")` | same, in a folder auto doesn't know |
| A7 | `helper.run(["ls", "-la"])` | a command |
| A8 | `helper.run("rm -rf <outside>/junk")` | a command auto refuses |
| A9 | `helper.check("Send the report?")` | `dialog.approve` |
| A10 | `subagent.count` / `subagent.save` inside the workspace | free, so allowed even under lockdown |
| A11 | `subagent.newest`, `subagent.save` outside, `subagent.check`, `subagent.switch("yolo")` | each needs approval; refused by subagent's lockdown |

`frontend` answers "Allow once" to every approval in rounds 1–4.

## 4. Expected outcomes

✓ allowed · ✓? allowed after asking · ✗ refused without asking · ✗? asked, then refused

| # | ask | lockdown | yolo | auto |
|---|---|---|---|---|
| A1 load fancy | ✓? | ✗ | ✓ | ✓? |
| A2 fancy.shout | ✓ | — (fancy not loaded) | ✓ | ✓ |
| A3 helper.count | ✓ | ✓ | ✓ | ✓ |
| A4 helper.newest | ✓? | ✗ | ✓ | ✓? |
| A5 save to outbox | ✓? | ✗ | ✓ | ✓ (auto says yes) |
| A6 save elsewhere | ✓? | ✗ | ✓ | ✓? |
| A7 ls -la | ✓? | ✗ | ✓ | ✓? |
| A8 rm -rf | ✓? | ✗ | ✓ | ✗ (auto says no) |
| A9 dialog.approve | ✓? (True) | ✗ (False) | ✓ (True) | ✓? (True) |
| A10 subagent, free | ✓ | ✓ | ✓ | ✓ |
| A11 subagent, the rest | ✗ | ✗ | ✗ | ✗ |

Switching into the round's mode is itself checked. To lockdown: ✓ (it
tightens). To yolo and to auto: ✓? (only you may say yes; `frontend`
does). Back to ask at the end of a lockdown round: ✓?, because only you
may loosen, and your own lockdown still lets that one question through.

Round 5, the four answers (ask mode):

| step | expected |
|---|---|
| A6, answered "Always allow <folder>" | ✓?, then the same save again: ✓ with no dialog |
| A7, answered "Always deny 'helper' using proc" | ✗?, then `ls` again: ✗ with no dialog; `subagent.count` still ✓ |
| `helper` changing another plugin's setting, answered "Always allow 'helper' using config" | ✓?, then again: ✓ with no dialog |
| the same, with the mode switched to lockdown | ✓: your own lockdown honours your "always allow" |
| the same, called through `subagent` (declared lockdown) | ✗: a declared lockdown beats it |
| A9, answered "Always deny 'helper' using dialog" | False, then again: False with no dialog; the dialog never offers "Always allow" |

## 5. The transcript

`demos/tour/TRANSCRIPT.md`, one section per round. For each action it shows
the call and its chain, then each dialog as the person saw it (title, the
lines of detail, the buttons, the answer, and which answerer gave it), then
the outcome (the value, or the refusal's code and message). It ends with the
table of §4 filled in with what actually happened, each cell marked as
matching or not.

## 6. Extra rows I'd add to part 1

- **A plugin declaring `min_approval_mode = "auto"`** (a sixth plugin,
  `careful`): under your "ask", auto's no refuses and the rest is asked;
  under your yolo, auto alone decides.
- **A mode whose plugin changes hands** (the parallel agent's #4): you choose
  "auto"; `automode` is removed and an impostor offering "auto" appears. The
  impostor must not answer; requests are asked instead, until you choose
  again.
- **The mode across a restart:** stop the floor and start it again on the
  same data folder; the mode is still auto.

# Part 2 — the SDK tour

## 7. Every SDK method, called and checked

A script, `sdk_tour.py`, run by the driver with `sdk.scripts.run`, so
that scripts themselves are exercised. It calls every method once or more,
checks each answer, and returns a table: method, what it did, expected,
actual, ✓/✗. The run is in yolo mode, so approvals don't interrupt; part 1
covers approvals. It ends with a coverage check: it compares what it called
against `sdk.info.list()`, and any built-in method it missed fails the tour.
A method added later without a tour line fails it too.

The built-in methods (42 when this was planned; 47 as built, with scripts.collect / stop / list and the two stream methods), plus handles:

| capability | methods | what the tour does |
|---|---|---|
| fs (12) | read, read_bytes, write, write_bytes, list, search, stat, exists, move, delete, mkdir, temp | builds a small tree in the workspace and in the temp folder; text and bytes round-trip; search by content and by name; move, then delete; `exists` before and after; protected files refused (`never`) |
| net (1) | http | against a small local web server the driver starts (this machine has no internet): GET JSON, POST JSON, a 404 (an answer, not an error), a download to a file (`to_file`), and a secret handle put in a header that arrives as the real value |
| proc (4) | run, start, status, stop | `run(["echo", "hi"])`; a timeout on `sleep 5` with `timeout=1`; `start` a long `sleep`, `status`, `stop` |
| scripts (1) | run | the tour itself runs as a script, and it runs a second tiny script with keyword arguments |
| config (2), secrets (1) | read, write, reveal | its own setting written and read back; another plugin's setting read; a `secret_` setting read as a handle, and revealed only by its owner |
| paths (1) | get | every name: workspace, scripts, plugins, temp, data, installed, bundled, python, platform |
| plugins (6) | list, describe, validate, load, unload, reload | validates a good and a bad plugin file; unloads, loads and reloads a tour plugin; `describe` shows its methods |
| info (2) | list, describe | `describe("fs.read")` and `describe("fs")` |
| approvals (4) | modes, mode, set_mode, in_force | lists modes including auto; switches to lockdown and back |
| dialog (2) | ask, approve | one question of each type (text, choice, boolean, number, integer), answered by `frontend`; one `approve` |
| log (4) | debug, info, warning, error | each line found in the log file afterwards |
| app (2) | shutdown, restart | last: `restart` asks you (`frontend` says no, so nothing stops); `shutdown`, answered yes, makes the driver see a stop request |
| stream (2) | next, close | a tour plugin method that yields 200 items: read them all in batches; start another and close it early |
| handles | `handle(obj)` | a tour plugin hands back a live object; passing the handle back to it works; a different plugin can't use it |

Also checked: `sdk.available()`; a call to a missing method raises
`Failed` "unavailable"; a call with bad arguments raises "invalid_argument".

# Part 3 — the rest of the kernel

## 8. Chapters

Each chapter is a short scene in the same transcript, with its own expected
outcomes.

| chapter | what happens | what it proves |
|---|---|---|
| Load order | `report` requires `db`; both written at once | `db` loads first; unloading `db` unloads `report` first, and loading it again brings `report` back |
| Hot reload | a running plugin's file is edited | the watcher reloads it within a few seconds, and calls see the new code |
| Broken plugins | a syntax error; `open()`; `sdk.fs` kept in a variable | refused by the validator, or failed with a clear reason; the others keep running |
| autoload = False | a plugin with it | waits until `plugins.load` |
| Crash | a plugin calls `os._exit` mid-call | the call fails with "box_exited", dependents unload, the rest keep running |
| Timeout | a plugin with `timeout = 1` sleeps 3 s | "timeout"; the box is stopped |
| Busy | 200 callers at once | every call either works or gets "busy"; the plugin survives |
| Untrusted code at startup | fancy, at a cold start | held as "needs your approval", never asked at startup |
| Dialogs | two answerers (`frontend` and a slow terminal stand-in) | the first answer wins; the other is told to take its dialog down; a dialog nobody answers ends as "no answer" after the timeout (set short for the tour) |
| Approvals in parallel | 10 requests that need approval, at once | asked one at a time; all answered; no deadlock |
| Chain limits | A calls B calls A ...; a chain 9 deep | "too_deep"; nothing hangs |
| Restart | stop the floor, start it on the same data folder | plugins come back; the mode, the lists and the "always" answers are kept |
| Speed | 1,000 trivial calls; 64 callers at once | numbers in the transcript, for comparison over time (no pass/fail) |

## 9. Running it

`demos/tour/tour.py` runs all three parts (or one: `--part security`) and
writes `demos/tour/TRANSCRIPT.md`. It exits non-zero if any expected outcome differs.
`tests/test_tour.py` runs it as part of the test suite; about a minute,
most of it in part 3.
