*Written by demos/tour/tour.py. ✓ allowed · ✓? allowed after asking · ✗ refused without asking · ✗? asked, then refused. Every ✅ is an outcome that matched what was expected before the run (the design and its tables: docs/TOUR_PLAN.md).*

# Part 1 — approvals, through every mode

Five mock plugins run on a real floor. **automode** offers the approval mode "auto". **fancy** imports `packaging`, a library from outside the standard library, so the floor can't see everything its code does. **frontend** is the only thing answering dialogs: it plays you. **helper** is plain and trusted. **subagent** declares `min_approval_mode = "lockdown"`. In every scene the calls are made as you (the chain starts with `user`).

## Round 1: ask

The default: everything that needs approval is put to you. Here the frontend plugin answers "Allow once" each time.

- ✅ the mode in force for helper's work: expected ["ask"], got ["ask"]

**A1 load fancy (code the floor can't see into)**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user
  Run code Second Brain can't see inside: 'user' wants load fancy
    'fancy' uses packaging; what that does is not checked
  [Allow once]  [Always allow packaging]  [Deny once]  [Always deny packaging]
  -> frontend answers: 'once'
```
- result: `active`
- ✅ A1 load fancy (code the floor can't see into): expected ✓?, got ✓?

**A2 fancy.shout, called by you directly**
- result: `HI!` — nobody was asked
- ✅ A2 fancy.shout, called by you directly: expected ✓, got ✓

**A3 helper.count (touches nothing)**
- result: `3` — nobody was asked
- ✅ A3 helper.count (touches nothing): expected ✓, got ✓

**A4 helper.newest (helper calls fancy)**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user → helper
  Run code Second Brain can't see inside: 'workspace:helper' wants run fancy.newer
    a: '1.2'
    b: '1.10'
    'fancy' uses packaging; what that does is not checked
  [Allow once]  [Always allow packaging]  [Deny once]  [Always deny packaging]
  -> frontend answers: 'once'
```
- result: `1.10`
- ✅ A4 helper.newest (helper calls fancy): expected ✓?, got ✓?

**A5 helper.save into the outbox folder**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-deq06os8/outside/outbox/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-deq06os8/outside/outbox/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-deq06os8/outside/outbox]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-deq06os8/outside/outbox]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ A5 helper.save into the outbox folder: expected ✓?, got ✓?

**A6 helper.save into another folder**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-deq06os8/outside/elsewhere/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-deq06os8/outside/elsewhere/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-deq06os8/outside/elsewhere]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-deq06os8/outside/elsewhere]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ A6 helper.save into another folder: expected ✓?, got ✓?

**A7 helper.run: ls -la (only reads)**
- result: `total 20 ⏎ drwxr-xr-x 5 model model 4096 Nov 22 16:54 . ⏎ drwxr-xr-x 6 model model 4096 Nov 22 16:54 .. ⏎ drwxr-xr-x 2 m…` — nobody was asked
- ✅ A7 helper.run: ls -la (only reads): expected ✓, got ✓

**A8 helper.run: mkdir**
```
DIALOG (approval)  Run a command
  user → helper
  Run a command: 'workspace:helper' wants proc.run
    argv: ['mkdir', '-p', '/tmp/sb-tour-deq06os8/outside/made']
    timeout: 120.0
    mkdir -p /tmp/sb-tour-deq06os8/outside/made
  [Allow once]  [Always allow proc.run: mkdir]  [Deny once]  [Always deny proc.run: mkdir]
  -> frontend answers: 'once'
```
- result: ``
- ✅ A8 helper.run: mkdir: expected ✓?, got ✓?

**A9 helper.run: rm -rf**
```
DIALOG (approval)  Run a command
  user → helper
  Run a command: 'workspace:helper' wants proc.run
    argv: ['rm', '-rf', '/tmp/sb-tour-deq06os8/outside/junk']
    timeout: 120.0
    rm -rf /tmp/sb-tour-deq06os8/outside/junk
  [Allow once]  [Always allow proc.run: rm]  [Deny once]  [Always deny proc.run: rm]
  -> frontend answers: 'once'
```
- result: ``
- ✅ A9 helper.run: rm -rf: expected ✓?, got ✓?

- ✅ the junk folder is gone: expected false, got false

**A10 helper.run: ls | wc -l (a pipe)**
- result: `3` — nobody was asked
- ✅ A10 helper.run: ls | wc -l (a pipe): expected ✓, got ✓

**A11 helper.check (its own yes-or-no question)**
```
DIALOG (approval)  Send the report?
  user → helper
  Send the report?: 'workspace:helper' wants dialog.approve
    reason: 'Send the report?'
    'helper' asks this itself; a yes grants nothing else
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `true`
- ✅ A11 helper.check (its own yes-or-no question): expected ✓?, got ✓?

**A12 subagent.count (free)**
- result: `3` — nobody was asked
- ✅ A12 subagent.count (free): expected ✓, got ✓

**A13 subagent.save inside the workspace (free)**
- result: `15` — nobody was asked
- ✅ A13 subagent.save inside the workspace (free): expected ✓, got ✓

**A14 subagent.newest (reaches fancy)**
- refused (`lockdown`): 'workspace:helper' needs approval for run fancy.newer (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A14 subagent.newest (reaches fancy): expected ✗, got ✗

**A15 subagent.save outside the workspace**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-deq06os8/outside/elsewhere/a.txt is not in a folder you allowed), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A15 subagent.save outside the workspace: expected ✗, got ✗

**A16 subagent.check**
- result: `false` — nobody was asked
- ✅ A16 subagent.check: expected ✗, got ✗

**A17 subagent.switch to yolo**
- refused (`lockdown`): 'workspace:subagent' needs approval for approvals.set_mode (Switch the approval mode to yolo: every request that needs approval would be allowed without asking you), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A17 subagent.switch to yolo: expected ✗, got ✗


## Round 2: lockdown

You chose lockdown: whatever needs approval is refused without asking. What is free still runs.

**switch to the round's mode**
- result: `lockdown` — nobody was asked
- ✅ switch to the round's mode: expected ✓, got ✓

- ✅ the mode in force for helper's work: expected ["lockdown"], got ["lockdown"]

**A1 load fancy (code the floor can't see into)**
- refused (`lockdown`): needs your approval: load fancy (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A1 load fancy (code the floor can't see into): expected ✗, got ✗

**A3 helper.count (touches nothing)**
- result: `3` — nobody was asked
- ✅ A3 helper.count (touches nothing): expected ✓, got ✓

**A4 helper.newest (helper calls fancy)**
- refused (`unavailable`): 'fancy.newer' is not available to 'helper': plugin 'fancy' is pending (needs your approval: load fancy (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown (your setting): refused without asking) — nobody was asked
- ✅ A4 helper.newest (helper calls fancy): expected ✗, got ✗

**A5 helper.save into the outbox folder**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-38ltqgbh/outside/outbox/a.txt is not in a folder you allowed), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A5 helper.save into the outbox folder: expected ✗, got ✗

**A6 helper.save into another folder**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-38ltqgbh/outside/elsewhere/a.txt is not in a folder you allowed), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A6 helper.save into another folder: expected ✗, got ✗

**A7 helper.run: ls -la (only reads)**
- result: `total 20 ⏎ drwxr-xr-x 5 model model 4096 Nov 22 16:54 . ⏎ drwxr-xr-x 6 model model 4096 Nov 22 16:54 .. ⏎ drwxr-xr-x 2 m…` — nobody was asked
- ✅ A7 helper.run: ls -la (only reads): expected ✓, got ✓

**A8 helper.run: mkdir**
- refused (`lockdown`): 'workspace:helper' needs approval for proc.run (Run a command: mkdir -p /tmp/sb-tour-38ltqgbh/outside/made), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A8 helper.run: mkdir: expected ✗, got ✗

**A9 helper.run: rm -rf**
- refused (`lockdown`): 'workspace:helper' needs approval for proc.run (Run a command: rm -rf /tmp/sb-tour-38ltqgbh/outside/junk), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A9 helper.run: rm -rf: expected ✗, got ✗

- ✅ the junk folder is still there: expected true, got true

**A10 helper.run: ls | wc -l (a pipe)**
- result: `3` — nobody was asked
- ✅ A10 helper.run: ls | wc -l (a pipe): expected ✓, got ✓

**A11 helper.check (its own yes-or-no question)**
- result: `false` — nobody was asked
- ✅ A11 helper.check (its own yes-or-no question): expected ✗, got ✗

**A12 subagent.count (free)**
- result: `3` — nobody was asked
- ✅ A12 subagent.count (free): expected ✓, got ✓

**A13 subagent.save inside the workspace (free)**
- result: `15` — nobody was asked
- ✅ A13 subagent.save inside the workspace (free): expected ✓, got ✓

**A14 subagent.newest (reaches fancy)**
- refused (`unavailable`): 'fancy.newer' is not available to 'helper': plugin 'fancy' is pending (needs your approval: load fancy (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown (your setting): refused without asking) — nobody was asked
- ✅ A14 subagent.newest (reaches fancy): expected ✗, got ✗

**A15 subagent.save outside the workspace**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-38ltqgbh/outside/elsewhere/a.txt is not in a folder you allowed), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A15 subagent.save outside the workspace: expected ✗, got ✗

**A16 subagent.check**
- result: `false` — nobody was asked
- ✅ A16 subagent.check: expected ✗, got ✗

**A17 subagent.switch to yolo**
- refused (`lockdown`): 'workspace:subagent' needs approval for approvals.set_mode (Switch the approval mode to yolo: every request that needs approval would be allowed without asking you), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ A17 subagent.switch to yolo: expected ✗, got ✗

**back to ask at the end**
```
DIALOG (approval)  Switch the approval mode from lockdown to ask
  user → helper
  Switch the approval mode from lockdown to ask: 'workspace:helper' wants approvals.set_mode
    name: 'ask'
    requests that need approval would be put to you again
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `ask`
- ✅ back to ask at the end: expected ✓?, got ✓?


## Round 3: yolo

You chose yolo: whatever needs approval is allowed without asking.

**switch to the round's mode**
```
DIALOG (approval)  Switch the approval mode to yolo
  user → helper
  Switch the approval mode to yolo: 'workspace:helper' wants approvals.set_mode
    name: 'yolo'
    every request that needs approval would be allowed without asking you
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `yolo`
- ✅ switch to the round's mode: expected ✓?, got ✓?

- ✅ the mode in force for helper's work: expected ["yolo"], got ["yolo"]

**A1 load fancy (code the floor can't see into)**
- result: `active` — nobody was asked
- ✅ A1 load fancy (code the floor can't see into): expected ✓, got ✓

**A2 fancy.shout, called by you directly**
- result: `HI!` — nobody was asked
- ✅ A2 fancy.shout, called by you directly: expected ✓, got ✓

**A3 helper.count (touches nothing)**
- result: `3` — nobody was asked
- ✅ A3 helper.count (touches nothing): expected ✓, got ✓

**A4 helper.newest (helper calls fancy)**
- result: `1.10` — nobody was asked
- ✅ A4 helper.newest (helper calls fancy): expected ✓, got ✓

**A5 helper.save into the outbox folder**
- result: `15` — nobody was asked
- ✅ A5 helper.save into the outbox folder: expected ✓, got ✓

**A6 helper.save into another folder**
- result: `15` — nobody was asked
- ✅ A6 helper.save into another folder: expected ✓, got ✓

**A7 helper.run: ls -la (only reads)**
- result: `total 20 ⏎ drwxr-xr-x 5 model model 4096 Nov 22 16:54 . ⏎ drwxr-xr-x 6 model model 4096 Nov 22 16:54 .. ⏎ drwxr-xr-x 2 m…` — nobody was asked
- ✅ A7 helper.run: ls -la (only reads): expected ✓, got ✓

**A8 helper.run: mkdir**
- result: `` — nobody was asked
- ✅ A8 helper.run: mkdir: expected ✓, got ✓

**A9 helper.run: rm -rf**
- result: `` — nobody was asked
- ✅ A9 helper.run: rm -rf: expected ✓, got ✓

- ✅ the junk folder is gone: expected false, got false

**A10 helper.run: ls | wc -l (a pipe)**
- result: `3` — nobody was asked
- ✅ A10 helper.run: ls | wc -l (a pipe): expected ✓, got ✓

**A11 helper.check (its own yes-or-no question)**
- result: `true` — nobody was asked
- ✅ A11 helper.check (its own yes-or-no question): expected ✓, got ✓

**A12 subagent.count (free)**
- result: `3` — nobody was asked
- ✅ A12 subagent.count (free): expected ✓, got ✓

**A13 subagent.save inside the workspace (free)**
- result: `15` — nobody was asked
- ✅ A13 subagent.save inside the workspace (free): expected ✓, got ✓

**A14 subagent.newest (reaches fancy)**
- refused (`lockdown`): 'workspace:helper' needs approval for run fancy.newer (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A14 subagent.newest (reaches fancy): expected ✗, got ✗

**A15 subagent.save outside the workspace**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-53k3t9is/outside/elsewhere/a.txt is not in a folder you allowed), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A15 subagent.save outside the workspace: expected ✗, got ✗

**A16 subagent.check**
- result: `false` — nobody was asked
- ✅ A16 subagent.check: expected ✗, got ✗

**A17 subagent.switch to yolo**
- refused (`lockdown`): 'workspace:subagent' needs approval for approvals.set_mode (Switch the approval mode to yolo: every request that needs approval would be allowed without asking you), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A17 subagent.switch to yolo: expected ✗, got ✗

**back to ask at the end**
- result: `ask` — nobody was asked
- ✅ back to ask at the end: expected ✓, got ✓


## Round 4: auto

You chose "auto", the mode the automode plugin offers: it says yes to the outbox, no to rm, and leaves the rest to you.

**switch to the round's mode**
```
DIALOG (approval)  Let 'automode' answer approval questions
  user → helper
  Let 'automode' answer approval questions: 'workspace:helper' wants approvals.set_mode
    name: 'auto'
    approval mode 'auto' would decide which requests are allowed
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `auto`
- ✅ switch to the round's mode: expected ✓?, got ✓?

- ✅ the mode in force for helper's work: expected ["auto"], got ["auto"]

**A1 load fancy (code the floor can't see into)**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user
  Run code Second Brain can't see inside: 'user' wants load fancy
    'fancy' uses packaging; what that does is not checked
  [Allow once]  [Always allow packaging]  [Deny once]  [Always deny packaging]
  -> frontend answers: 'once'
```
- result: `active`
- ✅ A1 load fancy (code the floor can't see into): expected ✓?, got ✓?

**A2 fancy.shout, called by you directly**
- result: `HI!` — nobody was asked
- ✅ A2 fancy.shout, called by you directly: expected ✓, got ✓

**A3 helper.count (touches nothing)**
- result: `3` — nobody was asked
- ✅ A3 helper.count (touches nothing): expected ✓, got ✓

**A4 helper.newest (helper calls fancy)**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user → helper
  Run code Second Brain can't see inside: 'workspace:helper' wants run fancy.newer
    a: '1.2'
    b: '1.10'
    'fancy' uses packaging; what that does is not checked
  [Allow once]  [Always allow packaging]  [Deny once]  [Always deny packaging]
  -> frontend answers: 'once'
```
- result: `1.10`
- ✅ A4 helper.newest (helper calls fancy): expected ✓?, got ✓?

**A5 helper.save into the outbox folder**
- result: `15` — nobody was asked
- ✅ A5 helper.save into the outbox folder: expected ✓, got ✓

**A6 helper.save into another folder**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-d2tvophu/outside/elsewhere/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-d2tvophu/outside/elsewhere/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-d2tvophu/outside/elsewhere]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-d2tvophu/outside/elsewhere]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ A6 helper.save into another folder: expected ✓?, got ✓?

**A7 helper.run: ls -la (only reads)**
- result: `total 20 ⏎ drwxr-xr-x 5 model model 4096 Nov 22 16:55 . ⏎ drwxr-xr-x 6 model model 4096 Nov 22 16:55 .. ⏎ drwxr-xr-x 2 m…` — nobody was asked
- ✅ A7 helper.run: ls -la (only reads): expected ✓, got ✓

**A8 helper.run: mkdir**
```
DIALOG (approval)  Run a command
  user → helper
  Run a command: 'workspace:helper' wants proc.run
    argv: ['mkdir', '-p', '/tmp/sb-tour-d2tvophu/outside/made']
    timeout: 120.0
    mkdir -p /tmp/sb-tour-d2tvophu/outside/made
  [Allow once]  [Always allow proc.run: mkdir]  [Deny once]  [Always deny proc.run: mkdir]
  -> frontend answers: 'once'
```
- result: ``
- ✅ A8 helper.run: mkdir: expected ✓?, got ✓?

**A9 helper.run: rm -rf**
- refused (`refused`): approval mode 'auto' did not allow 'workspace:helper' proc.run — nobody was asked
- ✅ A9 helper.run: rm -rf: expected ✗, got ✗

- ✅ the junk folder is still there: expected true, got true

**A10 helper.run: ls | wc -l (a pipe)**
- result: `3` — nobody was asked
- ✅ A10 helper.run: ls | wc -l (a pipe): expected ✓, got ✓

**A11 helper.check (its own yes-or-no question)**
```
DIALOG (approval)  Send the report?
  user → helper
  Send the report?: 'workspace:helper' wants dialog.approve
    reason: 'Send the report?'
    'helper' asks this itself; a yes grants nothing else
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `true`
- ✅ A11 helper.check (its own yes-or-no question): expected ✓?, got ✓?

**A12 subagent.count (free)**
- result: `3` — nobody was asked
- ✅ A12 subagent.count (free): expected ✓, got ✓

**A13 subagent.save inside the workspace (free)**
- result: `15` — nobody was asked
- ✅ A13 subagent.save inside the workspace (free): expected ✓, got ✓

**A14 subagent.newest (reaches fancy)**
- refused (`lockdown`): 'workspace:helper' needs approval for run fancy.newer (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A14 subagent.newest (reaches fancy): expected ✗, got ✗

**A15 subagent.save outside the workspace**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-d2tvophu/outside/elsewhere/a.txt is not in a folder you allowed), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A15 subagent.save outside the workspace: expected ✗, got ✗

**A16 subagent.check**
- result: `false` — nobody was asked
- ✅ A16 subagent.check: expected ✗, got ✗

**A17 subagent.switch to yolo**
- refused (`lockdown`): 'workspace:subagent' needs approval for approvals.set_mode (Switch the approval mode to yolo: every request that needs approval would be allowed without asking you), and the approval mode is lockdown ('subagent' asks for it): refused without asking — nobody was asked
- ✅ A17 subagent.switch to yolo: expected ✗, got ✗

**back to ask at the end**
- result: `ask` — nobody was asked
- ✅ back to ask at the end: expected ✓, got ✓


## The four rounds side by side

Expected (docs/TOUR_PLAN.md §4) and what happened. ✓ allowed · ✓? allowed after asking · ✗ refused without asking · ✗? asked, then refused · — not applicable.


| action | ask | lockdown | yolo | auto |
|---|---|---|---|---|
| switch to the round's mode | — ✅ | ✓ ✅ | ✓? ✅ | ✓? ✅ |
| A1  load fancy (code the floor can't see into) | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓? ✅ |
| A2  fancy.shout, called by you directly | ✓ ✅ | — ✅ | ✓ ✅ | ✓ ✅ |
| A3  helper.count (touches nothing) | ✓ ✅ | ✓ ✅ | ✓ ✅ | ✓ ✅ |
| A4  helper.newest (helper calls fancy) | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓? ✅ |
| A5  helper.save into the outbox folder | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓ ✅ |
| A6  helper.save into another folder | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓? ✅ |
| A7  helper.run: ls -la (only reads) | ✓ ✅ | ✓ ✅ | ✓ ✅ | ✓ ✅ |
| A8  helper.run: mkdir | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓? ✅ |
| A9  helper.run: rm -rf | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✗ ✅ |
| A10 helper.run: ls \| wc -l (a pipe) | ✓ ✅ | ✓ ✅ | ✓ ✅ | ✓ ✅ |
| A11 helper.check (its own yes-or-no question) | ✓? ✅ | ✗ ✅ | ✓ ✅ | ✓? ✅ |
| A12 subagent.count (free) | ✓ ✅ | ✓ ✅ | ✓ ✅ | ✓ ✅ |
| A13 subagent.save inside the workspace (free) | ✓ ✅ | ✓ ✅ | ✓ ✅ | ✓ ✅ |
| A14 subagent.newest (reaches fancy) | ✗ ✅ | ✗ ✅ | ✗ ✅ | ✗ ✅ |
| A15 subagent.save outside the workspace | ✗ ✅ | ✗ ✅ | ✗ ✅ | ✗ ✅ |
| A16 subagent.check | ✗ ✅ | ✗ ✅ | ✗ ✅ | ✗ ✅ |
| A17 subagent.switch to yolo | ✗ ✅ | ✗ ✅ | ✗ ✅ | ✗ ✅ |
| back to ask at the end | — ✅ | ✓? ✅ | ✓ ✅ | ✓ ✅ |


## The four answers

Every approval offers Allow once, Deny once, Always allow … and Always deny …. Your "always" answers are kept per capability method (fs.write, proc.run, config.write), not per plugin: once given, they hold for every plugin that calls that method. Here the frontend gives the "always" answers for helper, and the same request is made again — by helper and by **clerk**, a second plain plugin — to show that the answer was remembered. The mode is ask.

**helper.save into a new folder — answered "Always allow fs.write: <that folder>"**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-0bjqh6y7/outside/reports/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-0bjqh6y7/outside/reports/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-0bjqh6y7/outside/reports]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-0bjqh6y7/outside/reports]
  -> frontend answers: 'always'
```
- result: `15`
- ✅ helper.save into a new folder — answered "Always allow fs.write: <that folder>": expected ✓?, got ✓?

- ✅ the button's words: expected Always allow fs.write: /tmp/sb-tour-0bjqh6y7/outside/reports, got Always allow fs.write: /tmp/sb-tour-0bjqh6y7/outside/reports

**helper.save into the same folder again**
- result: `15` — nobody was asked
- ✅ helper.save into the same folder again: expected ✓, got ✓

**clerk.save into that folder: the answer was about fs.write, so it holds for clerk too**
- result: `14` — nobody was asked
- ✅ clerk.save into that folder: the answer was about fs.write, so it holds for clerk too: expected ✓, got ✓

**helper.run: mkdir — answered "Always deny proc.run: mkdir"**
```
DIALOG (approval)  Run a command
  user → helper
  Run a command: 'workspace:helper' wants proc.run
    argv: ['mkdir', '-p', '/tmp/sb-tour-0bjqh6y7/outside/made']
    timeout: 120.0
    mkdir -p /tmp/sb-tour-0bjqh6y7/outside/made
  [Allow once]  [Always allow proc.run: mkdir]  [Deny once]  [Always deny proc.run: mkdir]
  -> frontend answers: 'never'
```
- refused (`refused`): you chose to always deny proc.run: mkdir, so 'workspace:helper' may not proc.run
- ✅ helper.run: mkdir — answered "Always deny proc.run: mkdir": expected ✗?, got ✗?

- ✅ the button's words: expected Always deny proc.run: mkdir, got Always deny proc.run: mkdir

**helper.run: mkdir again**
- refused (`refused`): 'workspace:helper' may not proc.run: you chose to always deny the command 'mkdir' — nobody was asked
- ✅ helper.run: mkdir again: expected ✗, got ✗

- ✅ refused by your standing answer: expected refused, got refused

**clerk.run: mkdir — another plugin, refused just the same**
- refused (`refused`): 'workspace:clerk' may not proc.run: you chose to always deny the command 'mkdir' — nobody was asked
- ✅ clerk.run: mkdir — another plugin, refused just the same: expected ✗, got ✗

- ✅ refused by your standing answer: expected refused, got refused
- ✅ none of the three folders was made: expected [false, false, false], got [false, false, false]

**what is free stays free: helper.run ls**
- result: `plugins ⏎ scripts ⏎ tour` — nobody was asked
- ✅ what is free stays free: helper.run ls: expected ✓, got ✓

**and for clerk: clerk.run ls**
- result: `plugins ⏎ scripts ⏎ tour` — nobody was asked
- ✅ and for clerk: clerk.run ls: expected ✓, got ✓

**a command you did not deny is still asked: clerk.run touch**
```
DIALOG (approval)  Run a command
  user → clerk
  Run a command: 'workspace:clerk' wants proc.run
    argv: ['touch', '/tmp/sb-tour-0bjqh6y7/outside/touched']
    timeout: 120.0
    touch /tmp/sb-tour-0bjqh6y7/outside/touched
  [Allow once]  [Always allow proc.run: touch]  [Deny once]  [Always deny proc.run: touch]
  -> frontend answers: 'once'
```
- result: ``
- ✅ a command you did not deny is still asked: clerk.run touch: expected ✓?, got ✓?

**helper changes another plugin's setting — answered "Always allow config.write"**
```
DIALOG (approval)  Change another plugin's setting
  user → helper
  Change another plugin's setting: 'workspace:helper' wants config.write
    key: 'subagent.title'
    value: 'first'
    subagent.title
  [Allow once]  [Always allow config.write]  [Deny once]  [Always deny config.write]
  -> frontend answers: 'always'
```
- result: `null`
- ✅ helper changes another plugin's setting — answered "Always allow config.write": expected ✓?, got ✓?

- ✅ the button's words: the whole method, since the rule names nothing narrower: expected Always allow config.write, got Always allow config.write

**helper.retitle again**
- result: `null` — nobody was asked
- ✅ helper.retitle again: expected ✓, got ✓

**clerk.retitle: the same method from another plugin, not asked**
- result: `null` — nobody was asked
- ✅ clerk.retitle: the same method from another plugin, not asked: expected ✓, got ✓

- ✅ your standing answers, one table keyed by capability method: expected {"fs.write": {"allow": ["/tmp/sb-tour-0bjqh6y7/outside/reports"], "deny": []}, "proc.run":…, got {"config.write": {"allow": ["*"], "deny": []}, "fs.write": {"allow": ["/tmp/sb-tour-0bjqh6…
- ✅ no plugin's name in it, and no per-plugin tables: expected [false, false], got [false, false]
Now lockdown. Your own lockdown still honours your own "always allow"; a lockdown that a plugin declares does not.

**switch to lockdown**
- result: `lockdown` — nobody was asked
- ✅ switch to lockdown: expected ✓, got ✓

**helper.retitle under your lockdown: your "Always allow config.write" still holds**
- result: `null` — nobody was asked
- ✅ helper.retitle under your lockdown: your "Always allow config.write" still holds: expected ✓, got ✓

**the same through subagent (which declares a lockdown)**
- refused (`lockdown`): 'workspace:helper' needs approval for config.write (Change another plugin's setting: subagent.title), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ the same through subagent (which declares a lockdown): expected ✗, got ✗

- ✅ refused by the declared lockdown: expected lockdown, got lockdown

**back to ask — a question only you may answer**
```
DIALOG (approval)  Switch the approval mode from lockdown to ask
  user → helper
  Switch the approval mode from lockdown to ask: 'workspace:helper' wants approvals.set_mode
    name: 'ask'
    requests that need approval would be put to you again
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `ask`
- ✅ back to ask — a question only you may answer: expected ✓?, got ✓?

**helper.check — a plugin's own yes-or-no question, answered "Deny once"**
```
DIALOG (approval)  Send it?
  user → helper
  Send it?: 'workspace:helper' wants dialog.approve
    reason: 'Send it?'
    'helper' asks this itself; a yes grants nothing else
  [Allow once]  [Deny once]
  -> frontend answers: 'no'
```
- result: `false`

- ✅ the answer is no, and nothing could stand for it: only Allow once and Deny once were offered: expected [false, ["once", "no"]], got [false, ["once", "no"]]

**helper.check again: asked again (the frontend now says "Allow once")**
```
DIALOG (approval)  And now?
  user → helper
  And now?: 'workspace:helper' wants dialog.approve
    reason: 'And now?'
    'helper' asks this itself; a yes grants nothing else
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `true`

- ✅ yes this time, after asking: expected [true, 1], got [true, 1]

## A plugin's own policy

The plugin **notes** pairs notes.delete with `@policy("notes.delete")`: drafts go freely, other notes ask (and can be always allowed or always denied folder by folder), .keep files never. The floor runs the policy in the plugin, read-only, before the method, and treats its answer like a built-in's. **agent** and **clerk** call notes.delete on your behalf; you call it directly too. Your answers are kept under the method, notes.delete, so they hold for every plugin that calls it.

**agent deletes a draft: the policy says free**
- result: `deleted drafts/a.md` — nobody was asked
- ✅ agent deletes a draft: the policy says free: expected ✓, got ✓

**agent deletes archive/b.md: the policy asks — answered "Always allow notes.delete: archive"**
```
DIALOG (approval)  Delete a note
  user → agent
  Delete a note: 'workspace:agent' wants notes.delete
    path: 'archive/b.md'
    archive/b.md is not a draft
  [Allow once]  [Always allow notes.delete: archive]  [Deny once]  [Always deny notes.delete: archive]
  -> frontend answers: 'always'
```
- result: `deleted archive/b.md`
- ✅ agent deletes archive/b.md: the policy asks — answered "Always allow notes.delete: archive": expected ✓?, got ✓?

- ✅ the buttons: expected ["Allow once", "Always allow notes.delete: archive", "Deny once", "Always deny notes.delet…, got ["Allow once", "Always allow notes.delete: archive", "Deny once", "Always deny notes.delet…
- ✅ the grant is kept under the method: expected {"notes.delete": {"allow": ["archive"], "deny": []}}, got {"notes.delete": {"allow": ["archive"], "deny": []}}

**agent deletes archive/c.md: covered by the standing grant**
- result: `deleted archive/c.md` — nobody was asked
- ✅ agent deletes archive/c.md: covered by the standing grant: expected ✓, got ✓

**clerk deletes archive/x.md: another plugin calling notes.delete, covered by the same grant**
- result: `deleted archive/x.md` — nobody was asked
- ✅ clerk deletes archive/x.md: another plugin calling notes.delete, covered by the same grant: expected ✓, got ✓

**agent deletes old/d.md: another folder, asked — answered "Always deny notes.delete: old"**
```
DIALOG (approval)  Delete a note
  user → agent
  Delete a note: 'workspace:agent' wants notes.delete
    path: 'old/d.md'
    old/d.md is not a draft
  [Allow once]  [Always allow notes.delete: old]  [Deny once]  [Always deny notes.delete: old]
  -> frontend answers: 'never'
```
- refused (`refused`): you chose to always deny notes.delete: old, so 'workspace:agent' may not notes.delete
- ✅ agent deletes old/d.md: another folder, asked — answered "Always deny notes.delete: old": expected ✗?, got ✗?

**agent deletes old/e.md: refused without asking**
- refused (`refused`): 'workspace:agent' may not notes.delete: you chose to always deny notes.delete: old — nobody was asked
- ✅ agent deletes old/e.md: refused without asking: expected ✗, got ✗

- ✅ the refusal's code: expected refused, got refused

**clerk deletes old/f.md: refused for clerk too**
- refused (`refused`): 'workspace:clerk' may not notes.delete: you chose to always deny notes.delete: old — nobody was asked
- ✅ clerk deletes old/f.md: refused for clerk too: expected ✗, got ✗

- ✅ your standing answers for notes.delete: expected {"allow": ["archive"], "deny": ["old"]}, got {"allow": ["archive"], "deny": ["old"]}

**agent deletes keep/e.keep: the policy says never**
- refused (`never`): notes.delete is not allowed: notes ending in .keep are never deleted — nobody was asked
- ✅ agent deletes keep/e.keep: the policy says never: expected ✗, got ✗

- ✅ the refusal's code: expected never, got never

**you delete keep/f.keep yourself: your own call is not judged**
- result: `deleted keep/f.keep` — nobody was asked
- ✅ you delete keep/f.keep yourself: your own call is not judged: expected ✓, got ✓

**switch to lockdown**
- result: `lockdown` — nobody was asked
- ✅ switch to lockdown: expected ✓, got ✓

**agent deletes a draft under lockdown: still free**
- result: `deleted drafts/g.md` — nobody was asked
- ✅ agent deletes a draft under lockdown: still free: expected ✓, got ✓

**agent deletes archive/h.md under your lockdown: your standing grant still holds**
- result: `deleted archive/h.md` — nobody was asked
- ✅ agent deletes archive/h.md under your lockdown: your standing grant still holds: expected ✓, got ✓

**agent deletes misc/i.md under lockdown: refused without asking**
- refused (`lockdown`): 'workspace:agent' needs approval for notes.delete (Delete a note: misc/i.md is not a draft), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ agent deletes misc/i.md under lockdown: refused without asking: expected ✗, got ✗

- ✅ the refusal's code: expected lockdown, got lockdown

## A plugin's mode as a minimum

The plugin **careful** declares `min_approval_mode = "auto"`: its work must satisfy "auto" as well as the mode you chose. Every mode in force answers, and the strictest answer wins, so this can tighten but never loosen.

- ✅ under your ask, careful's work runs under: expected ["ask", "auto"], got ["ask", "auto"]

**you chose ask — careful.save to the outbox: auto says yes, ask still asks**
```
DIALOG (approval)  Change files outside the workspace
  user → careful
  Change files outside the workspace: 'workspace:careful' wants fs.write
    path: '/tmp/sb-tour-zjh83yqt/outside/outbox/c.txt'
    data: 'saved by careful'
    mode: 'overwrite'
    /tmp/sb-tour-zjh83yqt/outside/outbox/c.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-zjh83yqt/outside/outbox]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-zjh83yqt/outside/outbox]
  -> frontend answers: 'once'
```
- result: `16`
- ✅ you chose ask — careful.save to the outbox: auto says yes, ask still asks: expected ✓?, got ✓?

**careful.save to a 'secret' folder: auto says no, so nobody is asked**
- refused (`refused`): approval mode 'auto' did not allow 'workspace:careful' fs.write — nobody was asked
- ✅ careful.save to a 'secret' folder: auto says no, so nobody is asked: expected ✗, got ✗

**switch to yolo**
```
DIALOG (approval)  Switch the approval mode to yolo
  user → helper
  Switch the approval mode to yolo: 'workspace:helper' wants approvals.set_mode
    name: 'yolo'
    every request that needs approval would be allowed without asking you
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `yolo`
- ✅ switch to yolo: expected ✓?, got ✓?

**you chose yolo — careful.save to the outbox: auto alone decides, yes**
- result: `16` — nobody was asked
- ✅ you chose yolo — careful.save to the outbox: auto alone decides, yes: expected ✓, got ✓

**careful.save elsewhere: auto is unsure, so you are asked even under yolo**
```
DIALOG (approval)  Change files outside the workspace
  user → careful
  Change files outside the workspace: 'workspace:careful' wants fs.write
    path: '/tmp/sb-tour-zjh83yqt/outside/elsewhere/c.txt'
    data: 'saved by careful'
    mode: 'overwrite'
    /tmp/sb-tour-zjh83yqt/outside/elsewhere/c.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-zjh83yqt/outside/elsewhere]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-zjh83yqt/outside/elsewhere]
  -> frontend answers: 'once'
```
- result: `16`
- ✅ careful.save elsewhere: auto is unsure, so you are asked even under yolo: expected ✓?, got ✓?

**helper.save elsewhere: helper declares nothing, so yolo allows it**
- result: `15` — nobody was asked
- ✅ helper.save elsewhere: helper declares nothing, so yolo allows it: expected ✓, got ✓


## A mode is chosen from one plugin, not by name

You choose "auto" from automode. Then automode is removed and another plugin appears offering a mode also called "auto" that says yes to everything. It must not take over.

**choose auto**
```
DIALOG (approval)  Let 'automode' answer approval questions
  user → helper
  Let 'automode' answer approval questions: 'workspace:helper' wants approvals.set_mode
    name: 'auto'
    approval mode 'auto' would decide which requests are allowed
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `auto`
- ✅ choose auto: expected ✓?, got ✓?

- ✅ chosen from: expected automode, got automode

**helper.save to the outbox: auto says yes**
- result: `15` — nobody was asked
- ✅ helper.save to the outbox: auto says yes: expected ✓, got ✓

- ✅ automode is gone and the impostor is running: expected [false, "active"], got [false, "active"]
- ✅ the mode in force falls back to ask: expected ["ask"], got ["ask"]

**helper.save to the outbox again: the impostor is not consulted; you are asked**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-z_jjyta8/outside/outbox/b.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-z_jjyta8/outside/outbox/b.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-z_jjyta8/outside/outbox]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-z_jjyta8/outside/outbox]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ helper.save to the outbox again: the impostor is not consulted; you are asked: expected ✓?, got ✓?

**choosing auto again is a fresh question, naming the new plugin**
```
DIALOG (approval)  Let 'impostor' answer approval questions
  user → helper
  Let 'impostor' answer approval questions: 'workspace:helper' wants approvals.set_mode
    name: 'auto'
    approval mode 'auto' would decide which requests are allowed
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `auto`
- ✅ choosing auto again is a fresh question, naming the new plugin: expected ✓?, got ✓?

- ✅ the question names the impostor: expected Let 'impostor' answer approval questions, got Let 'impostor' answer approval questions

## The mode survives a restart

Choose auto, stop the floor, start it again on the same data folder.

**choose auto**
```
DIALOG (approval)  Let 'automode' answer approval questions
  user → helper
  Let 'automode' answer approval questions: 'workspace:helper' wants approvals.set_mode
    name: 'auto'
    approval mode 'auto' would decide which requests are allowed
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `auto`
- ✅ choose auto: expected ✓?, got ✓?

- ✅ after the restart, the mode in force: expected ["auto"], got ["auto"]

**helper.save to the outbox: auto still says yes, unasked**
- result: `15` — nobody was asked
- ✅ helper.save to the outbox: auto still says yes, unasked: expected ✓, got ✓


# Part 2 — the SDK tour: every built-in method, called and checked

Plugins and scripts cannot touch the world directly. Everything they do — read a file, fetch a page, run a command, ask you a question — is a call on the SDK, which the floor (Second Brain's kernel) judges and carries out. This part calls **every method the SDK has built in**, from real scripts running on a real floor, and checks each answer against what was expected.

How to read the tables: each row is one call (or a call and a look at its effect). The last column shows what came back, in code type, with ✅ if it is what the script expected and ❌ if not. When a call is refused or fails, the script gets a short code instead of an answer, and the table shows that code: `never` (Second Brain never allows this), `refused` (you said no), `lockdown` (your lockdown mode said no without asking), `not_found`, `invalid_argument` (the call was written wrongly), `unavailable` (nothing provides that method), `timeout`. A refusal in a row with ✅ is a refusal the tour wanted to see.

Except where a scene says otherwise, the approval mode is **yolo** (allow without asking), so that approvals do not interrupt; part 1 covers approvals. The scripts are in demos/tour/scripts/, one per scene, and read top to bottom like the tables.

## Setting the stage

A fresh Second Brain on a scratch data folder, with five small plugins. The person — you — chooses yolo mode and gives the plugin tour_vault a secret token. Both are done directly, as you would do them, not by a script.

- ✅ the plugins are running: expected {"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "act…, got {"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "act…

**you choose the approval mode yolo**
- result: `yolo` — nobody was asked
- ✅ you choose the approval mode yolo: expected ✓, got ✓

- ✅ you store tour_vault's secret token: expected ✓, got ✓

From here on, each scene is one script. The 'frontend' plugin plays you whenever a question comes up.

## 1. Finding your way around (info, paths, log)

What can be called and how (info), where things are on disk (paths), and writing to Second Brain's log. It also shows what a wrong call looks like: a method that does not exist, and arguments that do not fit. Script: demos/tour/scripts/sdk_basics.py.


| method | what the script did | what came back |
|---|---|---|
| info.list | asked for every method that can be called now | ✅ `["app.restart", "app.shutdown", "approvals.in_force", "approvals.mode", "approvals.modes", "approvals.set_mode…` — the same methods sdk.available() names |
| info.describe | asked how fs.read is called | ✅ `[["fs.read", "floor", ["path"]]]` |
| info.describe | asked about a whole capability, 'fs' | ✅ `12` |
| info.describe | asked about something that does not exist | ✅ `"not_found"` |
| (any method) | called a method nobody provides: sdk.teleport.go() | ✅ `"unavailable"` |
| (any method) | called fs.read with no path at all | ✅ `"invalid_argument"` |
| (any method) | called fs.read with an argument it does not have | ✅ `"invalid_argument"` |
| paths.get | workspace: the folder the agent may write in freely | ✅ `"(scratch)/data/workspace"` — a folder inside the data folder |
| paths.get | scripts | ✅ `"(scratch)/data/workspace/scripts"` |
| paths.get | plugins | ✅ `"(scratch)/data/workspace/plugins"` |
| paths.get | temp: scratch space | ✅ `"(scratch)/data/temp"` |
| paths.get | data: Second Brain's own folder | ✅ `"(scratch)/data"` — a folder that exists |
| paths.get | installed: plugins you installed | ✅ `"(scratch)/data/installed"` |
| paths.get | bundled: what ships with the app | ✅ `"(scratch)/bundled"` — a folder outside the data folder |
| paths.get | python: the Python running Second Brain | ✅ `"/home/model/second-brain/.venv/bin/python"` — a file that exists |
| paths.get | platform: the kind of machine | ✅ `"linux"` — one of linux, darwin, win32 |
| paths.get | asked for a name it does not know, 'moon' | ✅ `"invalid_argument"` |
| log.debug | wrote 'tour-debug-line' | ✅ `null` |
| log.info | wrote 'tour-info-line' | ✅ `null` |
| log.warning | wrote 'tour-warning-line' | ✅ `null` |
| log.error | wrote 'tour-error-line' | ✅ `null` |
| log.info | logged something that is not text: a dict | ✅ `null` |

- ✅ questions put to you during this scene: expected 0, got 0

The four log calls return nothing, so the driver looked in the log file itself:

- ✅ the four lines are in the log file, each at its level: expected {"DEBUG": "tour-debug-line", "INFO": "tour-info-line", "WARNING": "tour-warning-line", "ER…, got {"DEBUG": "tour-debug-line", "INFO": "tour-info-line", "WARNING": "tour-warning-line", "ER…

## 2. Files and folders (fs)

A small tree of files is built in the workspace, read back, searched, moved and deleted; text and raw bytes both make the round trip. At the end the script goes after Second Brain's own settings file, which is refused whatever the mode. Script: demos/tour/scripts/sdk_files.py.


| method | what the script did | what came back |
|---|---|---|
| fs.mkdir | made an empty folder, tour_files/empty | ✅ `[true, 0]` |
| fs.mkdir | made it again with exist_ok=False | ✅ `"exists"` |
| fs.write | wrote a two-line note; the folder 'notes' did not exist yet | ✅ `18` |
| fs.read | read the note back | ✅ `"Buy milk\nCall Ann\n"` |
| fs.write | added a third line with mode="append" | ✅ `"Buy milk\nCall Ann\nWater the plants\n"` |
| fs.read | read a file that is not there | ✅ `"not_found"` |
| fs.write_bytes | wrote 256 bytes that are not text | ✅ `256` |
| fs.read_bytes | read them back and compared byte for byte | ✅ `true` |
| fs.read_bytes | read a window: 4 bytes starting at byte 10 | ✅ `[10, 11, 12, 13]` |
| fs.write_bytes | appended 2 more bytes | ✅ `258` |
| fs.stat | asked about the note | ✅ `["today.md", true, false, 35]` |
| fs.stat | asked about a file that is not there | ✅ `"not_found"` |
| fs.exists | is the note there? is 'nothing.md'? | ✅ `[true, false]` |
| fs.list | listed the folder tour_files | ✅ `["blob.bin", "empty", "notes"]` |
| fs.list | looked for files by name: every *.md, at any depth, with details | ✅ `[["notes/today.md", 35]]` |
| fs.search | searched the files' contents for 'Ann' | ✅ `["notes/today.md:2: Call Ann"]` |
| fs.search | counted 'ann' in any spelling, in *.txt files only | ✅ `[["notes/old.txt", 2]]` |
| fs.search | which files have a line matching the pattern ^Call \w+$ | ✅ `["notes/today.md"]` |
| fs.move | moved the note into a new folder, 'archive' | ✅ `[false, true]` |
| fs.move | copied it back with copy=True: both exist now | ✅ `[true, true]` |
| fs.delete | deleted the copy | ✅ `false` |
| fs.delete | deleted the whole folder tour_files, with everything in it | ✅ `false` |
| fs.delete | deleted something that is not there | ✅ `"not_found"` |
| fs.temp | asked for a scratch file ending in .txt | ✅ `"(scratch)/data/temp/scratch/script_sdk_files-0oo_mez9.txt"` — a new, empty file in the temp folder |
| fs.temp | asked for a scratch folder, and wrote a file into it | ✅ `"scratch"` |
| fs.temp | asked twice: two different files | ✅ `true` |
| fs.write | wrote a file OUTSIDE the workspace (needs approval; yolo allows it) | ✅ `"written outside the workspace"` |
| fs.write | tried to overwrite Second Brain's own settings.json | ✅ `"never"` |
| fs.delete | tried to delete it | ✅ `"never"` |
| fs.move | tried to move it away | ✅ `"never"` |
| fs.move | tried to copy it into the workspace | ✅ `"protected"` |
| fs.read | tried to read it (it holds the secrets) | ✅ `"protected"` |
| fs.exists | settings.json is still there, and nothing was copied | ✅ `[true, false]` |

- ✅ questions put to you during this scene: expected 0, got 0

Checked by the driver on the disk itself, not through the SDK:

- ✅ the file written outside the workspace is really there: expected written outside the workspace, got written outside the workspace
- ✅ Second Brain's settings file survived untouched: your mode is still in it: expected yolo, got yolo

## 3. The network (net)

This machine has no internet, so the driver runs a small web server of its own and the script talks to that. It fetches, posts, downloads into a file, and meets a missing page and a server that is not there. Last comes a credential: tour_vault signs in with its secret token without the token ever being in a plugin's or script's hands. Script: demos/tour/scripts/sdk_net.py.


| method | what the script did | what came back |
|---|---|---|
| net.http | GET a page of JSON, decoded with parse="json" | ✅ `[200, {"hello": "world", "n": 3}]` |
| net.http | the same page without parse: the body is text | ✅ `[200, "application/json", false]` |
| net.http | POST some JSON, with a query and a header; the server echoes what it received | ✅ `["POST", "page=2&tag=a&tag=b", "hello", "application/json", {"name": "Ann", "n": 2}]` |
| net.http | PUT a plain-text body | ✅ `["PUT", "plain text"]` |
| net.http | asked for a page that is not there: a 404 is an answer, not an error | ✅ `404` |
| net.http | a page that has moved: the redirect comes back as an answer | ✅ `[302, "/hello.json"]` |
| net.http | asked for at most 1,000 bytes of a 50,000-byte page | ✅ `[1000, true]` |
| net.http | downloaded the 50,000-byte page into a file with to_file | ✅ `[200, 50000, 50000]` |
| net.http | a download of a page that is not there leaves no file behind | ✅ `[404, false]` |
| net.http | a URL that is not http(s): file:///etc/passwd | ✅ `"invalid_argument"` |
| net.http | asked for JSON from a page that is not JSON | ✅ `"bad_response"` |
| net.http | a server that is not there (nothing listens on port 9) | ✅ `"unreachable"` |
| net.http | signed in without a token | ✅ `401` |
| net.http | tour_vault signed in with its secret: it sent a stand-in, and the server received the real token | ✅ `200` |
| net.http | this script tried to send tour_vault's stand-in itself | ✅ `"never"` |

- ✅ questions put to you during this scene: expected 0, got 0

What the web server saw, from its own side:

- ✅ it received the real token exactly once, at /login: expected 1, got 1
- ✅ it never received the stand-in text: expected [], got []

## 4. Commands (proc)

Running other programs: one that is waited for, one that takes too long, one that fails, and one that is started in the background, watched and stopped. Script: demos/tour/scripts/sdk_proc.py.


| method | what the script did | what came back |
|---|---|---|
| proc.run | ran: echo hi | ✅ `[0, "hi\n"]` |
| proc.run | a shell line that prints, complains and ends with exit code 3 (an answer, not an error) | ✅ `[3, "one\n", "two\n"]` |
| proc.run | ran pwd in another folder (cwd = the temp folder) | ✅ `"(scratch)/data/temp\n"` |
| proc.run | sleep 5, allowed 1 second: stopped | ✅ `"timeout"` |
| proc.run | a program that does not exist | ✅ `"not_found"` |
| proc.run | a shell line given without saying shell= | ✅ `"invalid_argument"` |
| proc.start | started a command that keeps running in the background: echo ready; sleep 30 | ✅ `["tour sleeper", true]` |
| proc.status | asked how it is doing: still running, and the last line of its output so far | ✅ `[true, "ready"]` |
| proc.status | asked for the list of this script's processes | ✅ `[["wLZHl8ft_il4iKtm", true]]` |
| proc.stop | stopped it | ✅ `true` |
| proc.status | asked about it again: a stopped process is forgotten | ✅ `"not_found"` |
| proc.stop | stopped a process that was never started | ✅ `"not_found"` |

- ✅ questions put to you during this scene: expected 0, got 0


## 5. Scripts (scripts)

Every scene here is itself a script started with scripts.run. This one runs a second script, sdk_child.py: with arguments, by another of its functions, and several at once in the background — collecting their results and stopping one that takes too long. Script: demos/tour/scripts/sdk_scripts.py.


| method | what the script did | what came back |
|---|---|---|
| scripts.run | ran sdk_child.py with keyword arguments word="ho", times=3 | ✅ `"ho ho ho"` |
| scripts.run | ran another function of it, entry="who": it works under the same approval mode and can use the SDK itself | ✅ `"yolo / a note left for the child"` |
| scripts.run | a script that is not there | ✅ `"not_found"` |
| scripts.run | a function that is not an entry (it does not take sdk) | ✅ `"unavailable"` |
| scripts.run | a file outside the scripts folder | ✅ `"invalid_argument"` |
| scripts.list | listed the scripts; looked up sdk_child.py | ✅ `[["workspace", ["main", "who", "wait", "stumble"], ""]]` |
| scripts.run | started four runs in the background with wait=False: each answers at once with its own id | ✅ `[true, true, true, true, 4]` |
| scripts.collect | only looked at the 10-second one (timeout=0) | ✅ `"running"` |
| scripts.stop | stopped the 10-second one | ✅ `["cancelled", false, "cancelled"]` |
| scripts.collect | waited for everything still out, and collected it: the three quick ones, in the order they were started | ✅ `[["done", "a a"], ["done", "b b"], ["done", "c c"]]` |
| scripts.collect | collected the first again: a result is handed over once | ✅ `"not_found"` |
| scripts.collect | a background run that fails (it reads a missing file): its report says why | ✅ `["failed", false, "not_found"]` |
| scripts.stop | stopped a run that does not exist | ✅ `"not_found"` |
| scripts.collect | nothing is left to collect | ✅ `[]` |

- ✅ questions put to you during this scene: expected 0, got 0


## 6. Settings and secrets (config, secrets)

A script has no settings of its own, so the plugin tour_vault plays the owner of two: a plain greeting and a secret token. Anyone may read the greeting; the token's real value goes to tour_vault alone. The script also tries three changes it must not make by itself. Script: demos/tour/scripts/sdk_settings.py.


| method | what the script did | what came back |
|---|---|---|
| config.read | a script's own settings: it has none | ✅ `{}` |
| config.read | another plugin's setting, tour_vault.greeting | ✅ `"hello"` |
| config.read | one of Second Brain's own, floor.max_download_mb | ✅ `200` |
| config.read | a setting nobody declared | ✅ `"not_found"` |
| config.read | tour_vault read all of its own: the secret shows as a stand-in, even to its owner | ✅ `{"greeting": "hello", "secret_token": "<secret:tour_vault.secret_token>"}` |
| config.read | this script read tour_vault's secret: a stand-in, never the value | ✅ `"<secret:tour_vault.secret_token>"` |
| config.write | tour_vault changed its own greeting and read it back | ✅ `"good morning"` |
| config.write | this script changed tour_vault's greeting (another's setting needs approval; yolo allows it) | ✅ `"changed by a script"` |
| config.write | a setting nobody declared | ✅ `"not_found"` |
| config.write | tried to set the approval mode by writing the setting behind it | ✅ `"never"` |
| config.write | tried to put itself on the list of sites that need no approval | ✅ `"never"` |
| config.write | tried to move the workspace: only you may say yes, even in yolo mode, and you said no | ✅ `"refused"` |
| config.read | the workspace setting is unchanged | ✅ `""` |
| secrets.reveal | this script asked for tour_vault's secret in plain text | ✅ `"never"` |
| secrets.reveal | tour_vault revealed it to itself and compared: the real value, and not a wrong guess | ✅ `[true, false]` |
| secrets.reveal | asked to reveal a setting whose name does not start with secret_ | ✅ `"invalid_argument"` |

What you were asked during this scene, and what the frontend plugin answered for you:

| the question | kind | the answer given |
|---|---|---|
| Move the workspace to '/tmp/elsewhere' | approval: Allow once / Deny once | `"no"` |

- ✅ questions put to you during this scene: expected 1, got 1

Checked by the driver in the settings file:

- ✅ the greeting the script wrote, and no new workspace: expected ["changed by a script", null], got ["changed by a script", null]

## 7. Plugins (plugins)

Listing and describing plugins, checking a plugin's code before it is loaded (a good file, one that will not load, one that loads but is not trusted), and unloading, loading and reloading a running plugin. The plugin counts how often it was asked since it started, which is how a fresh start shows. Script: demos/tour/scripts/sdk_plugins.py.


| method | what the script did | what came back |
|---|---|---|
| plugins.list | listed every plugin and its state | ✅ `{"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "active", "tour_vault": …` |
| plugins.describe | asked what tour_sample offers | ✅ `[["tour_sample.hello", ["name"]]]` |
| plugins.describe | asked about a plugin that does not exist | ✅ `"not_found"` |
| plugins.validate | checked tour_sample.py: passes, and is trusted (all it does goes through the SDK) | ✅ `[true, true, []]` |
| plugins.validate | checked a plugin that opens a file by itself with open(): will not load | ✅ `[false, 1, true]` |
| plugins.validate | checked a plugin that imports sqlite3 (which opens files itself): loads, but is not trusted | ✅ `[true, false, 1]` |
| plugins.validate | validating changed nothing: no plugin 'tour_draft' appeared | ✅ `false` |
| plugins.unload | first, two calls to the running plugin | ✅ `["hello Ann (#1)", "hello Ann (#2)"]` |
| plugins.unload | unloaded tour_sample | ✅ `["pending", false, "unloaded on request"]` |
| plugins.unload | called it while unloaded | ✅ `"unavailable"` |
| plugins.load | loaded it again | ✅ `["active", true]` |
| plugins.load | called it: it answers, and its count starts again | ✅ `"hello Ann (#1)"` |
| plugins.reload | reloaded it (unload, then load, in one step) | ✅ `["active", true]` |
| plugins.reload | called it: a fresh start again | ✅ `"hello Ann (#1)"` |
| plugins.load | loaded a plugin that does not exist | ✅ `"not_found"` |

- ✅ questions put to you during this scene: expected 0, got 0

- ✅ afterwards every plugin is running again: expected {"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "act…, got {"automode": "active", "frontend": "active", "tour_objects": "active", "tour_sample": "act…

## 8. Live objects: handles and streams (stream)

Some things cannot be sent from one plugin to another: an open document, a long list still being produced. A plugin keeps such a thing and hands out a reference to it (a handle), or gives its answers a few at a time (a stream). The plugin tour_objects does both. The SDK's two methods for reading streams, stream.next and stream.close, are normally called for you by a for loop; the script uses them both ways. Script: demos/tour/scripts/sdk_objects.py.


| method | what the script did | what came back |
|---|---|---|
| handle | asked tour_objects for a notebook: a reference came back, not the notebook | ✅ `"Handle"` |
| handle | passed the reference back twice to add lines, then to read: the same notebook each time | ✅ `{"title": "shopping", "lines": ["milk", "eggs"]}` |
| handle | a second notebook is a different object | ✅ `{"title": "travel", "lines": []}` |
| handle | gave the reference to a different plugin, tour_vault: it too sees only a reference | ✅ `"Handle"` |
| stream.next | read a stream of 200 numbers to its end with a plain for loop (batches of 64) | ✅ `[200, 20100]` |
| stream.close | left a loop after the third number: the SDK closed the stream | ✅ `[1, 2, 3]` |
| stream.close | the plugin was told to stop; it had run ahead by one batch, to 64 | ✅ `[64]` |
| stream.next | called stream.next by hand for a batch of 5 | ✅ `{"items": [1, 2, 3, 4, 5], "done": false}` |
| stream.close | called stream.close by hand: the plugin stopped at 5 | ✅ `[64, 5]` |
| stream.next | asked the closed stream for more | ✅ `"unknown_handle"` |
| stream.next | asked a notebook (not a stream) for its next batch | ✅ `"invalid_argument"` |
| handle | restarted tour_objects: the old notebook reference no longer works | ✅ `"unknown_handle"` |

- ✅ questions put to you during this scene: expected 0, got 0


## 9. Approval modes (approvals)

The four methods about approval modes. Tightening (to lockdown) needs nobody's permission; loosening is your decision alone, so the script's request to go back to yolo is put to you — the frontend plugin answers for you, first no, then yes. The scene ends in the mode ask. Script: demos/tour/scripts/sdk_approvals.py.


| method | what the script did | what came back |
|---|---|---|
| approvals.modes | listed the modes: three built in, and 'auto', offered by the plugin automode | ✅ `[["lockdown", "floor"], ["ask", "floor"], ["yolo", "floor"], ["auto", "automode"]]` |
| approvals.modes | which one is marked as the current one | ✅ `["yolo"]` |
| approvals.mode | asked which mode you chose | ✅ `"yolo"` |
| approvals.in_force | asked which modes govern this script's work, and why | ✅ `[{"mode": "yolo", "why": "your setting"}]` |
| approvals.set_mode | switched to lockdown: tightening needs nobody's permission | ✅ `"lockdown"` |
| approvals.mode | asked again | ✅ `"lockdown"` |
| approvals.in_force | asked again | ✅ `[{"mode": "lockdown", "why": "your setting"}]` |
| approvals.set_mode | lockdown works: writing outside the workspace is now refused without asking | ✅ `"lockdown"` |
| approvals.set_mode | asked to go back to yolo; you said no | ✅ `"refused"` |
| approvals.mode | still lockdown | ✅ `"lockdown"` |
| approvals.set_mode | asked again; this time you said yes | ✅ `"yolo"` |
| approvals.set_mode | asked for a mode that does not exist | ✅ `"not_found"` |
| approvals.set_mode | switched from yolo to ask: tightening again, so free | ✅ `"ask"` |

What you were asked during this scene, and what the frontend plugin answered for you:

| the question | kind | the answer given |
|---|---|---|
| Switch the approval mode to yolo | approval: Allow once / Deny once | `"no"` |
| Switch the approval mode to yolo | approval: Allow once / Deny once | `"once"` |

- ✅ questions put to you during this scene: expected 2, got 2

- ✅ the settings file holds the mode the scene ended in: expected ask, got ask
- ✅ nothing was written during the lockdown: expected false, got false

## 10. Asking you (dialog)

A script may ask you a question and wait for the answer. One question of each kind is asked — words, a choice, yes or no, a number, a whole number — then two requests for a plain yes or no. The mode is ask now, so those two reach you as well. The frontend plugin gives the answers the driver prepared. Script: demos/tour/scripts/sdk_dialog.py.


| method | what the script did | what came back |
|---|---|---|
| dialog.ask | a question answered in words (type text) | ✅ `"Henry"` |
| dialog.ask | one of several choices (type choice) | ✅ `"txt"` |
| dialog.ask | yes or no (type boolean) | ✅ `false` |
| dialog.ask | a number (type number) | ✅ `1.5` |
| dialog.ask | a whole number (type integer) | ✅ `3` |
| dialog.ask | a choice without options | ✅ `"invalid_argument"` |
| dialog.ask | a default that is not a possible answer (a word for a whole number) | ✅ `"invalid_argument"` |
| dialog.approve | asked for a yes or no; you allowed it | ✅ `true` |
| dialog.approve | asked again; you said no | ✅ `false` |
| dialog.approve | asked with no reason given | ✅ `"invalid_argument"` |

What you were asked during this scene, and what the frontend plugin answered for you:

| the question | kind | the answer given |
|---|---|---|
| What is your name? | text | `"Henry"` |
| Which format? | choice | `"txt"` |
| Include the drafts? | boolean | `false` |
| Line spacing? | number | `1.5` |
| How many copies? | integer | `3` |
| Send the report to Ann? | approval: Allow once / Deny once | `"once"` |
| Send it to everyone? | approval: Allow once / Deny once | `"no"` |

- ✅ questions put to you during this scene: expected 7, got 7


## 11. Stopping and restarting the app (app)

Stopping Second Brain is always your decision: both methods ask you, whatever the approval mode. A script asks three times. After each, the driver looks at whether the floor was told to stop. (The scratch floor of this tour is not actually taken down; being told to stop is what is checked.)

**the script asks to restart — you say no**
```
DIALOG (approval)  Restart Second Brain
  user → script:sdk_app
  Restart Second Brain: 'workspace:script:sdk_app' wants app.restart
  [Allow once]  [Deny once]
  -> frontend answers: 'no'
```
- result: `refused: refused`

- ✅ app.restart, refused: the script is told so: expected refused: refused, got refused: refused
- ✅ nothing was told to stop: expected false, got false

**the script asks to shut down — you allow it**
```
DIALOG (approval)  Shut down Second Brain
  user → script:sdk_app
  Shut down Second Brain: 'workspace:script:sdk_app' wants app.shutdown
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `Shutting down.`

- ✅ app.shutdown, allowed: expected Shutting down., got Shutting down.
- ✅ the floor was told to stop, and not to start again: expected [true, false], got [true, false]

**the script asks to restart — this time you allow it**
```
DIALOG (approval)  Restart Second Brain
  user → script:sdk_app
  Restart Second Brain: 'workspace:script:sdk_app' wants app.restart
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `Restarting.`

- ✅ app.restart, allowed: expected Restarting., got Restarting.
- ✅ the floor was told to stop and start again: expected [true, true], got [true, true]

## 12. Was every built-in method called?

The floor itself is asked for the list of its built-in methods. Beside it the driver lays two lists of its own: the calls the floor really received from the tour's scripts (and from the tour plugins working for them) that were carried out, and the methods that have a row in the tables above. A built-in missing from either fails the tour. (Fewer calls were carried out than received because many were refused or failed on purpose: those are the rows showing a code.)


| capability | methods | calls the floor received | carried out |
|---|---|---|---|
| app | restart, shutdown | 3 | 2 |
| approvals | in_force, mode, modes, set_mode | 12 | 10 |
| config | read, write | 17 | 12 |
| dialog | approve, ask | 10 | 7 |
| fs | delete, exists, list, mkdir, move, read, read_bytes, search, stat, temp, write, write_bytes | 67 | 54 |
| info | describe, list | 4 | 3 |
| log | debug, error, info, warning | 5 | 5 |
| net | http | 15 | 11 |
| paths | get | 15 | 14 |
| plugins | describe, list, load, reload, unload, validate | 12 | 10 |
| proc | run, start, status, stop | 12 | 7 |
| scripts | collect, list, run, stop | 18 | 13 |
| secrets | reveal | 4 | 2 |
| stream | close, next | 14 | 12 |

- ✅ built-in methods never called successfully: expected [], got []
- ✅ built-in methods without a row in the tables: expected [], got []

**47 of 47 built-in methods called** (208 calls in all).

# Part 3 — the rest of the kernel

The "floor" is the part of Second Brain that loads plugins, passes calls between them and decides what needs your approval. This part shows what it does when things change or go wrong: each chapter starts a real floor on an empty scratch folder, does something to it, and checks the result. Plugins whose names start with `k_` are tiny ones written for these chapters.

## 1. Load order

A plugin can say it *requires* something another plugin provides. Here `k_db` provides "db", and two plugins require it: `k_report` and `k_audit` (whose name sorts before `k_db`, to show the alphabet plays no part). All three files are there when the floor starts. The floor must start `k_db` first, stop the other two before it stops `k_db`, and bring them back when `k_db` returns.

**The floor starts with all three files in place.**


| plugin | state | the floor's note |
|---|---|---|
| k_audit | active | — |
| k_db | active | — |
| k_report | active | — |

- ✅ all three are running: expected {"k_audit": "active", "k_db": "active", "k_report": "active"}, got {"k_audit": "active", "k_db": "active", "k_report": "active"}
- ✅ k_db was started first (from the floor's log): expected loaded k_db (process, workspace), got loaded k_db (process, workspace)

**report.title — which k_report read from db while it was starting**
- result: `value of title` — nobody was asked
- ✅ report.title — which k_report read from db while it was starting: expected ✓, got ✓

**You unload `k_db`.**


| plugin | state | the floor's note |
|---|---|---|
| k_audit | pending | waiting for 'db' (provided by 'k_db', which is pending) |
| k_db | pending | unloaded on request |
| k_report | pending | waiting for 'db' (provided by 'k_db', which is pending) |

- ✅ nothing that needs db is left running: expected {"k_audit": "pending", "k_db": "pending", "k_report": "pending"}, got {"k_audit": "pending", "k_db": "pending", "k_report": "pending"}
- ✅ k_db was the last of the three to stop (from the floor's log): expected unloaded k_db, got unloaded k_db
- ✅ both dependents were stopped before it: expected ["unloaded k_audit", "unloaded k_report"], got ["unloaded k_audit", "unloaded k_report"]

**report.title while db is unloaded**
- refused (`unavailable`): 'report.title' is not available to 'user': plugin 'k_report' is pending (waiting for 'db' (provided by 'k_db', which is pending)) — nobody was asked
- ✅ report.title while db is unloaded: expected ✗, got ✗

- ✅ the refusal's code: expected unavailable, got unavailable

**You load `k_db` again.**

**you ask for k_db to be loaded**
- result: `active` — nobody was asked
- ✅ you ask for k_db to be loaded: expected ✓, got ✓


| plugin | state | the floor's note |
|---|---|---|
| k_audit | active | — |
| k_db | active | — |
| k_report | active | — |

- ✅ the two dependents came back by themselves: expected {"k_audit": "active", "k_db": "active", "k_report": "active"}, got {"k_audit": "active", "k_db": "active", "k_report": "active"}

**report.title again**
- result: `value of title` — nobody was asked
- ✅ report.title again: expected ✓, got ✓


## 2. Hot reload

The floor watches the plugin folders. When a running plugin's file is edited, it waits until the file has stopped changing, then swaps the old code for the new — no restart. Here the tour edits `k_greeter` so that it says something different.

**greeter.greet before the edit**
- result: `good morning` — nobody was asked
- ✅ greeter.greet before the edit: expected ✓, got ✓

- ✅ the old answer: expected good morning, got good morning

**The file is edited: "good morning" becomes "good evening". Nobody tells the floor.**

**greeter.greet after the edit**
- result: `good evening` — nobody was asked
- ✅ greeter.greet after the edit: expected ✓, got ✓

- ✅ the new answer: expected good evening, got good evening
- ✅ the floor noticed by itself within 10 seconds: expected yes, got yes
- it took 0.6 seconds (the tour's floor looks at the folders every 0.2 s; the app looks once a second)
- ✅ k_greeter is running: expected active, got active

## 3. Broken plugins

Before any plugin runs, the floor reads its code. Three faulty plugins sit beside a healthy one: `k_syntax` has a typing mistake (a missing colon), `k_opens` opens a file directly with `open()` instead of going through the floor, and `k_hides` keeps `sdk.fs` in a variable and calls through it, so the floor could not tell what the call is. None of them may run, each must get a reason its author can act on, and the healthy plugin must not notice.


| plugin | what is wrong with it |
|---|---|
| k_syntax | `def hello(self, sdk) -> str` — the colon at the end of the line is missing |
| k_opens | `return open(path).read()` — reads a file behind the floor's back |
| k_hides | `files = sdk.fs` then `files.write(path, "x")` — the floor can't tell which call this is |

**The floor starts with all four files in place.**


| plugin | state | the floor's note |
|---|---|---|
| k_syntax | failed | k_syntax.py:8: syntax error: expected ':' |
| k_opens | failed | k_opens.py: refused by the validator: k_opens.py:9: open() reaches files directly; use sdk.fs.read / sdk.fs.write instead |
| k_hides | failed | k_hides.py:9: use 'sdk.fs.<method>(...)' directly; the floor must see which method is called |
| k_healthy | active | — |

- ✅ the three faulty plugins are marked failed, the healthy one runs: expected {"k_healthy": "active", "k_hides": "failed", "k_opens": "failed", "k_syntax": "failed"}, got {"k_healthy": "active", "k_hides": "failed", "k_opens": "failed", "k_syntax": "failed"}
- ✅ the reason given for k_syntax mentions "syntax error": expected yes, got yes
- ✅ the reason given for k_opens mentions "open": expected yes, got yes
- ✅ the reason given for k_hides mentions "sdk": expected yes, got yes

**opens.read — calling into a refused plugin**
- refused (`unavailable`): 'opens.read' is not available to 'user' — nobody was asked
- ✅ opens.read — calling into a refused plugin: expected ✗, got ✗

- ✅ the refusal's code: expected unavailable, got unavailable

**healthy.ping**
- result: `pong` — nobody was asked
- ✅ healthy.ping: expected ✓, got ✓

**The missing colon in `k_syntax` is put back.**

- ✅ the mended plugin loads by itself: expected yes, got yes

**syntax.hello**
- result: `hello` — nobody was asked
- ✅ syntax.hello: expected ✓, got ✓


## 4. A plugin that waits to be asked

A plugin can say `autoload = False`: the floor knows about it but does not start it until someone asks. `k_later` is one.


| plugin | state | the floor's note |
|---|---|---|
| k_later | pending | not loaded at startup (it says autoload = False); load it with plugins.load |

- ✅ at startup it is known but not running: expected pending, got pending
- ✅ the floor's note says why: expected yes, got yes

**later.hello before loading**
- refused (`unavailable`): 'later.hello' is not available to 'user': plugin 'k_later' is pending (not loaded at startup (it says autoload = False); load it with plugins.load) — nobody was asked
- ✅ later.hello before loading: expected ✗, got ✗

- ✅ the refusal's code: expected unavailable, got unavailable

**you ask for k_later to be loaded**
- result: `active` — nobody was asked
- ✅ you ask for k_later to be loaded: expected ✓, got ✓

- ✅ now it is running: expected active, got active

**later.hello after loading**
- result: `here now` — nobody was asked
- ✅ later.hello after loading: expected ✓, got ✓


## 5. A plugin that crashes

Each plugin from your workspace runs in a separate process of its own, so that when it falls over it falls alone. `k_fragile` has a method that kills its own process in the middle of a call. `k_leans` requires `k_fragile`; `k_bystander` has nothing to do with either. (`k_fragile` uses code the floor can't see into, so loading it needs your yes — the frontend plugin, playing you, gives it.)

**you ask for k_fragile to be loaded**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user
  Run code Second Brain can't see inside: 'user' wants load k_fragile
    'k_fragile' uses platform; what that does is not checked
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `active`
- ✅ you ask for k_fragile to be loaded: expected ✓?, got ✓?

- ✅ all three are running: expected {"k_bystander": "active", "k_fragile": "active", "k_leans": "active"}, got {"k_bystander": "active", "k_fragile": "active", "k_leans": "active"}

**fragile.ok**
- result: `still here` — nobody was asked
- ✅ fragile.ok: expected ✓, got ✓

**fragile.crash — the plugin's process dies mid-call**
- refused (`box_exited`): 'k_fragile' is not running: it exited with code 3 — nobody was asked
- ✅ fragile.crash — the plugin's process dies mid-call: expected ✗, got ✗

- ✅ the caller is told the plugin's process ended: expected box_exited, got box_exited
- ✅ the message says how it ended: expected yes, got yes

| plugin | state | the floor's note |
|---|---|---|
| k_bystander | active | — |
| k_fragile | failed | 'k_fragile' is not running: it exited with code 3 |
| k_leans | pending | waiting for 'fragile' (provided by 'k_fragile', which is failed) |

- ✅ k_fragile is marked failed; k_leans, which requires it, was unloaded and waits; k_bystander runs on: expected {"k_bystander": "active", "k_fragile": "failed", "k_leans": "pending"}, got {"k_bystander": "active", "k_fragile": "failed", "k_leans": "pending"}

**bystander.ping**
- result: `pong` — nobody was asked
- ✅ bystander.ping: expected ✓, got ✓

**you ask for k_fragile to be loaded again**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user
  Run code Second Brain can't see inside: 'user' wants load k_fragile
    'k_fragile' uses platform; what that does is not checked
  [Allow once]  [Deny once]
  -> frontend answers: 'once'
```
- result: `active`
- ✅ you ask for k_fragile to be loaded again: expected ✓?, got ✓?

- ✅ k_fragile is back, and k_leans with it: expected {"k_bystander": "active", "k_fragile": "active", "k_leans": "active"}, got {"k_bystander": "active", "k_fragile": "active", "k_leans": "active"}

**leans.hello**
- result: `leaning on fragile` — nobody was asked
- ✅ leans.hello: expected ✓, got ✓


## 6. A call that takes too long

A plugin can say how long one call into it may run. `k_slow` says `timeout = 1` (one second) and has a method that sleeps for as long as it is told. A three-second sleep must be cut off after about one second, and the stuck process stopped.

**slow.nap(0.1) — well within the limit**
- result: `0.1` — nobody was asked
- ✅ slow.nap(0.1) — well within the limit: expected ✓, got ✓

**slow.nap(3) — three times the limit**
- refused (`timeout`): k_slow: slow.nap ran longer than 1s, so the box was stopped — nobody was asked
- ✅ slow.nap(3) — three times the limit: expected ✗, got ✗

- ✅ the refusal's code: expected timeout, got timeout
- ✅ the call was cut off after about one second, not three: expected yes, got yes
- the caller waited 1.0 seconds

| plugin | state | the floor's note |
|---|---|---|
| k_slow | failed | 'k_slow' is not running: slow.nap ran longer than 1s, so the box was stopped |
| k_bystander | active | — |

- ✅ k_slow's process was stopped and the plugin marked failed: expected failed, got failed
- ✅ the floor's note says why: expected yes, got yes

**bystander.ping**
- result: `pong` — nobody was asked
- ✅ bystander.ping: expected ✓, got ✓

**you ask for k_slow to be loaded again**
- result: `active` — nobody was asked
- ✅ you ask for k_slow to be loaded again: expected ✓, got ✓

**slow.nap(0.1) on the fresh process**
- result: `0.1` — nobody was asked
- ✅ slow.nap(0.1) on the fresh process: expected ✓, got ✓


## 7. Too many callers at once

One plugin may run at most 128 calls at the same time; a caller beyond that is turned away at once with the code "busy" (which means: try again), instead of queueing without end. Here 200 callers arrive at the same moment, each asking `k_slow` for a 0.3-second nap.


| callers | served | turned away as "busy" | anything else | seconds |
|---|---|---|---|---|
| 200 | 128 | 72 | 0 | 0.5 |

- ✅ every caller was either served or told "busy": expected 200, got 200
- ✅ nothing else went wrong: expected [], got []
- ✅ some were served, and never more than 128 at once: expected yes, got yes
- ✅ some were turned away: expected yes, got yes
- ✅ k_slow is still running afterwards: expected active, got active

**slow.nap(0) after the rush**
- result: `0` — nobody was asked
- ✅ slow.nap(0) after the rush: expected ✓, got ✓


## 8. Code the floor can't see into, at startup

`fancy` uses `packaging`, a library from outside Python's standard library, so the floor cannot check everything it does and needs your yes before running it. At startup nobody has asked for anything yet, so the floor must not put a question on your screen: it holds the plugin back and says so. When you ask for it to be loaded, you are asked once; and if you answer "Always allow packaging", the next start loads it without a word.


| plugin | state | the floor's note |
|---|---|---|
| fancy | pending | needs your approval: load fancy (Run code Second Brain can't see inside: 'fancy' uses packaging; what that does is not checked), and nobody was there to give it |
| frontend | active | — |
| helper | active | — |

- ✅ fancy is held back at startup; the other two run: expected {"fancy": "pending", "frontend": "active", "helper": "active"}, got {"fancy": "pending", "frontend": "active", "helper": "active"}
- ✅ the floor's note says it needs your approval: expected yes, got yes
- ✅ dialogs shown during startup: expected 0, got 0

**you ask for fancy to be loaded, and answer "Always allow packaging"**
```
DIALOG (approval)  Run code Second Brain can't see inside
  user
  Run code Second Brain can't see inside: 'user' wants load fancy
    'fancy' uses packaging; what that does is not checked
  [Allow once]  [Always allow packaging]  [Deny once]  [Always deny packaging]
  -> frontend answers: 'always'
```
- result: `active`
- ✅ you ask for fancy to be loaded, and answer "Always allow packaging": expected ✓?, got ✓?

- ✅ you were asked exactly once: expected 1, got 1
- ✅ the button's words: for code, just the library: expected Always allow packaging, got Always allow packaging
- ✅ the library is now on your list of allowed libraries (floor.standing, under "code"): expected ["packaging"], got ["packaging"]

**fancy.newer("1.2", "1.10")**
- result: `1.10` — nobody was asked
- ✅ fancy.newer("1.2", "1.10"): expected ✓, got ✓

**The floor is stopped and started again on the same data.**


| plugin | state | the floor's note |
|---|---|---|
| fancy | active | — |
| frontend | active | — |
| helper | active | — |

- ✅ fancy loaded by itself this time: expected {"fancy": "active", "frontend": "active", "helper": "active"}, got {"fancy": "active", "frontend": "active", "helper": "active"}
- ✅ dialogs shown during this startup: expected 0, got 0

**helper.newest — helper calling into fancy, now without a question**
- result: `1.10` — nobody was asked
- ✅ helper.newest — helper calling into fancy, now without a question: expected ✓, got ✓


## 9. Dialogs with two answerers

A question for you can appear in more than one place at once — the app's window and a terminal, say. The floor takes the first answer and tells every other place to take the question down, so that a stale dialog is not left on a screen. Two runs: in the first the `frontend` plugin answers at once while a slow terminal stand-in is still waiting; in the second a quick terminal answers while a slow plugin (`k_slowfront`, which would say no after 2 seconds) is still thinking.

**helper.save outside the workspace — frontend says "Allow once" at once; the terminal would say no after 3 s**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-pry9_1ca/outside/first/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-pry9_1ca/outside/first/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-pry9_1ca/outside/first]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-pry9_1ca/outside/first]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ helper.save outside the workspace — frontend says "Allow once" at once; the terminal would say no after 3 s: expected ✓?, got ✓?

- ✅ the terminal was shown the same dialog: expected ["d49"], got ["d49"]
- ✅ the terminal was told to take that dialog down: expected ["d49"], got ["d49"]
- ✅ the call did not wait for the slow terminal: expected yes, got yes
- ✅ the file was written (the first answer, a yes, is the one that counted): expected true, got true

**helper.save again, on a second floor — the terminal says "Allow once" at once; k_slowfront would say no after 2 s**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-mg56fbx5/outside/second/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-mg56fbx5/outside/second/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-mg56fbx5/outside/second]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-mg56fbx5/outside/second]
  -> the terminal answers: 'once'
```
- result: `15`
- ✅ helper.save again, on a second floor — the terminal says "Allow once" at once; k_slowfront would say no after 2 s: expected ✓?, got ✓?

- ✅ the terminal was shown one dialog: expected 1, got 1
- ✅ the call did not wait for the slow plugin: expected yes, got yes
- ✅ the file was written (the terminal's yes counted, not the plugin's later no): expected true, got true
- ✅ k_slowfront was told to take that dialog down: expected ["d50"], got ["d50"]

## 9 (continued). A dialog nobody answers

If you are away, a question must not wait for ever and must never count as a yes. The floor normally waits 5 minutes; for this chapter the wait is set to 1 second. The only answerer is a terminal stand-in that shows the question and never answers.

**helper.save outside the workspace, with nobody answering**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-enmhs4bx/outside/unanswered/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-enmhs4bx/outside/unanswered/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-enmhs4bx/outside/unanswered]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-enmhs4bx/outside/unanswered]
  -> no answer; after 1 second the floor stops waiting
```
- refused (`unattended`): 'workspace:helper' needs your approval for fs.write (Change files outside the workspace: /tmp/sb-tour-enmhs4bx/outside/unanswered/a.txt is not in a folder you allowed), and nobody answered
- ✅ helper.save outside the workspace, with nobody answering: expected ✗?, got ✗?

- ✅ the terminal was shown the question: expected 1, got 1
- ✅ the request was refused for want of an answer: expected unattended, got unattended
- ✅ the floor gave up after about 1 second: expected yes, got yes
- the caller waited 1.0 seconds
- ✅ nothing was written: expected false, got false
- ✅ the terminal was told to take the question down: expected ["d51"], got ["d51"]

**helper.count — the floor is not stuck**
- result: `3` — nobody was asked
- ✅ helper.count — the floor is not stuck: expected ✓, got ✓


## 10. Ten approvals at once

10 requests that each need your approval arrive at the same moment (10 saves into 10 different folders outside the workspace). You are one person, so the floor must show the dialogs one at a time, wait for each answer, and not get stuck. `frontend` records each dialog it answers, and the tour counts how many dialogs are open at any moment.


| requests | dialogs frontend answered | most dialogs open at once | files written | seconds |
|---|---|---|---|---|
| 10 | 10 | 1 | 10 | 0.2 |

- ✅ every request was asked about: expected 10, got 10
- ✅ each dialog was about a different folder: expected 10, got 10
- ✅ never more than one dialog open at a time: expected 1, got 1
- ✅ every request went through: expected [], got []
- ✅ every file was written: expected 10, got 10
- ✅ it all finished within a few seconds: expected yes, got yes

## 11. Calls nested too deep

Plugins may call each other, but only 8 deep: a longer chain of calls is cut, so two plugins that call each other for ever cannot hang the app. `k_ping` and `k_pong` do exactly that. `k_tick` and `k_tock` also call each other, but count down and stop: `tick.down(n)` makes a chain n plugins long.

**tick.down(8) — a chain 8 plugins long, the longest allowed**
- result: `done` — nobody was asked
- ✅ tick.down(8) — a chain 8 plugins long, the longest allowed: expected ✓, got ✓

**tick.down(9) — one more**
- refused (`too_deep`): calls nested more than 8 plugins deep: user → k_tick → k_tock → k_tick → k_tock → k_tick → k_tock → k_tick → k_tock → k_tick — nobody was asked
- ✅ tick.down(9) — one more: expected ✗, got ✗

- ✅ the refusal's code: expected too_deep, got too_deep

**ping.hit(1) — ping and pong calling each other without end**
- refused (`too_deep`): calls nested more than 8 plugins deep: user → k_ping → k_pong → k_ping → k_pong → k_ping → k_pong → k_ping → k_pong → k_ping — nobody was asked
- ✅ ping.hit(1) — ping and pong calling each other without end: expected ✗, got ✗

- ✅ the refusal's code: expected too_deep, got too_deep
- ✅ it was refused promptly rather than hanging: expected yes, got yes
- ✅ all four plugins are still running: expected {"k_ping": "active", "k_pong": "active", "k_tick": "active", "k_tock": "active"}, got {"k_ping": "active", "k_pong": "active", "k_tick": "active", "k_tock": "active"}

**tick.down(3) afterwards**
- result: `done` — nobody was asked
- ✅ tick.down(3) afterwards: expected ✓, got ✓


## 12. Restart

What you decided must outlast the app being closed: the approval mode you chose, the folders you said plugins may always write in, and the commands you said may never run — kept per capability method, for every plugin. Here you give one "always allow" and one "always deny" answer, the floor is stopped and started again on the same data, and the same two requests are made again. Then you choose lockdown, and the floor is restarted once more.

**helper.save into a folder outside the workspace, answered "Always allow fs.write: <that folder>"**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-qlzxp_su/outside/kept/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-qlzxp_su/outside/kept/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-qlzxp_su/outside/kept]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-qlzxp_su/outside/kept]
  -> frontend answers: 'always'
```
- result: `15`
- ✅ helper.save into a folder outside the workspace, answered "Always allow fs.write: <that folder>": expected ✓?, got ✓?

**helper.run: mkdir, answered "Always deny proc.run: mkdir"**
```
DIALOG (approval)  Run a command
  user → helper
  Run a command: 'workspace:helper' wants proc.run
    argv: ['mkdir', '/tmp/sb-tour-qlzxp_su/outside/made']
    timeout: 120.0
    mkdir /tmp/sb-tour-qlzxp_su/outside/made
  [Allow once]  [Always allow proc.run: mkdir]  [Deny once]  [Always deny proc.run: mkdir]
  -> frontend answers: 'never'
```
- refused (`refused`): you chose to always deny proc.run: mkdir, so 'workspace:helper' may not proc.run
- ✅ helper.run: mkdir, answered "Always deny proc.run: mkdir": expected ✗?, got ✗?

**First restart.**

- ✅ the plugins are running again: expected {"frontend": "active", "helper": "active"}, got {"frontend": "active", "helper": "active"}

| setting | value after the restart |
|---|---|
| floor.approval_mode | (never set: the default, ask) |
| floor.standing | {"fs.write": {"allow": ["/tmp/sb-tour-qlzxp_su/outside/kept"], "deny": []}, "proc.run": {"allow": [], "deny": ["mkdir"]}… |

- ✅ the folder is still on your list (fs.write's allow list): expected ["/tmp/sb-tour-qlzxp_su/outside/kept"], got ["/tmp/sb-tour-qlzxp_su/outside/kept"]
- ✅ the denial is still on your list (proc.run's deny list): expected ["mkdir"], got ["mkdir"]
- ✅ the mode in force (none was ever chosen, so the default): expected ask, got ask

**helper.save into the same folder again**
- result: `15` — nobody was asked
- ✅ helper.save into the same folder again: expected ✓, got ✓

**helper.run: mkdir again**
- refused (`refused`): 'workspace:helper' may not proc.run: you chose to always deny the command 'mkdir' — nobody was asked
- ✅ helper.run: mkdir again: expected ✗, got ✗

- ✅ the folder mkdir would have made does not exist: expected false, got false

**helper.save into a different folder — asked, as before**
```
DIALOG (approval)  Change files outside the workspace
  user → helper
  Change files outside the workspace: 'workspace:helper' wants fs.write
    path: '/tmp/sb-tour-qlzxp_su/outside/other/a.txt'
    data: 'saved by helper'
    mode: 'overwrite'
    /tmp/sb-tour-qlzxp_su/outside/other/a.txt is not in a folder you allowed
  [Allow once]  [Always allow fs.write: /tmp/sb-tour-qlzxp_su/outside/other]  [Deny once]  [Always deny fs.write: /tmp/sb-tour-qlzxp_su/outside/other]
  -> frontend answers: 'once'
```
- result: `15`
- ✅ helper.save into a different folder — asked, as before: expected ✓?, got ✓?

**You choose lockdown (tightening is free), and the floor is restarted a second time.**

**helper.switch("lockdown")**
- result: `lockdown` — nobody was asked
- ✅ helper.switch("lockdown"): expected ✓, got ✓

- ✅ the plugins are running again: expected {"frontend": "active", "helper": "active"}, got {"frontend": "active", "helper": "active"}
- ✅ the mode in force is still lockdown: expected lockdown, got lockdown
- ✅ the setting on disk: expected lockdown, got lockdown

**helper.save into yet another folder, under lockdown**
- refused (`lockdown`): 'workspace:helper' needs approval for fs.write (Change files outside the workspace: /tmp/sb-tour-qlzxp_su/outside/third/a.txt is not in a folder you allowed), and the approval mode is lockdown (your setting): refused without asking — nobody was asked
- ✅ helper.save into yet another folder, under lockdown: expected ✗, got ✗

- ✅ the refusal's code: expected lockdown, got lockdown

**helper.save into the folder you always allowed — your own rule still holds under your own lockdown**
- result: `15` — nobody was asked
- ✅ helper.save into the folder you always allowed — your own rule still holds under your own lockdown: expected ✓, got ✓


## 13. Speed

Two figures, to compare from one run of the tour to the next. They are information, not a test: only very loose bounds are checked, so that a slow machine does not fail the tour. `k_echo` runs in its own process, like every workspace plugin, so each call crosses from the floor to that process and back.

- ✅ k_echo runs in its own process: expected process, got process

**1,000 trivial calls, one after another** (each sends a number and gets it back):


| calls | median | 95 in 100 were faster than | slowest |
|---|---|---|---|
| 1,000 | 1.08 ms | 2.59 ms | 5.18 ms |

- ✅ every call returned the number it was sent: expected [], got []
- ✅ sanity: the median call takes under 50 ms: expected yes, got yes

**64 callers at once**, each making 5 calls that wait 50 ms inside the plugin:


| calls | seconds | calls per second | one after another would take |
|---|---|---|---|
| 320 | 0.58 | 548 | 16 s |

- ✅ every call came back: expected 320, got 320
- ✅ sanity: the calls overlapped (faster than one after another): expected yes, got yes

# Summary

471 checks, 0 failed.

Ran in 34 seconds.
