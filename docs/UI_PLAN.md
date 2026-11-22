*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# Frontends and dialogs — the plan (2026-11-21)

**Status, 2026-11-21:** built — `@dialog` (named so, not `@frontend`),
floor/dialogs.py (broadcast, first answer, cancel, five-minute timeout),
approvals as dialogs, `sdk.dialog.ask` / `approve`, and the attributes
`autoload`, `subprocess`, `timeout`, `memory_mb`. Every running
`@dialog` plugin answers, with no yes from the person and even for its own
requests (Henry accepted that risk). The approval mode is kept in the
settings. Also built (Henry's decision, 2026-11-21 16:31): every plugin has
provenance (any chain but the floor's own may ask); the modes decide each
approval (§4); the tighten-only `min_approval_mode` attribute (§9, named so by Henry); a "silence"
answer on approval dialogs that puts the plugin on `floor.silenced_plugins`.
§8 and §9 are history now. Where this file and the code disagree, the code is right.

What the kernel needs of a frontend, in your words: (a) who is taking the
action, and (b) is there something that can answer a dialog. Nothing about
transports, polling or an event bus. This plan builds exactly that.

## 1. One decorator, not two

Your two definitions — *a frontend answers dialogs* and *a frontend gives a
call the person's provenance* — turn out to be one thing seen from two
sides, so one decorator covers both:

```python
from secondbrain import Plugin, frontend

class Telegram(Plugin):
    name = "telegram"

    @frontend
    def dialog(self, sdk, dialog: dict):
        """Put a dialog to the person on this channel; return their answer, or None if nobody is there."""
        ...
```

- **A plugin with an `@frontend` method is a frontend.** That one method is
  the dialog channel; its presence is what makes the plugin the person's
  voice. There is no class-level decorator and no new plugin type: the
  manifest reads the mark, the box checks the code has it, the registry
  lists it — the same path as `@approval_mode`.
- Why the two definitions coincide: a plugin that answers dialogs for the
  person must be speaking for that person, so it is a frontend; and a
  frontend whose work can never be asked about (it can show no dialog) might
  as well be a timer — its work is unattended. A transport that truly cannot
  show dialogs still declares the method and returns None, which means
  "nobody here".
- Not cutting a corner: provenance still needs the kernel's own bookkeeping
  (§3), but it hangs off this one mark rather than a second one.

## 2. Dialogs, the primitive

One shape for every purpose, from the floor's approvals to a plugin asking
for a city name:

```
{
  "id": "d7f3…",                           # unique; names the dialog in a cancel
  "kind": "approval" | "input" | "cancel",
  "title": "Change files outside the workspace",
  "body": "'workspace:notes' wants fs.write\n  path: /home/me/docs/x.md\n  …",
  "type": "choice" | "boolean" | "text" | "number" | "integer",
  "options": [{"answer": "once", "label": "Allow once"},
              {"answer": "always", "label": "Always allow /home/me/docs"},
              {"answer": "no", "label": "Deny"}],      # for choice
  "default": null,
  "detail": { … }                          # an approval's full question data (who, chain, args, always)
}
```

- The frontend returns the answer: one of the options' `answer` values,
  a bool, text, or a number; **None** means "nobody is here" (not an
  answer). A `cancel` dialog carries only `id` and asks the frontend to
  take that dialog down; its return is ignored.
- Where dialogs come from: the policy (`kind="approval"`), and a new
  syscall for plugins, `sdk.dialog.ask(title, body, type="text",
  options=None, default=None)` (`kind="input"`), free for attended work
  and refused for the rest, like the old `ui.ask`. Your earlier idea of a
  plugin asking permission directly is `sdk.dialog.approve(reason)`: a
  choice dialog with Allow / Deny, answered as a bool, granting nothing.
- **Every frontend, first answer wins.** The floor sends the dialog to every
  enabled frontend at once (one thread each; boxes serve calls
  concurrently), takes the first real answer, and sends `cancel` to the
  rest. A frontend that cannot interrupt its own input (a terminal) shows
  "answered elsewhere" the next time it gets the chance. 300 seconds with no
  answer, or every frontend answering None, is a refusal.
- The floor writes the title and body of an approval; a frontend renders
  them however it can — buttons, or a numbered list in plain text. Dialogs
  carry no markup.

## 3. Provenance and attendance

- **A chain starts at the person when an enabled frontend starts it.** A
  request a frontend's box makes on its own — not while serving a call — is
  rooted `user` and names the frontend: `user:telegram → agent → notes`.
  Every other root stays as it is: `floor` (startup, the watcher), `plugin`
  (a plugin's own thread, a timer). Nothing else can root a chain at the
  person.
- **Attended** means: the chain is rooted at the person *and* some frontend
  answers. Unattended work — a timer's, the floor's — never raises a dialog,
  whatever frontends exist; that is the old app's rule, kept.
- **Enabling a frontend is person-only**, like switching to yolo: bundled
  frontends are enabled as they load; a workspace or installed one waits
  as pending with "needs your approval" until a person says yes through a
  frontend that is already enabled. So the agent cannot write a plugin that
  speaks for the user. The enabled set lives in memory, like the mode.

## 4. The whole approval flow, wired

For a call whose verdict is *ask*:

1. **Person-only questions** (switching to yolo or a plugin mode, enabling a
   frontend) skip step 2.
2. **The approval mode:** lockdown → refused; yolo → allowed if the chain is
   rooted at the person, else refused; a plugin mode → its method is called
   with the question's data: True allows, False refuses, None falls through
   to the person; ask → falls through.
3. **The person:** if the chain is not rooted at the person → refused
   (`unattended`). Otherwise the floor builds the approval dialog and puts
   it to every enabled frontend. `once` allows this call; `always` adds the
   folder, host, command or library to the standing list (already built:
   `policy.remember`) and allows; `no`, nobody, or the timeout refuses.

"Approve and stop asking for the rest of this turn" is not a dialog option
the floor offers: it is a mode (a turn-scoped yolo) that a conversation
plugin can provide with `@approval_mode` once turns exist. The dialog stays
the most primitive element.

## 5. The terminal is native

A plugin cannot read the terminal: `input()` is refused by the validator,
and a process box's stdin is the wire. The old app said the same ("the
kernel's REPL is deliberately still native"). So the floor keeps an internal
frontend interface with two implementations:

- **a plugin frontend** — a box with an `@frontend` method;
- **a native frontend** — a Python callable given to the floor, which is what
  `Floor(approver=...)` already is. The REPL will be floor code registering
  itself this way.

Both answer dialogs the same way; the broadcast does not care which is which.

## 6. What changes

| where | what |
|---|---|
| secondbrain/plugin.py | `@frontend` (no arguments) and `Plugin.frontend()` returning the marked method |
| secondbrain/manifest.py | read the mark: `(self, sdk, dialog)`, one per plugin, no other decorator; `Manifest.frontend` |
| secondbrain/box.py | check the code has it; run it as `dialog:` the way modes run as `mode:` |
| floor/dialogs.py (new) | the dialog shape; `Dialogs.ask(dialog) -> answer`: broadcast, first answer, cancel the rest, timeout; the native-frontend wrapper |
| floor/dispatch.py | the enabled frontends; requests from an enabled frontend's box rooted `user:<name>`; enabling is person-only |
| floor/policy.py | `check` runs §4: person-only → mode → dialog; `Chain` carries the frontend's name; `Question` → approval dialog |
| floor/syscalls/dialog.py (new) | `dialog.ask`, `dialog.approve`; free when attended |
| floor/syscalls/approvals.py | unchanged; the mode now has effect |
| floor/registry.py, lifecycle.py | `frontend` in the record and `plugins.list`; enabling at load |
| floor/run.py, main.py | `Floor(approver=...)` becomes a native frontend |
| tests | a fake frontend plugin; two frontends racing; cancel; timeout; each mode; unattended; person-only enabling; `dialog.ask` from a plugin; standing permissions through a real dialog |
| docs | POLICY.md §5–6, SDK.md, AGENT_GUIDE.md, FLOOR.md; this plan folded in |

Order: the decorator and manifest; the dialog shape and `floor/dialogs.py`
with the native frontend; provenance and enabling; the policy flow with
modes; `sdk.dialog`; docs. About a day, and everything above is testable
without a real terminal.

## 7. Decisions for you

1. One decorator, `@frontend`, on the dialog method — agreed?
2. Unattended work (timers, the floor) never raises a dialog even when a
   frontend is present — keep the old rule?
3. `sdk.dialog.ask` and `sdk.dialog.approve` in this step, or approvals
   only?

## 8. Provenance as its own flag (discussion, 2026-11-21)

Henry's five situations, against the plan:

1. A background service asks → refused. Built: a chain not rooted at the
   person is unattended.
2. A subagent asks → refused. Rule: provenance flows down a call, never to
   work a plugin starts on its own thread. A subagent plugin runs its loop on
   its own thread (or the kernel later offers a "detached" call), so its
   requests are unattended.
3. A script with a foreign library → asks. Built (`policy.code` in
   `run_script`).
4. A foreign-library plugin's capability, called by a plugin with provenance →
   asks. Built (`policy.code` on `run cap.method`, per call; "always allow
   PIL" ends it).
5. An untrusted plugin adds its own check with `sdk.approve` → fine, and
   grants nothing: the syscalls inside are still judged.

Henry's proposal: split the two meanings. `@dialog` on a method: this plugin
can answer dialogs. A plugin-level flag — `@provenance` — : this plugin's own
work counts as the person's, so it may ask (a front end; a Google OAuth
service that must ask before sending the request). Subagents never get it.

Two things found in thinking it over:

- **Provenance is not only a responsibility.** Under *ask* it only lets a
  plugin raise dialogs. Under *yolo* — "allow what the person started" — it
  is a free pass, and under any future "auto" mode that trusts attended
  work, likewise. So taking the flag must be the person's act, as enabling a
  frontend was in §3: bundled plugins have it as they load; a workspace
  plugin with the flag waits with "needs your approval". A malicious plugin
  that declares it then gains nothing it wasn't given.
- **Declare it as an attribute, not a class decorator.** The contract already
  declares facts about a plugin as plain literals (`name`, `requires`,
  `pip`, `settings`); a class decorator would be the first of its kind. A
  readable name helps with the abstractness: `acts_for_user = True` says
  what it does — this plugin's own work counts as the user's: it may ask the
  user, and the user's approval mode applies to it.

Attendance, restated: a request may raise a dialog when its chain is rooted
at a plugin with `acts_for_user` (enabled by the person) *and* some
`@dialog` plugin, or the native frontend, answers. Most plugins declare
neither; a front end declares both.

## 9. Tighten-only declarations (discussion, 2026-11-21, continued)

Henry proposed `silent` (a plugin that can never raise a dialog), `lockdown`
(everything it asks is refused), and treating the chain of provenance as
something that can be modified.

- **Opt-out instead of opt-in provenance would fail open.** If every plugin's
  own work counted as the person's unless marked `silent`, a forgotten mark
  on a subagent or a background service would let its requests reach the
  person — and, under yolo, be allowed — and a malicious plugin would simply
  leave the mark off. Forgetting an opt-in flag fails closed: no dialog,
  and an error that can say exactly what to add ("'google_auth' was working
  on its own, so nobody could be asked; a plugin that must ask you on its own
  declares acts_for_user = True").
- **Tightening, though, is safe to let any plugin declare,** and silent and
  lockdown are the same thing: "anything that would ask is refused". One
  declaration covers both and one more case: a per-plugin ceiling on the
  approval mode, `approval_mode = "lockdown" | "ask"`. The effective mode of
  a request is the strictest of the person's mode and every link in its
  chain: a subagent plugin declaring `lockdown` puts everything it does, and
  everything it calls, in lockdown; a plugin handling something sensitive
  declaring `ask` keeps yolo from waving its requests through.
- **Editing the chain: yes, by declaration only, and only to tighten.** The
  kernel applies the declarations as the chain passes each link; plugin code
  never edits the chain at run time (it could drop links to hide itself).
  Loosening stays the person's act: the global mode, and granting
  `acts_for_user`.

Other declarations worth having, each one either tightening or plain
metadata:

| declaration | meaning |
|---|---|
| `acts_for_user = True` | its own work counts as the user's; granted by the person |
| `approval_mode = "lockdown" \| "ask"` | a ceiling for everything passing through it |
| `process = True` | always run in its own process, even if bundled and trusted (containment) |
| `timeout = 30`, `memory_mb = 512` | its own limits, clamped to the floor's |
| `autoload = False` | not loaded at startup; loaded on request (a heavy model) |
| `version = "1.2.0"` | for the plugin manager and the store, later |

Nothing that loosens security, and nothing the floor can work out from the
code (provides, grants), belongs in this list.
