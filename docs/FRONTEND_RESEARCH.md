*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# What is a frontend? (research, 2026-11-21)

For the question: how does the floor show a person an approval dialog, and
how does it know a person is there? Sources: the old Second Brain
(templates/frontend_template.py, bundled/frontends/frontend_http.py,
sandbox/frontends.py, state_machine/approval.py, runtime/runtime_approvals.py,
events/event_bus.py) and the DeepSeek Harness (packages/interaction/*,
packages/client/ui-approval, packages/api/remotes).

## 1. What the old Second Brain called a frontend

"A frontend is a transport: a terminal, a chat network, a socket, an HTTP
surface." It was a plugin family with five entry points — `start`, `poll`,
`stop`, `render`, `session_key` — and one defining property, stated in
sandbox/frontends.py: *a frontend is the only family that acts for a person.
Everything else asks the kernel to do something on its own account; a
frontend says "someone typed this", and the kernel believes it.* So "which
frontend is asking?" was the whole security question, answered by a one-shot
token parked at the box's opening ("the desk").

The two halves:

- **Inbound**, as SDK requests: `submit_text`, `submit_attachment`,
  `submit_action(key, action_type, payload)` (the typed actions),
  `cancel`, `resolve(key, value, request_id)` (answer a dialog),
  `attended(key, present)`, `bind`.
- **Outbound**, one call the kernel makes on the frontend:
  `render(session_key, kind, payload)`, with about fifteen kinds —
  `messages`, `attachments`, `form_field`, `approval`,
  `approval_settled`, `buttons`, `error`, `typing`, `tool_status`,
  `stream_delta`, `notification`, `callable_output`, `conversation`,
  `widget`… A frontend that only rendered `messages` still worked.

**Dialogs** were one typed thing (`StateMachineApprovalRequest`): id,
title, body, `type` (boolean, string, integer, number, array, object),
`enum` with `enum_labels` paired by index, default, and the answer. An
approval was a boolean dialog whose enum carried the options (Allow once /
Always allow example.com / Deny). The kernel suspended the session on the
dialog, rendered it as `kind="approval"`, and the frontend answered with
`resolve`. **Attendance** was the frontend's word: the HTTP frontend's open
event stream meant "somebody is watching". The **event bus** carried the
"input needed" signal from the runtime to whichever frontend held the
session; it was a convenience between distant parts of one process.

Two things made it heavy. The frontend was welded to the conversation state
machine (sessions, phases, typed actions, approval frames). And a box took
one call at a time, so `start` could not block and the kernel had to drive
a `poll` loop.

## 2. What the Harness does

No frontend in the kernel. Cordis knows nothing of people. Above it:

- **user-approval**: a one-shot allow / deny seam. "Answerers" are listeners
  on an `approval/request` waterfall; the Web UI, the editor protocol and
  an auto-reviewer each register one. No answerer → `unavailable` → refused.
- **user-questions**: a richer seam for structured questions — options, a
  custom text answer, multi-select, a presentation `intent` (`approval`
  renders as reject / allow / always-allow; `plan-review` as a plan with an
  approve button). A question survives the request that asked it and can be
  answered later from another client.
- **Clients** are separate programs (web, a TUI later) that receive
  forwarded host events and call remote methods. Attendance is implicit: a
  client that claims a question is there; if none does, the wait times out.

The lesson: approvals and questions are the same machinery with different
presentation, and the kernel's only job is to route a question to whoever
can answer and fail closed when nobody can.

## 3. What our floor actually needs

Two things, and only two:

1. **A way to put a dialog to a person and get the answer back.** Approvals
   are one kind of dialog; "what is your city?" is another.
2. **Whether a person started this work.** Work the person started may ask;
   a timer's may not.

Everything else a frontend does — showing the conversation, typing
indicators, buttons, attachments, streaming — is between the frontend plugin
and the conversation and agent plugins, and never passes through the floor.
No sessions, no state machine, no event bus in the kernel.

## 4. Proposal: the frontend as a decorator role

Following the pattern you chose for approval modes — *offering is free,
choosing is guarded*:

```python
from secondbrain import Plugin, capability, frontend

class Repl(Plugin):
    name = "repl"

    @frontend
    def dialog(self, sdk, dialog: dict):
        """Show a dialog to the person at this terminal and return their answer."""
        print(dialog["title"]); print(dialog["body"])
        for o in dialog["options"]:
            print(f"  [{o['answer']}] {o['label']}")
        return input("> ")
```

- **Offering**: any plugin may carry `@frontend` on a method
  `(self, sdk, dialog)`. The manifest reads it, the box checks it, the
  registry lists it (`plugins.list` shows who offers to be a frontend).
- **Choosing**: a frontend speaks for the person, so only the person may
  enable one — the same person-only question as switching to yolo. Bundled
  frontends (the REPL) are enabled at start; a workspace frontend waits for a
  yes given through one that is already enabled.
- **Attendance**: every call an enabled frontend makes is work the person
  started — its chain is rooted `user` and names the frontend
  (`user:repl → notes → db`). Nothing else can root a chain at the person.
- **Dialogs go back the way the work came**: a question raised anywhere in a
  chain rooted at `user:repl` is put to `repl`'s dialog method. The floor
  calls it and waits (clocks paused); boxes serve calls concurrently, so a
  frontend may block in `dialog` and still be called for anything else. A
  chain with no frontend at its root is unattended: refused, never waiting.
  A dialog timeout (the old app's 300 s) ends the wait with a refusal.
- **The approver slot today** (`Floor(approver=...)`) becomes what a
  frontend plugin fills; a harness may still pass a function.

## 5. One dialog for every purpose

```
{
  "id": "...",
  "kind": "approval" | "input",
  "title": "Change files outside the workspace",
  "body": "'workspace:notes' wants fs.write\n  path: ...",     # the floor's words
  "type": "choice" | "boolean" | "text" | "number" | "integer",
  "options": [{"answer": "once", "label": "Allow once"}, {"answer": "always", "label": "Always allow /home/me/docs"}, {"answer": "no", "label": "Deny"}],
  "default": null,
  "detail": { ...the question's full data: who, chain, args, what "always" adds... }
}
```

An approval is a `choice` dialog built by the floor from the verdict. The
standing permissions are already wired: an answer of `always` adds the
folder, host, command or library to the user's list (`policy.remember`)
and the call goes ahead; only the labels change. "Approve and stop asking"
is an approval-mode matter — a turn-scoped yolo a plugin mode can offer —
not a dialog option the floor invents. Other dialogs come from a syscall a
plugin may call, `sdk.dialog.ask(title, body, type=..., options=...)`,
free when the work is attended (the old `ui.ask`); your earlier
`sdk.security.ask(reason)` is this with `kind="approval"`. A frontend that
can only show text renders the options as a numbered list; one that can show
buttons shows buttons.

## 6. What stays out of the kernel

Conversations, turns, messages, typing, attachments, streaming, widgets:
plugin business, reached by the frontend through ordinary capabilities
(`sdk.conversation.say(text)`, `sdk.repl.show(...)`) once those plugins
exist. The old event bus is not needed: a dialog is a call into the
frontend's box that returns the answer, and a message to show is a call the
conversation plugin makes on the frontend.

## 7. Decisions for you

1. The frontend as a `@frontend` decorator role, chosen by the person,
   whose calls count as the person's — as above?
2. Dialogs routed to the frontend at the root of the chain, and refused when
   there is none — as above? (The alternative, broadcast to every enabled
   frontend, means the same question on two screens.)
3. A general `sdk.dialog.ask` for plugins now, or approvals only first?

With 1 and 2 settled, wiring the modes is a short step: lockdown answers no,
yolo yes for attended work, a plugin mode is called with the question's
data, and ask puts the dialog to the frontend at the chain's root.
