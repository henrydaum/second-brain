*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# Approval modes — the plan (2026-11-21)

*Status: built, including the wiring into each approval (docs/POLICY.md §6
describes what runs). Kept as the record of the design.*

**Decided (Henry):** a plugin offers a mode with a decorator,
`@approval_mode("name")`, so modes can be discovered and listed; the manifest
reads it and the registry keeps it; lockdown, ask and yolo are built into the
kernel; ask and lockdown may be chosen freely, yolo and every plugin mode only
with the person's permission. **Built:** the decorator, the manifest and box
checks, `sdk.approvals.modes / mode / set_mode`. **Next:** applying the mode
to each "ask", and how the person is reached. (Section 4's "a method named
approve" is replaced by the decorator; the mode resets to ask at every start.)

## 1. The question

When a call needs approval — the policy says *ask* — who answers? Today,
always the person, through the front end; with no front end, nobody, so the
call is refused. We want the old app's modes (lockdown, ask, yolo), modes
added by plugins (an "auto" mode that consults a decision model), and a hard
guard on *switching* modes.

## 2. A mutable SDK does not make the policy mutable

The worry: plugins add SDK methods, so a bad plugin could add a method and
declare it safe. It can't, and the reason is worth keeping in mind because it
makes the rest small.

- Everything that touches the world — files, the network, commands,
  settings — is one of about forty **built-in** methods. They are fixed, and
  each has a fixed rule in the kernel. That part of the SDK is as immutable
  as the old app's.
- A plugin's own method never states its safety. Calling it is judged by
  whether its *code* may run (trusted, or its libraries allowed); what it then
  does is judged again at the built-in methods it uses.
- So a plugin that "says everything is safe" has nowhere to say it. The one
  place plugin code could touch an outcome is **answering an "ask"** — which is
  exactly what a mode is. That is the only door this plan opens.

## 3. Can two plugins provide the same method?

No. A capability has one provider; a second plugin providing `approvals`
fails to load ("already provided by ..."). Two plugins can provide
*different* capabilities — `approvals.yolo` and `auto.approve` — and that is
enough, because a mode can be named by the method that implements it.

## 4. The design (your idea, made precise)

- **The kernel owns the mode**: one setting, `floor.approval_mode`.
- **Built-in modes**: `lockdown` (answer no), `ask` (ask the person),
  `yolo` (answer yes, but only for work the person started). They are a few
  lines each, and lockdown must work even when every plugin has failed, so
  they stay in the kernel rather than in a plugin.
- **Plugin modes**: the setting may also name a plugin method, e.g.
  `auto.approve`. The kernel calls it with the question as plain data (who,
  call, arguments, chain, whether the person started the work) and it answers
  *yes*, *no*, or *ask the person*.
- **Adding a mode is free**: any plugin may provide such a method. It does
  nothing until selected.
- **Selecting a mode is the guarded act.** Switching to lockdown is always
  allowed (it only tightens). Switching to anything else is a question **only
  the person may answer**, asked directly — never answered by the current
  mode, or yolo would approve its own continuation and auto could approve a
  switch to yolo.
- **Failing closed**: if the selected plugin mode is missing, unloaded or
  fails, the kernel behaves as `ask`; with nobody there, refused. Never
  open.
- **Not remembered across restarts**: the app starts in `ask`, as the old
  one did. A yolo left on overnight is the case to rule out.
- SDK: `sdk.approvals.mode()`, `sdk.approvals.modes()` (the built-ins plus
  every plugin method that counts as a mode), `sdk.approvals.set_mode(name)`.

## 5. How the kernel reaches the person

This is the one seam where the kernel must trust code outside itself: the
person's voice. Keep it as it is now — **whatever starts the floor hands it
the approver** (`Floor(approver=...)`): the REPL, when it exists, or a test
harness. A front end that is itself a plugin can come later, but then the
user, not a plugin, must choose which plugin speaks for them (a bundled one,
or one named in a setting no plugin can write).

No conversations are needed for any of this. The kernel needs two facts: did
a person start this work (the chain's root), and how to ask the person (the
approver). Per-conversation modes, "for the rest of this turn", plan mode —
those can be plugin modes, which see the chain and keep their own state.

## 6. Side by side

| | old Second Brain | DeepSeek Harness | this plan |
|---|---|---|---|
| who judges a call | kernel (fixed SDK) | tool hooks, per tool | kernel (fixed built-ins) |
| where modes live | kernel, per conversation | approval plugin, per agent session | kernel, one setting |
| adding a mode | not possible (plugins could veto via hooks) | write an answerer plugin | provide a method |
| switching | lockdown free; others asked; a typed /mode free | policy change by the user | lockdown free; others asked of the person only |
| nobody to ask | refused | "unavailable", refused | refused |

## 7. Decisions for you

1. Built-in lockdown / ask / yolo in the kernel (my suggestion), or yolo and
   lockdown in a plugin as in your example?
2. How a method says it is a mode. My suggestion: any provided method named
   `approve` counts (`auto.approve`, `plan.approve`); `modes()` lists them.
3. Reset to `ask` at every start (my suggestion), or remember the mode?

Then it is about a day's work: the setting, the three built-in modes, calling
a plugin mode, the person-only switch, `sdk.approvals`, tests and docs.
