*Superseded by docs/POLICY_DECORATOR_PLAN.md (renamed @policy, mapped out in full).*

# Checks: a plugin's own "is this legal?" before its method runs — a design note

2026-11-22, for Henry. Not built. Prompted by the Action class in
PokerMonsterRefactor.py: `is_legal()` decides without changing anything,
`execute()` changes the game, and `enact()` runs the first and then the
second.

## 1. Where the kernel stands today

The built-in SDK already has this shape. Each built-in class names a rule
beside its methods, and the floor runs the rule before the method:

```python
class Fs:                                     # floor/syscalls/fs.py
    rules = {"write": rules.writes("path"), "delete": rules.writes("path"), ...}
    def write(self, caller, path, data, mode="overwrite"): ...
```

The rule bodies live in one file, floor/rules.py, because their vocabulary
is the floor's: "this folder", "this site", "this command" are what an
"Always allow …" answer is stored as, and a grant must mean the same thing
on the day it is given and every day after. So yes, a built-in is two
places, and that split is the one part worth keeping.

Plugins have nothing of the kind. A plugin's method is judged only on
whether its *code* may run (trusted, bundled, or allowed libraries). If it
wants its own rule it calls `sdk.dialog.approve(reason)` in the body — which
does go through the approval modes and the always-answers now, but is a
line of code rather than a declaration, happens only if the author put it
first, can't say "never", and is invisible to `sdk.info.describe`.

## 2. The proposal: `@check`

A plugin may pair a capability method with a check. The floor runs the check
first, in the plugin's own process, with the same arguments; its answer is
judged exactly like a built-in's rule.

```python
from secondbrain import Plugin, capability, check

class Notes(Plugin):
    name = "notes"

    @capability("notes")
    def delete(self, sdk, path: str) -> bool:
        """Delete a note."""
        ...

    @check("notes.delete")
    def delete_check(self, sdk, args: dict, caller: dict):
        """Drafts go freely; anything else asks; .keep files never."""
        if args["path"].endswith(".keep"):
            return sdk.never("notes ending in .keep are never deleted")
        if not args["path"].startswith("drafts/"):
            return sdk.ask("Delete a note", f"{args['path']} is not a draft")
        return None                                   # free
```

- **Answers.** `None` (free), `sdk.ask(title, detail)`, `sdk.never(reason)`
  — plain data on the wire, the same three verdicts the floor uses. An
  "ask" goes where every ask goes: the approval modes (lockdown, yolo,
  auto…), the always-answers ("Always allow 'agent' using notes"), then the
  dialog, in the caller's chain. A "never" is refused with the plugin's
  reason.
- **Tighten only.** A check can add an ask or a never; it cannot loosen
  what the floor decided (code trust, the caller's mode). So any plugin may
  declare one, with no permission needed — like `min_approval_mode`.
- **It must not change anything.** It runs on the floor's own chain with a
  lockdown minimum: free calls (reading files, settings, other plugins'
  free methods) work, anything needing approval is refused, and it can't
  raise a dialog. That is as close to `is_legal`'s "no permanent changes"
  as Python allows; the rest is the docstring's promise.
- **What it knows.** `args`: the call's arguments by name (as the manifest
  names them). `caller`: the same facts an approval mode gets — the
  calling plugin's name, tree, whether the floor trusts it, its
  description, and the chain as text ("user → agent → notes"). Plus
  everything the plugin itself holds (`self`) and can read through the SDK.
  That covers most decisions; a check cannot know the mode in force (it
  shouldn't: the mode judges *it*) or anything about the future.
- **If it misbehaves.** A check that raises, takes over 30 seconds, or
  returns something that isn't one of the three answers fails the call
  ("notes.delete: its check failed: …"). Never a silent allow.
- **Seen, not hidden.** `sdk.info.describe("notes.delete")` and
  `plugins.describe` show that a check exists and its docstring; the
  manifest reads it without running code, like every other declaration.

Timing versus `dialog.approve`: a check runs before the method starts, so
nothing has happened yet when it says no. `dialog.approve` stays for
questions that depend on something the method has already worked out.

## 3. Cost, and why now rather than later

About 150 lines: the `check` decorator and `sdk.ask` / `sdk.never`
(secondbrain/plugin.py, sdk.py); the manifest reads `@check("cap.method")`
(one per method, must name a method of the same class, signature
`(self, sdk, args, caller)`); the box runs it as `check:cap.method`; dispatch
calls it between the code judgment and the method, pausing the caller's
clock; tests; a section in SDK.md. It is additive — every existing plugin
keeps working — so it could also be added later without breaking anything.
Doing it now fixes the convention before plugins exist, which is the real
reason to decide early. I'd build it.

## 4. Two choices for you

1. A separate `@check("notes.delete")` decorator (above), or a parameter on
   the capability, `@capability("notes", check="delete_check")`? The
   separate decorator reads better and matches `@approval_mode` and
   `@dialog`.
2. Should a check be able to narrow what "Always allow" covers — e.g. offer
   "Always allow deleting drafts" instead of "Always allow 'agent' using
   notes"? Possible (`sdk.ask(..., always="drafts")` stored under the plugin
   and capability), but it is a second vocabulary of grants. I'd start
   without it.
