# The security policy (floor/policy.py, floor/rules.py)

Built 2026-11-20 from Henry's plan ("treat a capability like a script").
Goal at this stage: the shape everything follows, not every corner case.

## 1. One question for every request

Every SDK call a plugin or script makes reaches `dispatch`, which asks the
policy: **may this call happen now?** Running a plugin's or script's code at
all (loading it, calling one of its methods, running a script) is asked the
same way. The answer:

| verdict | meaning |
|---|---|
| **free** (`FREE`, i.e. `None`) | runs without asking |
| **ask** (`Ask(title, detail, always)`) | needs approval: the approval mode in force decides how (§6); when that means asking the person and nobody is there → refused (`unattended`) |
| **never** (`Never(reason)`) | refused whatever anyone says (`never`) |

It is worked out fresh each time from the chain, the call's arguments, what
the validator saw in the code that will run, and the five standing lists.
Nothing else is remembered: a yes covers that one call, and nothing is
inherited down the chain — what a plugin method does through the SDK is
judged call by call, with the whole chain in the question
(`user → notes → images`). Calls the floor itself makes are not judged.

A call that isn't free must also be written out in the caller's code (its
grants); one the floor can't see is refused as `undeclared`.

## 2. Syscalls: a rule beside each one (floor/rules.py)

A rule is `rule(caller, args) -> verdict`, args being the call's arguments by
name. A syscall class names them: `rule` for all its methods, `rules` per
method; none means free.

| syscall | free | ask | never |
|---|---|---|---|
| fs.read / read_bytes / stat / exists / list / search / temp, log.\*, paths.get, plugins.\* (list, describe, validate, load, unload, reload), info.\*, config.read, proc.status / stop, scripts.run | always | | |
| fs.write / write_bytes / mkdir / delete / move | in the workspace, the temp folder, or a writable folder | elsewhere (offer: always allow this folder) | the data folder's own files (settings, logs, installed tree) and the app's code |
| net.http | host on the allowed list (covers subdomains) | any other host (offer: always allow it); to_file judged as a write | |
| proc.run / start | command on the allowed list ("git status", or "git" for all of git) | anything else (offer: always allow the command, unless it has shell syntax) | |
| config.write | your own settings | anyone else's; floor.workspace only the person | the five standing lists, floor.approval_mode |
| secrets.reveal | a secret of a plugin in the chain | | anyone else's |
| app.shutdown, app.restart | | always, only the person | |

Paths are resolved first (symlinks followed), so the rule judges what the act
really touches. scripts.run is free as a call; running the script's code is
judged in `run_script` (§3).

## 3. Running code: judged like a script (`policy.code`)

- the validator trusts the code (pure standard library, the plugin API, its
  own files) → **free**: everything it does goes through the SDK and is judged
  there;
- it ships with the app (bundled) → **free**;
- every library it uses that the validator can't see inside (foreign, or
  stdlib off the pure list like sqlite3 or threading) is on
  **allowed_imports** → **free**;
- otherwise **ask** — "Run code Second Brain can't see inside: 'images' uses
  PIL" — offering to always allow those libraries. Code the validator can't
  follow (a computed getattr) always asks, with no "always" offer.

Checked when a plugin is loaded (on_load runs its code; at boot nobody is
there, so it is refused unless allowed), on every call into one of its
methods, and when a script runs. Installing a store plugin (checkpoint 3) will
ask once and add its imports to the list.

## 4. The standing lists

Five lists in the floor's settings, read live on every call: four
permissions (`floor.allowed_hosts`, `floor.writable_folders`,
`floor.allowed_commands`, `floor.allowed_imports`) that only a person's
"always allow" answer adds to, and one restriction (`floor.silenced_plugins`)
that only a "silence" answer adds to (`policy.remember`). `config.write`
refuses all five, so no plugin can widen its own permissions or unsilence
itself. Removing entries: by hand in settings.json for now (a /permissions
command later).

## 5. The question

The floor writes it (`Question`: who, call, title, detail, args, chain,
options) and puts it to the person as an approval dialog (floor/dialogs.py):
a choice, sent at once to every answerer — the front end's own
(`Floor(answerer=...)`) and every running plugin with a `@dialog` method —
and the first valid answer wins; the others are told to take it down. Every
`@dialog` plugin is trusted with this, wherever it came from (Henry,
2026-11-21: a risk he accepts). The answer:

| answer | offered | effect |
|---|---|---|
| once | always | this call only |
| always | when a standing list applies | adds to the list, then allows |
| silence | when a plugin started the work | adds that plugin to `floor.silenced_plugins`: from now on its work runs under lockdown (§6); this call refused |
| no | always | refused |

**Who may ask.** Every plugin: on the person's behalf, from a timer, from a
thread of its own (`Chain("plugin", (name,))`). Only the floor's own work —
loading plugins at startup, `Chain("floor")` — may not; what it would have
to ask about waits instead ("needs your approval"). If nobody can answer, or
nobody answers within five minutes, the call is refused (`unattended`), never
left waiting. Nothing is remembered but the lists: the next call is judged,
and perhaps asked, afresh. Timeouts along the chain pause while the person is
answering.

## 6. Approval modes

The approval mode decides how an "ask" is answered (`Policy.check`):

| mode | an ask is... |
|---|---|
| lockdown | refused without asking (`lockdown`). One exception: when the lockdown is the person's own setting, a question only the person may answer (switching the mode) still reaches them, so they can always switch it off from any front end; a lockdown a plugin asked for, or a silence, lets nothing through |
| ask | put to the person (§5); the default |
| yolo | allowed without asking, except `Ask(person=True)` questions (switching to yolo or to a plugin's mode, stopping the app), which still go to the person |
| a plugin's mode | put to that plugin's `@approval_mode` method first: True allows, False refuses, None passes it to the person |

**The person's choice** is `sdk.approvals.set_mode(name)`, kept in the
floor's settings as `floor.approval_mode` so it outlasts a restart (no
plugin may write the setting directly). Tightening is free for anyone (to
lockdown; to ask from yolo or a plugin's mode); loosening — to ask from
lockdown, to yolo, to a plugin's mode — is a question only the person may
answer. A plugin's mode counts as ask while its plugin is not running, and a
silenced plugin's mode is off the table. Modes a plugin
offers: `@approval_mode("name")` on `def m(self, sdk, question)`, one
plugin per mode name; the method gets `Question.data()` and nothing it does
itself may ask the person.

**The mode in force** for one request (`Policy.in_force`) can only be
stricter than the choice: it is the strictest of the setting and of what
every plugin in the chain asks for, in the order lockdown > ask > yolo or a
plugin's mode. A plugin asks for a minimum with the class attribute
`min_approval_mode = "lockdown"` (never ask; refuse what needs approval — a
silent plugin, a subagent runner) or `"ask"` (never allow without the
person). A plugin the person silenced (`floor.silenced_plugins`) asks for
lockdown. Because the whole chain counts, a plugin later in the chain cannot
loosen what an earlier one set; and because it is the chain, work handed off
through a queue or a timer starts afresh without it (accepted: the policy
guards against mistakes, not attacks). `sdk.approvals.in_force()` tells a
plugin the mode governing its own work and why.

`sdk.dialog.approve(reason)` is an approval like any other — the mode in
force answers it — that grants nothing; `sdk.dialog.ask` under lockdown is
refused (`lockdown`).

A plugin's mode method runs on the floor's own chain, with a 30-second limit
and the asker's clocks paused; it is never asked about its own plugin's
work, and anything it does itself that would need approval is refused
(`unattended`). Likewise a `@dialog` plugin should answer without needing
approval itself: such a request would wait behind the very dialog it is
answering, until that times out.

Moving the workspace (`floor.workspace`) is a question only the person may
answer, and it can never be Second Brain's own data or code folder, or a
folder containing them: the workspace is written freely.

## 7. Not done yet

- Installing (the plugin manager, later): ask once, record the imports.
- A way to list and revoke standing permissions (/permissions).
- Polish the old app had: never offering "always" for shells and
  interpreters, merging list entries.
