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
| **ask** (`Ask(title, detail, always)`) | the user decides; nobody there → refused (`unattended`) |
| **never** (`Never(reason)`) | refused whatever anyone says (`never`) |

It is worked out fresh each time from the chain, the call's arguments, what
the validator saw in the code that will run, and the four standing lists.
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
| config.write | your own settings | anyone else's | the four standing lists |
| secrets.reveal | a secret of a plugin in the chain | | anyone else's |
| app.shutdown, app.restart | | always | |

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

## 4. The standing permissions

Four lists in the floor's settings (`floor.allowed_hosts`,
`floor.writable_folders`, `floor.allowed_commands`, `floor.allowed_imports`),
read live on every call. Only a user's "always allow" answer adds to them
(`policy.remember`); `config.write` refuses them, so no plugin can widen its own
permissions. Removing entries: by hand in settings.json for now (a
/permissions command later).

## 5. The question

The floor writes it (`Question`: who, call, title, detail, args, chain,
options) and hands it to the approver the front end gave the floor
(`Floor(approver=...)`), which shows it to the person and returns an answer:

| answer | offered | effect |
|---|---|---|
| once | always | this call only |
| always | when a standing list applies | adds to the list, then allows |
| no | always | refused |

If the work wasn't started by the person (a timer, a plugin's own thread, the
floor loading a plugin) or there is no approver, the call is refused
(`unattended`), never left waiting. Nothing is remembered but the lists: the
next call is judged, and perhaps asked, afresh. Timeouts along the chain pause
while the person is answering.

## 6. Approval modes

Built so far (APPROVAL_MODES_PLAN.md has the design): the floor's own modes —
lockdown, ask, yolo — and modes a plugin offers with `@approval_mode("name")`
on `def m(self, sdk, question)` (answering True / False / None). The manifest
reads them, the box checks the code offers exactly those, one plugin per mode
name. `sdk.approvals.modes()` lists them, `mode()` says which is in force
(memory only: every start is ask; a plugin mode whose plugin stopped falls
back to ask), `set_mode(name)` chooses: ask and lockdown are free, yolo and
every plugin mode are a question only the person may answer (`Ask.person`).

Not yet: the mode does not yet change how an "ask" is answered — every one
still goes to the person. That, and how the person is reached, is next.

## 7. Not done yet

- A plugin asking the user itself, mid-method (Henry's pending decision: an
  SDK method that opens a permission dialog and returns the answer).
- Installing (the plugin manager, later): ask once, record the imports.
- A way to list and revoke standing permissions (/permissions).
- Polish the old app had: never offering "always" for shells and
  interpreters, merging list entries, a dialog timeout in the approver.
