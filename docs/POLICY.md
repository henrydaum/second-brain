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
the validator saw in the code that will run, and the person's standing answers (§4).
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
| fs.read / read_bytes / stat / exists / list / search / temp, log.\*, paths.get, plugins.\* (list, describe, validate, load, unload, reload), info.\*, config.read, proc.status / stop, scripts.run / collect / stop / list | always | | |
| fs.write / write_bytes / mkdir / delete / move | in the workspace, the temp folder, or a writable folder | elsewhere (offer: always allow this folder) | the data folder's own files (settings, logs, installed tree) and the app's code |
| net.http | host on the allowed list (covers subdomains) | any other host (offer: always allow it); to_file judged as a write | |
| proc.run / start | every command on the line only reads (git status, git log, ls, cat of a file fs.read would return, wc, head, …) or is on the allowed list ("git push", or "git" for all of git) | anything else (offer: always allow the commands not yet covered — all of them together, or no offer if one has no name); always asks, with no offer, when the command names one of Second Brain's own files | |
| config.write | your own settings | anyone else's; floor.workspace only the person | the standing answers (§4), floor.approval_mode |
| secrets.reveal | its own secrets | | anyone else's, including a plugin it calls (a secret handle in net.http likewise: only its owner's requests carry the real value) |
| app.shutdown, app.restart | | always, only the person | |

A command line is split into its commands (floor/commands.py, ported from
the old Second Brain's parser): `a && b | c` is three, and each must be
covered by itself, so allowing `git push` does not allow
`git push && rm -rf x`. A command is named by its program and sub-command
(`git push`, `rm`). Some have no name and so can never be always-allowed or
matched by the list: a program given by path (`/tmp/x/git`), shells,
interpreters and launchers (sh, bash, python, node, env, xargs, sudo, ssh,
…), and any line with a redirection, `$VAR`, `$(...)`, backticks, a
subshell, a `VAR=1` prefix, a backslash, a comment or an unbalanced quote.
For cmd and PowerShell only a line of plain words is read at all; anything
else asks. The read-only list is deliberately short and by (program,
sub-command, flags): an unknown flag asks, and nothing that runs other code
(pytest, make, npm install, find) is on it. It guards against carelessness,
not against a hostile checkout.

Paths are resolved first (symlinks followed), so the rule judges what the act
really touches. scripts.run is free as a call; running the script's code is
judged in `run_script` (§3).

## 3. Running code: judged like a script (`policy.code`)

- the validator trusts the code (pure standard library, the names `secondbrain` exports, its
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

## 4. The standing answers

Kept in the floor's settings and read live on every call; only the person's
"always" answers write them (`policy.remember`, `policy.remember_always`),
and `config.write` refuses them all, so no plugin can widen its own
permissions:

- four lists of things any plugin may do without asking:
  `floor.allowed_hosts`, `floor.writable_folders`,
  `floor.allowed_commands`, `floor.allowed_imports`
- two tables about one plugin using one capability:
  `floor.always_allow` (`{"cleaner": ["config"]}`) and
  `floor.always_deny` (`{"backup": ["net"]}`)

Removing entries: by hand in settings.json for now (a /permissions command
later).

## 5. The question

The floor writes it (`Question`: who, call, title, detail, args, chain,
options) and puts it to the person as an approval dialog (floor/dialogs.py):
a choice, sent at once to every answerer — the front end's own
(`Floor(answerer=...)`) and every running plugin with a `@dialog` method —
and the first valid answer wins; the others are told to take it down. Every
`@dialog` plugin is trusted with this, wherever it came from (Henry,
2026-11-21: a risk he accepts). The four answers:

| answer | label | effect |
|---|---|---|
| once | Allow once | this call only |
| always | Always allow … | for fs, net, proc and unseen code: adds the folder, site, command or libraries to the list, for every plugin. For anything else: adds the capability to this plugin's `always_allow` |
| no | Deny once | this call refused |
| never | Always deny '<plugin>' using <capability> | adds the capability to this plugin's `always_deny`; this call refused |

"This plugin" is the one making the request. Both tables only touch
requests that need approval — what is free stays free. The order in
`Policy.check`: "always deny" first; then a lockdown that a plugin in the
chain declared, which lets nothing through; then "always allow", which
outranks every other mode — your own lockdown included, since it is your own
rule (as your allowed folders and sites stay free under it). fs, net and proc are never allowed whole, only by folder, site
or command (when no list entry applies there is no "always allow"), and
neither is `dialog`, since each question a plugin asks is a new one.
Questions only the person may answer (switching the mode, stopping the app,
moving the workspace) and questions about running unseen code offer no
per-plugin "always". A plugin whose `dialog` capability is always denied
cannot raise `sdk.dialog.ask` either.

**Who may ask.** Every plugin: on the person's behalf, from a timer, from a
thread of its own (`Chain("plugin", (name,))`). Only the floor's own work —
loading plugins at startup, `Chain("floor")` — may not; what it would have
to ask about waits instead ("needs your approval"). If nobody can answer, or
nobody answers within five minutes, the call is refused (`unattended`), never
left waiting. Nothing is remembered but the standing answers: the next call
is judged, and perhaps asked, afresh. Timeouts along the chain pause while
the person is answering.

## 6. Approval modes

An approval mode answers each request that needs approval in one of three
ways — no, ask the person, yes:

| mode | its answer |
|---|---|
| lockdown | no, always (`lockdown`). One exception: when the lockdown is the person's own setting, a question only the person may answer (switching the mode) still reaches them, so they can always switch it off from any front end; a lockdown a plugin asked for lets nothing through |
| ask | ask the person (§5); the default |
| yolo | yes, always — except `Ask(person=True)` questions (switching to yolo or to a plugin's mode, stopping the app, moving the workspace), which no mode answers |
| a plugin's mode | whatever its `@approval_mode` method returns: True yes, False no, None ask the person |

**The person's choice** is `sdk.approvals.set_mode(name)`, kept in the
floor's settings as `floor.approval_mode` so it outlasts a restart (no
plugin may write the setting directly). Tightening is free for anyone (to
lockdown; to ask from anything but lockdown); loosening — to ask from
lockdown, to yolo, to a plugin's mode — is a question only the person may
answer. Modes a plugin offers: `@approval_mode("name")` on
`def m(self, sdk, question)`, one plugin per mode name; the method gets
`Question.data()` and nothing it does itself may ask the person.

**The modes in force** for one request (`Policy.in_force`) are the person's
choice and the `min_approval_mode` of every plugin in the chain. Each is
asked, and the strictest *answer* wins: a no refuses, otherwise an "ask"
puts it to the person, and the request goes ahead alone only if every mode
says yes. No mode is ranked against another, so `min_approval_mode` may
name any mode — "lockdown" (a silent plugin, a subagent runner), "ask", or a
plugin's own — and declaring one can never loosen anything:

| the person chose | a plugin in the chain declares | result |
|---|---|---|
| ask | auto | auto's no refuses; everything else is asked |
| yolo | auto | auto alone decides |
| auto | nothing | auto decides, for the whole chain |
| auto | careful | both are asked; alone only if both say yes |

A mode that is not on offer just now (its plugin is not running) counts as
ask. Your chosen mode is remembered together with the plugin you chose it
from (`floor.approval_mode_from`, the floor's own note): if that plugin goes
and another offers a mode of the same name, the newcomer is not consulted —
requests are asked — until you choose it yourself. Because the whole chain counts, a plugin later in the chain cannot
loosen what an earlier one set; and because it is the chain, work handed off
through a queue or a timer starts afresh without it (accepted: the policy
guards against mistakes, not attacks). `sdk.approvals.in_force()` tells a
plugin the modes governing its own work and where each comes from.

`sdk.dialog.approve(reason)` is an approval like any other — the modes in
force answer it — that grants nothing; `sdk.dialog.ask` under lockdown is
refused (`lockdown`).

A plugin's mode method runs on the floor's own chain, with a 30-second limit
and the asker's clocks paused; it is never asked about its own plugin's
work, and anything it does itself that would need approval is refused
(`unattended`). Likewise a `@dialog` plugin answers on the floor's own
chain: anything it does while answering that would need approval is refused
at once (`unattended`), never queued behind the dialog it is answering.

Moving the workspace (`floor.workspace`) is a question only the person may
answer, and it can never be Second Brain's own data or code folder, or a
folder containing them: the workspace is written freely.

## 7. Not done yet

- Installing (the plugin manager, later): ask once, record the imports.
- A way to list and revoke standing permissions (/permissions).
- Merging list entries (the old app's polish); a plugin monitor before
  crashed plugins are restarted automatically.
