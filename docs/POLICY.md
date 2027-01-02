# The security policy (kernel/security.py, kernel/syscalls/)

The plan, in Henry's words: treat a capability like a script.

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
(`user → notes → images`). Calls the kernel itself makes are not judged.

A call that isn't free must also be written out in the caller's code (its
grants); one the kernel can't see is refused as `undeclared`. A call made
through `sdk.kinds.call("tool", name, args)` is covered by the grant
`kind:tool`, which `sdk.plugins.describe(name)["grants"]` shows with the
plugin's other grants. One made with `sdk.plugins.call(name, ...)`, which only
a plugin that ships with the app may use (network, for the calls other nodes
ask for), needs no grant. It is judged like any other.

## 2. Built-ins: a policy beside each method

Every built-in is written like a plugin (kernel/syscalls/*.py): its methods
carry `@capability("fs")`, and the rule for one of them is a method of the
same class carrying `@policy("fs.write")`, written
`(self, caller, request) -> verdict`. `request` is `{"args": the call's
arguments by name, "caller": who asks, "context": the tags on the call
(docs/SDK.md, "Who called, and for what"), "standing": the standing grants for
this capability}` — exactly what a plugin's policy is given. A method with
no policy is free, and one policy may judge several methods
(`@policy("fs.write", "fs.mkdir")`). Two things the rules share have a place of
their own: `write_verdict` (kernel/syscalls/fs.py) judges every write, a
download's too, and kernel/commands.py reads command lines. A built-in answers with
the kernel's own verdicts (FREE, Ask, Never) and runs in the kernel itself
rather than in a box with the 10-second limit — the only differences.

| syscall | free | ask | never |
|---|---|---|---|
| fs.read / read_bytes / stat / exists / list / search / temp, log.\*, paths.get, plugins.\* (list, describe, validate, call — the call it makes is then judged as its own, load, unload, reload — the pip packages of a first load ask, §3; disable of the caller itself), info.\*, kinds.\* (list, call, defined — the call itself is then judged as the member's own), config.read, proc.status / stop / write / read (your own processes only), scripts.run / run_code / list, timers.\* (every, cancel, list — each tick is then judged as a call of the plugin's own), threading.\* (start, join — what a thread does is judged call by call, on its starter's chain) | always | | |
| fs.write / mkdir / delete / move | in the workspace, the temp folder, the writing plugin's own storage folder (`storage/<name>`), or a writable folder | elsewhere (offer: always allow this folder) | the app's code, and the kernel's own part of the data folder: the folder itself, the record files directly in it (settings.json, installed.json — any `*.json` or `*.tmp`), `logs/`, `installed/`, `uninstall/`; and any folder that holds the app's code or the data folder. The rest of the data folder (another plugin's storage, a repository) is a folder like any other: it asks, and may be always allowed |
| net.http | host on the allowed list (covers subdomains) | any other host (offer: always allow it; on this computer, its port: `127.0.0.1:9222`, since each port is another service); to_file judged as a write, in the same question | |
| net.listen | | always (offer: always allow this plugin on this port, stored as "name:port"); bundled plugins are asked too | |
| net.websocket | host on the allowed list for it or for net.http (covers subdomains) | any other host (offer: always allow it, for net.websocket) | |
| net.send | always (it reaches only a connection the caller itself opened, or a reply it left open) | | |
| net.close | always (it reaches only a reply or a WebSocket the caller itself left open) | | |
| proc.run / start | every command on the line only reads (git status, git log, ls, cat of a file fs.read would return, wc, head, …) or is on the allowed list ("git push", or "git" for all of git) | anything else (offer: always allow the commands not yet covered — all of them together, or no offer if one has no name); always asks, with no offer, when the command names one of Second Brain's own files or a folder that holds them (`grep -r word ~`, `rm -rf ~`). One that only reads may name the app's code and the logs, as fs.read may; `ls`, `du` and the like may name any folder, since they show no contents. A start that sets variables (`env`) is free only when every command is on the allowed list: reading is not enough, since a variable can change what a command runs. `env` may only add variables, never change one Second Brain passes on (`PATH`) | |
| config.write | your own settings | anyone else's, one setting at a time (an "always" covers that setting); kernel.workspace only the person | the standing answers (§4), kernel.approval_mode |
| approvals.forget | | always; only the person may allow it | |
| app.shutdown | | always, only the person | |
| app.restart | | only the person (offer: always allow it) | |
| app.update | nothing new | anything new, only the person (offer: always allow it); one that would throw away work in Second Brain's own folder asks every time, and lists it | |
| plugins.uninstall | | always | |
| plugins.enable | a plugin whose requirements are on, or met | one that needs plugins the person turned off: they come on with it, and the question names them | |
| plugins.disable | the caller turning itself off | turning off any other plugin, since it stays off at every start (an "always" covers every plugin); the question names what stops with it | turning off the plugin that holds the terminal, or one it needs (it would lock the person out) |

A command line is split into its commands (kernel/commands.py, ported from
the old Second Brain's parser): `a && b | c` is three, and each must be
covered by itself, so allowing `git push` does not allow
`git push && rm -rf x`. A command is named by its program and sub-command
(`git push`, `rm`); a program given by its full path is named by that path,
lower-cased (`c:\program files\google\chrome\application\chrome.exe`),
so the person can always allow that one file. Some have no name and so can
never be always-allowed or matched by the list: a relative path (`x/git`), a
path in the data folder or the workspace (where the file could be another
program tomorrow), shells,
interpreters and launchers (sh, bash, python, node, env, xargs, sudo, ssh,
…), and any line with a redirection, `$VAR`, `$(...)`, backticks, a
subshell, a `VAR=1` prefix, a backslash, a comment or an unbalanced quote.
For cmd and PowerShell only plain words are read at all, and in cmd the
`&&`, `||`, `|` and `&` between them; anything
else asks. What follows a `cd` is judged in the folder it leads to as well as
the one the line starts in, since a `cd` may fail; one that can't be followed
(`cd -`, a pattern) asks. The read-only list is deliberately short and by (program,
sub-command, flags): an unknown flag asks, and nothing that runs other code
(pytest, make, npm install, find) is on it. It guards against carelessness,
not against a hostile checkout.

The fs calls never read the kernel's own record files (settings.json,
installed.json): they are refused (`Denied`, code `protected`), because settings.json holds every
secret in plain text and the person's standing answers.

Paths are resolved first (symlinks followed), so the rule judges what the act
really touches. scripts.run (and run_code) is free as a call; running the script's code is
judged in `run_script` (§3).

## 3. Running code: judged like a script (`security.code`)

- the validator trusts the code (pure standard library, the names `kernel` exports, its
  own files) → **free**: everything it does goes through the SDK and is judged
  there;
- it ships with the app (bundled) → **free**;
- every library it uses that the validator can't see inside (foreign, or
  stdlib off the pure list like sqlite3 or threading) is among the standing
  grants under **code** → **free**;
- otherwise **ask** — "Run code Second Brain can't see inside: 'images' uses
  PIL" — offering to always allow those libraries. Such a library does its own
  reading and writing, past every rule about files, and the "always" holds for
  every plugin that uses it. Code the validator can't
  follow (a computed getattr) always asks, with no "always" offer.

Checked when a plugin is loaded (on_load runs its code; at boot nobody is
there, so it is refused unless allowed), on every call into one of its
methods, and when a script runs. Installing a plugin's pip packages asks
once ("Install Python packages for 'x'"); an "always" there, kept under the
key `pip`, covers every later install.

## 4. The standing answers

The person's "Always allow …" and "Always deny …" answers are the only
consent (or refusal) that outlasts a call. They are kept in one table in the
kernel's settings, `kernel.standing`, read live on every call, written only by
those answers (`security.remember`) — `config.write` refuses it, so no plugin
can widen its own permissions — and taken back one at a time by the person
(`approvals.forget`, behind `/permissions remove` and the web app's Permissions page, `/http/permissions`). The table is keyed by **capability method**,
and each method has an allow list and a deny list:

```json
{"proc.run":       {"allow": ["git push", "make"], "deny": ["rm"]},
 "fs.write":       {"allow": ["/home/me/notes"]},
 "net.http":       {"allow": ["example.com"]},
 "calculator.add": {"allow": ["*"]},
 "code":           {"allow": ["packaging"]}}
```

- `"*"` is the whole method. The other entries are **grants**, in the words
  of the method's policy (a folder, a site, a command). `"code"` holds the
  libraries plugins may use, and `"pip"` the "always" for installing
  packages (§3).
- The levels, from broad to narrow, are plugin > capability > method >
  grant. Answers are kept at the last two: the whole method, or a grant
  within it. Broader answers (a whole capability, a whole plugin) could be
  added later.
- An answer holds for **every plugin** that calls the method: allowing
  `calculator.add` once means no plugin is asked about it again.
- It also settles the same question already waiting in line (questions are put
  one at a time): six pages of one site opened at once are one question after
  an "Always allow" or an "Always deny". One that names something else, a
  subfolder or a subdomain included, is still asked.
- Deny entries are matched exactly against what a policy offers (`"*"`
  denies every call to the method that needs approval, except one only the
  person may answer, which no standing answer touches). Allow entries are matched exactly by the
  kernel too, and a policy may cover more with its own rule: a folder covers
  its subfolders, a site its subdomains, `git` covers `git push`.
- A command's answer covers its flags, those that write a file included:
  always allowing `git log` also frees `git log --output=FILE`, and `sort`
  frees `sort -o FILE`.
- The fs methods are separate keys: allowing writes into a folder does not
  allow deleting there.

A plugin's **grants** in its manifest are a different thing: the calls its
code shows, which the person's approval of the plugin covers, for as long as
that code is what runs.

Removing entries: edit settings.json while the app is stopped.

**Approving ahead of time.** Work nobody watches (a scheduled script) cannot
ask, so what it needs must stand before it runs. A plugin (in its class) or a
script (at module level) may declare it, optionally:

```python
pre_approve = {"mcp.mcp_call": ["gmail/get_thread", "gmail/create_draft"]}
```

Each key is a method the code calls, each entry a grant in that method's
words; never `"*"`. Declaring grants nothing. `approvals.pre_approve(calls,
asked_for)` puts what is missing to the person as one question ("Always allow
these for the script label_email.py"), which only they may answer, never a
mode; under lockdown it is refused without asking. Their Allow adds every
entry to the allow lists, as "always" answers. Entries already answered either
way are not asked again (a denied one stays denied); the match is exact, so a
broader answer (`git`) still asks once for `git push`. The timekeeper asks when
a script is scheduled, and the Permissions page lists what plugins and scripts
ask for, with an Allow for each, and adds an entry typed in by hand. Until it
is allowed, an unattended script that declares one is refused before it
starts, rather than halfway (unless the mode is yolo); a plugin's calls ask as
they happen.

## 4a. A plugin's own policy (`@policy`)

A plugin may pair a capability method with a rule of its own, written the
same way as the built-ins' (docs/SDK.md, "Judging your own methods"):

```python
@policy("notes.delete")
def delete_policy(self, sdk, request):
    """Drafts go freely; other notes ask; .keep files never."""
```

The kernel runs it before the method, in the plugin's own process, and treats
its answer — `None` (free), `sdk.ask(title, detail, grant=[...])`,
`sdk.never(reason)` — exactly like a built-in's: the ask goes through the
standing answers, the modes and the dialog, under the key `notes.delete`. A
policy can only tighten: the code question (§3) is judged first and
separately. It runs **read-only** — on a chain where only the reading
built-ins answer (fs.read / read_bytes / list / search / stat / exists,
config.read, paths.get, info, plugins.list / describe, approvals.mode,
log); a write, even in the workspace, a command, a request, a
dialog or a call into another plugin is refused (`read_only`). It has 10
seconds. One that fails, is late or answers nonsense leaves the request to
the person: "'notes' could not judge this request", with the four answers.
Without a policy a method is judged as before: free when its code is. Calls
the person makes directly are not judged, as with built-ins.

## 5. The question

The kernel writes it (`Question`: who, call, label, title, detail, args,
chain, options; `Question.data()` is the same as plain data, with `text`, one
plain sentence built from the caller, the method's label and the detail:
"'helper' wants to run a command: git push origin main"). Approval modes get
that object; a person sees the sentence and buttons named by the label
("Always allow: run a command — git push") — never a technical name unless
the method has no label. It is put to the person as an approval dialog (kernel/dialogs.py):
a choice, sent at once to every answerer — the front end's own
(`Kernel(answerer=...)`) and every running plugin with a member of the kind
`dialog` — and the first answer wins; the others are told to take it
down. Closing it (an X, an empty line), or an answer that does not fit, is a
no: "Deny once", nothing remembered. An answerer with nobody at its screen
raises and is passed over. Every dialog plugin is trusted with this, wherever it came from (Henry,
2026-11-21: a risk he accepts). The four answers:

| answer | label | effect |
|---|---|---|
| once | Allow once | this call only |
| always | Always allow <what> | adds to the method's allow list: the grants the policy offered ("proc.run: git push"), or the whole method ("calculator.add"); for every plugin |
| no | Deny once | this call refused |
| never | Always deny <what> | adds the same to the method's deny list; this call refused |

A question only the person may answer offers two answers instead, Allow and
Deny, unless its policy names what an "always" would cover, as restarting and
updating do.

Both "always" answers only touch requests that need approval — what is free
stays free. The order in `Policy.check`: a standing deny first; then a
standing allow, which outranks every mode and every plugin — your lockdown
included, since it is your own rule; then the mode you chose, which a
lockdown answers with no; then, if the mode leaves it to you, you — or, in
unattended work, a refusal. No "always" is offered when nothing can
stand for the request (a command line with no name, a plugin's own
`dialog.approve` question, code the validator can't follow) or when only the
person may answer (switching modes, stopping the app, moving the
workspace).

**Who may ask.** Every plugin: on the person's behalf, from a thread it
started (`sdk.threading`: a thread acts on the chain of the call that
started it, except that one started from `on_load` or `on_install` at
startup is the plugin's own work, as a tick is), or from a tick of one of its timers (`sdk.timers.every`) — a
tick runs under the chain "plugin → name", `Chain("plugin", (name,))`: work
nobody started. A request to a port a plugin listens on (`sdk.net.listen`)
is the person's own work, `Chain("user", (name,))`, when the plugin lives in
the bundled or installed tree — a front end speaks with the person's
authority, and its approvals read "started by you, through http" — and a
workspace plugin's own, "plugin → name". What the network plugin does for
another of the person's computers names that one instead: "started by the
computer Mac Mini, through network". Only the kernel's own work — loading plugins
at startup, `Chain("kernel")` — and work a plugin marked unattended (§6) may
not; what the kernel's own work would have to ask about waits instead ("needs
your approval"). If nobody can answer, the call is refused
(`unattended`) at once, never left waiting. Once asked, a question has no
time limit: it waits until the person answers, or the kernel stops (then it is
refused). A front end that wants a limit imposes it itself. Nothing is
remembered but the standing answers: the next call is judged, and perhaps
asked, afresh. Timeouts along the chain pause while the person is answering.

**An answer that approves.** A call with `sdk.dialog.answer(...)` among its
arguments (docs/SDK.md, "Asking the person") waits for the person's answer.
`Policy.check` judges it as any call: a standing deny or a never refuses it
before anyone is asked, and lockdown refuses it. No other mode is asked, yolo
included: the person is asked for the answer anyway, and that answer is the
approval. Where the verdict would put an approval to the person, the kernel puts the
input question instead, with the approval's sentence added ("Answering also
allows this, once: ..."). Answering is Allow once and closing is Deny once;
no "always" is offered. A free call still asks the question, for the answer
alone. A question only the person may answer is never folded into the
input question: it is put to them as itself first. Unattended work can ask
neither. Policies
and observers see the argument as `(your answer)`, or `(your secret)` when
the question's schema marks any of it `writeOnly`. A built-in's rule then
judges the call again with the typed value. If that would need more (free
becomes an approval, an approval becomes the person's alone, anything
becomes never), the call is refused: a typed path may not leave the
workspace unasked. `config.write` takes a secret answer only into a
`writeOnly` setting.

## 6. Approval modes

An approval mode answers each request that needs approval in one of three
ways — no, ask the person, yes:

| mode | its answer |
|---|---|
| lockdown | no, always (`lockdown`). One exception: a question only the person may answer (switching the mode) still reaches them, so they can always switch it off from any front end. Approving ahead of time (`approvals.pre_approve`) is refused, not asked |
| ask | ask the person (§5); the default |
| yolo | yes, always — except `Ask(person=True)` questions (switching to yolo or to a plugin's mode, stopping the app, moving the workspace), which no mode answers |
| a plugin's mode | whatever its method of the kind `approval_mode` returns: True yes, False no, None ask the person, bare or as `{"answer": ..., "why": text}`, whose why ends a refusal's error and the person's question (anything else counts as None) |

**The person's choice** is `sdk.approvals.set_mode(name)`, kept in the
kernel's settings as `kernel.approval_mode` so it outlasts a restart (no
plugin may write the setting directly). Tightening is free for anyone (to
lockdown; to ask from anything but lockdown); loosening — to ask from
lockdown, to yolo, to a plugin's mode — is a question only the person may
answer. **Modes a plugin offers** are members of the kernel's kind
`approval_mode` (docs/SDK.md, "Kinds"): `@capability("careful",
kind="approval_mode")` on `def careful(self, sdk, question)`. The mode's
name is the method's name; it may not be one of the kernel's three; one
running plugin per mode name (the second to load fails). The method gets
`Question.data()` and nothing it does itself may ask the person. The kind is
closed: only the kernel calls these methods (`Denied`, code `closed`, for anyone else), and
`approvals.modes()` lists them from the running members. The bundled
`auto_approve` plugin offers one, `auto`, where a decision model answers in
the person's place. It is shown what was asked for and what would happen, and
asked two questions, the same for every request: does it go against something
the person said, and does it do lasting harm that nobody asked for. Either one
asks the person. What they asked for goes through, final or not, and so does
what can be put back. Measured on made-up requests with the right answers
(`cases.py` beside the plugin); the wording is in its `questions.py`.

- **What was asked for** comes from the start of the chain: each plugin on it
  that knows says so, with an auto intent (a member of auto_approve's closed
  kind `auto_intent`). The agent gives the person's words in the chat, their
  answers to its questions among them, and the timekeeper a scheduled job. They
  add up, and none replaces another. What a plugin that is not bundled says is
  shown as its claim. When none speaks, the chain itself tells (`asked.py`):
  which button or command it was and what it says it does, or what the plugin
  that acts by itself is for. An agent's own words (a task's brief) are shown
  as what the request is part of, and its tool call as how the request came
  about, never as asked for.
- **What would happen** comes from its end, as facts in plain words: whether a copy is kept,
  what a setting is for. For a plugin's own methods its auto facts give them
  (a member of auto_approve's closed kind `auto_facts`; docs/SDK.md, "In the
  auto approval mode"). For the kernel's built-ins, for running code the kernel
  cannot see inside, and for a plugin with no auto facts, auto's `facts.py`
  does.
- **A few requests never reach the model.** Some are settled by a rule (an
  empty folder, a plain GET, the cloud metadata address, the approval mode's own
  settings). A password or key goes through only when the person gave it in the
  chat.
- **Second Brain's own code is not judged** when no agent is behind it: what
  the person does on its pages or types as a command, and what its bundled
  plugins do by themselves, such as sending a notice to a phone. The chain
  says so: every plugin on it is bundled and running, and none has an intent to
  hold the request against.
- **When it asks, the person's language model explains**: what the request would
  do and what they could lose, in a sentence or two, from the same facts. It
  decides nothing, and what the kernel says of the request stays above it, as
  parts of those facts are an agent's words. It gets no password or key that the
  kernel knows, and nothing when nobody is there. Without an answer in about 12
  seconds the short reason is shown. The setting `explain` turns it off.
- **Whatever cannot be judged is asked about**: no model, no answer in time, or
  an auto intent that failed.

A plugin may speak for its own requests this way because the only ones that
reach its auto facts are those its own `@policy` raised about its own
methods. That policy could already have answered free or never, so
auto facts can allow only what its plugin could have freed, and refuse only what
it could have refused. The kernel's built-ins, the question whether to run a
plugin's code, and what the kernel settles before any mode (standing answers,
lockdown, a question only the person may answer) never reach a plugin's auto
facts.

**Unattended work.** Whether the person is there is not a mode: it is a fact
about the work, said where the work starts. A plugin whose work nobody is
watching (a scheduler, a task in the background) marks it with
`sdk.scope(unattended=True)`, the one context tag the kernel reads
(`Chain.unattended`). The mode you chose still answers each request — yolo
allows, lockdown refuses, a plugin's mode judges — but nothing reaches you:
what would be put to you is refused (`unattended`), a question only you may
answer included, and `dialog.ask` too. Under ask that is a refusal of
everything that needs approval; under auto it is auto's yes, and a refusal of
the rest. What is free stays free, and what you have always allowed still
runs: to let unattended work do something, answer "Always allow" to it once
in a turn of your own. Marking work unattended only ever takes you away, never
loosens anything, so any plugin may; and once marked, work stays so all the
way down the chain (a later `scope(unattended=False)` is overruled). Work
handed off through a queue or a timer starts afresh without it (accepted:
the policy guards against mistakes, not attacks).

One mode answers a request: the one you chose. A plugin's mode that is not
on offer just now (its plugin is not running) counts as ask. Your chosen
mode is remembered together with the plugin you chose it from
(`kernel.approval_mode_from`, the kernel's own note): if that plugin goes and
another offers a mode of the same name, the newcomer is not consulted —
requests are asked — until you choose it yourself.

`sdk.dialog.approve(reason)` is an approval like any other — the mode
answers it — that grants nothing. `sdk.dialog.ask` is an ordinary question,
not an approval: the person's lockdown mode leaves it alone, and only
unattended work (or nobody there) refuses it (`unattended`).

A plugin's mode method runs on the kernel's own chain, with a 30-second limit
and the asker's clocks paused; it is never asked about its own plugin's
work, and anything it does itself that would need approval is refused
(`unattended`). Likewise a dialog plugin (a member of the kernel's kind
`dialog`) answers on the kernel's own chain: anything it does while answering that would need approval is refused
at once (`unattended`), never queued behind the dialog it is answering.

Moving the workspace (`kernel.workspace`) is a question only the person may
answer, and it can never be Second Brain's own data or code folder, or a
folder containing them: the workspace is written freely.

## 7. Not done yet

- A way to list and revoke standing answers.
- Merging list entries (the old app's polish); a plugin monitor. (Crashed
  plugins are now started again, a few times: KERNEL.md §6.)
