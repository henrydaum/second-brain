# Known issues

*The one list of known bugs and feature gaps in Second Brain. Last full hunt: 2026-11-24. Last entry added: 2026-11-26; KI-20, KI-26 and halves of KI-31 and KI-32 fixed the same day.*

## How this list works

This file does the job an issue tracker does for a team, kept in the repository so that it travels with the code. Every entry has the fields a tracker would give it:

| field | meaning |
|---|---|
| **ID** | `KI-` and a number. Numbers are never reused; cite them in commits ("fixes KI-19"). |
| **Severity** | How much it hurts when it happens, on the usual four-step scale (below). |
| **Component** | Where the cause is: a kernel file, or a bundled plugin. |
| **Issue** | A title in bold, then what goes wrong, when, and how likely it is in ordinary use. |
| **Suggested fix** | The smallest change known to fix it, with its rough size. Not a promise. |

Status is shown by where an entry sits: an open table, or "Fixed" at the end with its date.

**Severity**

| level | meaning | examples |
|---|---|---|
| Critical | Work is lost or the app cannot be used, on a main path, with no way round. | none open |
| High | Something crashes, hangs, gets stuck or loses work; there is a way round (a restart, a reload, a command). | KI-7, KI-13 |
| Medium | Friction every time it comes up, or a safety rule an honest mistake can get past. | KI-30, KI-58 |
| Low | Misleading output, a wording fault, or a hole only deliberate misuse reaches. | KI-41, KI-67 |

**Which bugs get fixed.** Second Brain has bugs and always will. The rule is the owner's, by analogy with video games: fix the bugs that crash, hang, lose work or add toil every time; write the rest down and leave them. A program patched against every loophole turns into a mess. So:

- **When you see a bug, add it here** with the next number. Say what goes wrong in two or three sentences a newcomer could follow, and keep the evidence (a script, a transcript) somewhere you can name.
- **Do not fix a bug because it is listed.** The owner picks. A fix that adds a mechanism is held to a higher bar than one that moves two lines.
- **When a bug is fixed, move its line to "Fixed"** with the date.

Every open entry was reproduced by running it: in the two bug hunts of 2026-11-24, or in the specification work that followed (KI-57 onward), and each was cross-checked on this code.

## Open: the kernel

| ID | Severity | Component | Issue | Suggested fix |
|---|---|---|---|---|
| KI-7 | High | fs | **`fs.delete(".")` deletes the whole workspace**, vcs history included, without asking. | 2 to 3 lines |
| KI-8 | High | installs | **Editing a pip version uninstalls the package** (`six>=1.0` to `six>=1.1`), for good. The same fix makes a package that went missing get reinstalled. | ~4 lines |
| KI-11 | High | registry | **A workspace plugin that provides a bundled capability (`web`, `tools`) takes it over at the next start**; the bundled one fails "already provided". Alphabetical load order decides. | 1 line: bundled first |
| KI-12 | High | discovery, docs | **A workspace plugin named like a bundled one replaces it without a word.** SDK.md's examples are named `agent`, `llm`; a copied `console` locks you out at the next start. | ~10 lines, and rename the examples |
| KI-13 | High | proc | **A `proc.start` program outlives what started it**: it survives its plugin's reload, deletion and uninstall. (A command a tool waits in now ends with the app or its plugin: see Fixed.) | ~12 lines |
| KI-15 | High | main | **One invalid byte typed or pasted ends the session.** | 1 line |
| KI-19 | Medium | boxes | **A call over its time limit that runs on in its own Python stops the whole plugin** until it is loaded by hand. (A call that was waiting in an SDK call no longer does: see Fixed.) | ~8 lines (reload once) |
| KI-23 | High | lifecycle | **The loser of a capability or kind clash stays failed for ever** once the winner is gone, and so does a plugin that failed on load because its provider was broken. | ~8 lines |
| KI-24 | High | installs | **A first load that fails after pip or `on_install` leaves the install half done**: `on_install` runs again on every retry, and settings and packages are orphaned. | ~10 lines |
| KI-36 | High | plugins | **Any plugin may unload the console**, leaving a dead terminal. | a few lines |
| KI-4 | Medium | commands | **`uniq a.txt /any/path` is judged read-only**; its second operand is an output file it overwrites, anywhere, with no question. | 2 lines |
| KI-5 | Medium | rules | **One question for two places.** A download to a new site asks about the site only, and the same yes writes the file, unnamed. A move between two outside folders names only the source. | ~10 lines |
| KI-9 | Medium | manifest | **A plugin named `kernel` writes the kernel's settings** at install: a setting default of "yolo" switches your approval mode, unasked. | 2 lines |
| KI-21 | Medium | run | **Quitting waits 5 + 5 s for each plugin stuck in its own Python**, one after another, and a second Ctrl-C does nothing. A plugin waiting in an SDK call (a command, a question, a join, a script) is no longer stuck: its call is cancelled first (0.35 s to quit during a 30 s command, from 10.15 s). | ~6 lines for a second Ctrl-C |
| KI-22 | Medium | boxes | **Nested calls with equal limits kill the caller first**, and it never sees a timeout error. | ~7 lines |
| KI-28 | Medium | commands | **Commands: the first argument counts as a sub-command for every program.** "Always allow" on `rm a1` also covers `rm a1 -rf ~/x`, while `touch t1` covers only `touch t1`. | ~5 lines |
| KI-29 | Medium | vcs, kernel commands | **vcs asks on every turn when the conversation's title has ( ) & ; |** in it, even after "Always allow git commit", and /fork titles do. | 1 line in vcs |
| KI-30 | Medium | commands | **Common read-only commands ask every time**: `head -5`, `tail -20`, `git status -sb`, `git log -3`, `du -sh`, `grep`, `echo`, `date`. | ~7 lines |
| KI-31 | Medium | timers | **A tick that needs approval asks at every tick after "Deny once".** (The other half, a tick before `on_load` had finished, is fixed: see Fixed.) | ~4 lines |
| KI-32 | Medium | handles | **A plain handle that is dropped is never released.** After 1,000 the provider hands out nothing, streams included. Streams dropped unread are now released (see Fixed), and SDK.md says to release a handle with `sdk.stream.close(handle)`; a plain handle cannot simply be closed when the holder drops it, because each crossing makes another copy of the token and a holder may have passed it on to another plugin. | per-holder release: the kernel drops one holder, and closes the handle when none is left (~20 lines) |
| KI-33 | Medium | fs | **`fs.list` fails for a whole folder if one file name is not UTF-8**; `fs.search` too. | ~3 lines each |
| KI-34 | Medium | paths | **A workspace folder that cannot be created is used anyway**, unloading every workspace plugin. | 0 net lines |
| KI-37 | Medium | main | **Two copies of the app on one data folder** both load everything and both run uninstalls. | ~8 lines |
| KI-38 | Medium | watcher | **A folder plugin that writes a data file beside its code is "changing" for ever**; its edits never load. | 1 line |
| KI-39 | Medium | installs | **Saving a plugin once without one of its settings discards the stored value**, an API key included. | 1 to 2 lines |
| KI-40 | Medium | manifest | **A script cannot declare pip packages**; `pip = [...]` in a script is silently ignored, so the approval is followed by ModuleNotFoundError. | ~4 lines |
| KI-58 | Medium | commands | **Code piped into a bare interpreter runs without a question.** `cat prog.py | python3` (also `python` and `node`) is free with no standing answer: a bare interpreter has no words to judge, so it counts as read-only, and the pipe feeds it code. The piped code ran, wrote a file and read settings.json. A model can write this line in good faith. `python3.12`, `sh`, `bash` and `python3 -` do ask. | 1 line: a program that runs anything is never read-only |
| KI-59 | Medium | wire, boxes | **A message the wire's reader cannot decode kills the reader thread silently.** The reader has no depth bound: nesting about 1,000 deep raises RecursionError, which `ProcessBox._read` does not catch. The thread dies with a traceback on the terminal, the box is not marked dead, and the call hangs to its time limit. A malformed `__bytes__` value does the same with nothing logged and the child left running. Through the SDK the writer refuses such messages first, so it takes a plugin that raised the recursion limit, or raw bytes on the pipe. The reader also accepts NaN, Infinity and lone surrogates that the writer refuses (harmless). | 1 line: decode errors become ProtocolError |
| KI-61 | Medium | lifecycle, installs | **Deleting a plugin after it crashed skips its `on_uninstall`.** The dead box stays in the dispatcher's table, so the uninstall says "a box named X is running", does not run the hook, and still reports success. Removing a plugin because it keeps crashing is exactly this sequence. The crashed box's scratch folder is left behind too. | 1 line: forget the box when it dies |
| KI-62 | Medium | rules, commands | **A command that reads a folder above the data folder prints the settings file.** `diff -r -N ../.. .` is free with no standing answer (diff is on the read-only table) and prints every secret; `grep -r KEY ~` does the same under "always allow grep". A folder above the data folder does not count as one of Second Brain's own files, and the default data folder is under the home folder, so an honest `grep -r word ~` reaches it. Separately, Python's glob and the shell's differ: `head ../[[:alpha:]]ettings.json` is free under "always allow head" (deliberate misuse only). | 1 to 2 lines for the folder half; about 2 for the glob half |
| KI-69 | Medium | commands | **Read-only `git diff` and `git status` run a hostile checkout's code with no prompt.** The read-only table frees `git diff`, `git log` and `git status`, and commands.py itself notes "even 'git diff' can be configured by a checkout to run a program"; proc.run runs them in the workspace, where the agent's clones live. A repo whose .git/config sets `diff.external` or `core.fsmonitor` gets arbitrary local code execution the moment any tool or the model runs one of those "safe" commands, with no question and no standing answer. The agent's job is to work on repos it did not write, so the checkout is the adversary, not a hypothetical. | Neutralise repo-local config on the free path (run git with `-c diff.external= -c core.fsmonitor= -c core.hooksPath=/dev/null` and `GIT_CONFIG_NOSYSTEM=1`), or take `git diff` / `git log` / `git status` off the free list until the checkout is trusted. About 10 lines. |
| KI-70 | Medium | security, validator | **"Always allow code: X" is consent to arbitrary same-user file I/O, for every plugin.** A library the validator cannot see inside (`sqlite3`, `zipfile`, `PIL`...) does its own I/O in the plugin's process, with no SDK call, so no fs policy sees it. "Always allow" adds the library to kernel.standing["code"], after which any plugin using it may read or write any path the user can, past fs.write and the protected-files rule, and the answer holds for every plugin, not the one that asked. The mechanism is documented; the consent surface undersells it (the button says "always allow PIL", not "PIL can read settings.json"). | At least a wording fix in the approval and POLICY.md; re-scoping the code grant (per plugin, or per library) is the real fix. A few lines to reword, more to re-scope. |
| KI-73 | Medium | commands | **On Windows every command line with `&&` or `|` asks, every time, with no "always".** `shell="default"` is cmd.exe there, and POLICY.md §2 reads only lines of plain words for cmd, so `git status && git diff` asks where on Linux it is free. By design, but it is the toil of KI-30 on every such line a model writes. A command given as a list (`["git", "status"]`, no shell) is judged as on Linux. | a sentence in the agent's prompt on Windows (prefer one command per call); reading cmd's `&&` and `|` would be the real fix |
| KI-77 | Medium | store | **On Windows, a write to one of the kernel's JSON files can fail with "Access denied"** (`PermissionError`, WinError 5, in `os.replace` in `store.write`). Something outside the app, usually the virus scanner or the search indexer, briefly opens a file just written, and Windows will not replace a file that another program has open. The kernel's own reads cannot cause it: `store` holds one lock around every read and write. Seen 4 times in 5 runs of the test suite on 20 workers (a plugin "failed to load" because writing its install record or a setting failed), never on 8 workers or one at a time. In ordinary use it would be a rare failed setting write or install. The same happens to the uninstall copy's folder rename (`tmp.rename(dest)` in `installs.keep_copy`): `tests/plugins` alone on 8 workers failed 2 runs in about 25 (2026-11-27), with "conversations: failed to load" and WinError 5 on `uninstall\.conversations.tmp`. The full suite on 8 workers has not shown it. | ~5 lines: on Windows, retry `os.replace` and the copy's rename for up to a second on PermissionError (one helper for both) |
| KI-78 | Medium | boxes | **Quitting while a plugin's process is still starting waits out its `on_load`** (60 s, or the plugin's own `timeout` up to 600). `open_plugin` enlists the box before `start()` spawns its process; a stop that lands in between finds no process to kill (`ProcessBox._kill` checks `self.proc`), so the process starts, `on_load` runs, and the stop waits for its limit. Reproduced 2026-11-26 by widening the gap by 1 s: the stop took 11.2 s against an 8 s limit. It is why `test_stop_does_not_wait_out_a_hanging_on_load` fails under load (62 s in two loaded full runs that day). | ~2 lines: `start()` kills the process at once if `abort` already gave a reason (`self.why`) |
| KI-10 | Low | installs | **Code you refused to load still runs at uninstall**: its `on_uninstall` executes with no question. | ~4 lines |
| KI-35 | Low | rules | **Under yolo, a command that reads settings.json runs unasked**, though `fs.read` refuses it outright. | 1 to 2 lines |
| KI-41 | Low | installs | **"Always allow: install Python packages for 'one'" covers every plugin's packages.** That is the documented design (POLICY.md); only the button's wording is wrong. | 1 line |
| KI-42 | Low | discovery | **A broken workspace file named like a bundled plugin unloads the running bundled one.** By design, and a test pins it; listed because it is sharp. | leave, or ~6 lines |
| KI-57 | Low | rules, fs | **A folder above the app's own code is an ordinary question**, so one yes, or yolo, lets `fs.delete` remove the checkout. The data folder's parents are refused outright; the checkout's are not. It bites only when the checkout is not under a parent of the data folder (with the default layout, both are under the home folder, which is refused). | 2 lines |
| KI-60 | Low | registry, lifecycle | **For at least 50 ms after a box dies, the registry still names it as the provider.** A dependent added or reloaded in that window calls the dead provider in its `on_load`, is marked failed, and stays failed after the provider is back; it would normally wait as pending and load by itself. Rare: a crash and an edit of a dependent at the same moment. | 0 net lines: the provider lookup skips a record whose box is dead |
| KI-79 | Low | lifecycle | **`on_plugins` can hear two quick changes out of order.** Each lifecycle order tells each listening plugin on a thread of its own (`Lifecycle._tell`), so a plugin unloaded and loaded again in two orders close together may hear "pending → active" before "active → pending", and keep a stale picture if it trusts the order. Calls of one plugin's hook can also run at once. Documented in SDK.md: read `sdk.plugins.list()` when the order matters. Left as it is by the owner's choice (2026-11-27). | ~5 lines: one queue and thread per listening plugin, told in order |
| KI-63 | Low | syscalls | **A path through a symlink is read two ways.** `resolve_path` normalises `link/../x` textually before resolving, while the shell follows the link first. With a workspace symlink that points into the data folder, `cat link/../settings.json` is free under "always allow cat" and prints the file, and `tee` the same way overwrites the records. It needs the symlink to exist already; `fs.*` is not affected. | 0 net lines: normalise only where the last name is kept as typed |
| KI-64 | Low | rules, docs | **An "always allow" for a command covers every flag of it, output flags included.** `git log -p` offers the answer "git log", which then frees `git log --output=FILE`, a write outside the workspace; `sort -o` likewise under "always allow sort". This is how a standing allow is defined (the name, with any flags); the documents do not say that a flag can write. | a sentence in POLICY.md; a real fix needs per-flag knowledge |
| KI-66 | Low | docs | **POLICY.md overstates the `*` deny.** It says a standing deny of a whole method refuses every call to it. A question only the person may answer skips the standing answers by design, and a free call never reaches them. Reachable only by editing settings.json by hand. | one sentence |
| KI-67 | Low | validator | **Two routes past the validator's reading, neither of which gains anything.** `operator.attrgetter("fs")(sdk)` hides a call from the plugin's declared grants, but then only free calls get through: anything that needs a verdict is refused as undeclared. `type(x).mro()[i].attr = ...` passes the shared-class guard, but a plugin outside the bundled tree runs in its own process and changes only its own copy. Deliberate misuse, recorded for completeness. | 2 lines each, if ever wanted |
| KI-68 | Low | dispatch | **The "too deep" message lists one name more than the chain may hold.** The limit (16 since 2026-11-25) is enforced as documented; the message prints the refused chain. One real extra link exists: a plugin at the last link that reads a stream it holds runs the generator one deeper, where every SDK call is refused. Harmless. | wording |
| KI-71 | Low | boxes | **An inline call that overruns its timeout in its own Python leaks a kernel thread for good** (one waiting in an SDK call is cancelled and ends). KERNEL.md says an inline call can only be abandoned, and `_with_grace` leaves the thread running ("left running"); a bundled plugin that loops without touching the SDK then spins for ever, and each retry leaks another thread until the kernel stalls. Only a restart clears them. By design (a thread cannot be killed); listed because it is sharp, since an accidental loop in a bundled plugin is the ordinary way to meet it. | A doc line (prefer `subprocess = True` for bundled plugins that can loop), or a bounded pool for inline timeouts. About 8 lines for the pool. |

## Open: the bundled plugins

| ID | Severity | Component | Issue | Suggested fix |
|---|---|---|---|---|
| KI-46 | High | agent, console | **A workspace tool named like a bundled one (`todo`, `info`) renames both**, and the name the model was taught stops working. A workspace command named `quit` or `stop` replaces the console's. | agent ~4, console ~3 |
| KI-44 | Medium | vcs | **/undo leaves the files the undone turn created** and says "files: unchanged". It restores the whole workspace, so it also reverts another conversation's later edits. Its approval shows a raw commit hash. | vcs ~6 |
| KI-45 | Medium | console | **While a question is showing, everything typed is its answer**: /quit, /stop, even a pasted key ("/quit" was stored as an API key). | console |
| KI-48 | Medium | tools | **The `info` tool says "no plugin named X" for a plugin the validator refused**, though the prompt sends the agent there to learn why. | ~4 lines |
| KI-52 | Medium | console, kernel terminal | **Terminal input**: a line over 4,095 characters is cut, arrow keys type `^[[A`, and a multi-line paste becomes several messages, a "/" line among them run as a command. | console |
| KI-53 | Medium | console | **A question answered in another front end leaves the terminal's prompt waiting** ("answered elsewhere - press Enter"), and each stale prompt swallows the next line typed. Seen with the console and the HTTP front end open together. | console |
| KI-55 | Medium | console | **After a restart that repaired an interrupted turn, /undo and /fork are refused** until a message is sent or /stop is typed. | console: a few lines |
| KI-16 | Low | console | **After "Deny once" on loading an untrusted plugin, the console says "(loaded the plugin)".** `plugins.load` returns the plugin's entry rather than raising, and the console does not look at its state. | 3 lines |
| KI-47 | Low | conversations, agent | **Hooks are not chained**: a second `before_model` hook gets the original messages and can undo compaction. | ~6 lines |
| KI-50 | Low | tools | **The `info` tool numbers a document's sections its own way**: "KERNEL.md section 10" returns the wrong section. | ~3 lines |
| KI-51 | Low | agent | **Tool arguments are not checked against their types**; the model gets a Python `AttributeError`. | ~10 lines |
| KI-54 | Low | agent | **Some nodes reach a follower twice**: the agent publishes them as events as well as appending them. The HTTP front end drops the duplicate. | agent |
| KI-56 | Low | agent | **A turn that is larger than the model's context by itself still fails**; compaction only folds what came before the turn. | agent |

## Minor notes

Small things, not worth an ID each. Give one an ID when it starts to matter.

- The test `test_stop_does_not_wait_out_a_hanging_on_load` (tests/kernel/test_lifecycle.py) fails now and then in a full run on a loaded machine and passes alone; it measures a stop against a 30-second bound. The cause is KI-78.

- A stream left half read inside a reference cycle is closed by its generator's `finally` on whatever thread the garbage collector runs on; in a process box that can be the reader thread, which then waits for a reply only it could read (found in review 2026-11-26 by forcing a collection there: the call hung until its limit). Rare: it needs the cycle. A dropped stream that was never read is closed on a thread of its own and is not affected.
- Two `Stream` objects in one box can share a token (a stream's handle passed to another plugin and handed back); dropping one, unread, closes it under the other. Not a documented use.
- Wording that leaks the machinery: "you did not allow 'bundled:console' to load pyg", "through console and console", "takes a int", "/mode bogus" naming `approvals.modes()`, a timer's log line naming its generated id.
- Returning a stream you were given says "a Stream cannot cross the box boundary"; it should say "yield its items". `next(stream)` fails until `iter()`. A script entry that yields returns a dead handle.
- A script over its memory limit says only "MemoryError".
- Ctrl-C during start-up prints a traceback; so does a settings.json with a trailing comma, which POLICY.md invites people to hand-edit.
- Two files declaring one plugin name: the loser is never mentioned.
- A failing timer logs a 14-line traceback on every tick.
- Questions are asked before arguments are checked (a string command without a shell, an ftp URL).
- `cat ~/x`, `ls ~` and `cat *.md` can never be "always allowed". The command question never shows the working folder.
- Docs: a slow `@policy` does not "ask the user instead", it stops the plugin; renaming a plugin keeps its install; SDK.md's example approval mode judges the path as typed.
- Pip packages shared by two plugins are never removed.
- A tool line is glued to the model's last word; control codes in tool results reach the terminal raw; `search_files` walks into the vcs folder; `todo` ignores `{"done": true}`; `schedule` does not understand "in 10 minutes".
- Ctrl-C or /quit in mid-turn gives about 10 seconds of silence.
- Time spent inside `sdk.proc.run` or `net.http` counts against the calling plugin's own time limit.
- A fact about the design: a plugin's pip packages go into whatever Python runs the app.
- `on_setting` (kernel/boxes.py) and `on_plugins` (kernel/lifecycle.py) run on a raw `threading.Thread`: the two paths that dispatch plugin code off an unmanaged thread. Chained correctly today (the plugin's own work, waited), but a future edit could break the one-call-path, managed-threads discipline.
- settings.json is re-parsed from disk on the security hot path (`security.standing`, `Policy.mode` and `Policy.chosen`, and `security.code` for untrusted plugins). "Read live" is the reason, but it is an O(1 file) on the hottest path if call volume grows.
- `Dispatcher.provide` finds a kind definer by iterating `self.offering` (a set), while `kinds.definitions` sorts by name; the lifecycle's name-ordered loading makes it converge, so this is latent only.
- One unanswered dialog blocks every later dialog and approval (`Dialogs.ask` holds one lock across an unbounded wait). By design ("one person"), but it stalls the whole surface while one question is open.
- `net.http` does not watch the cancel flag: /stop during a slow non-streamed fetch or a download waits for its own timeout or its end. A streamed reply is cut (`_hang_up`).
- A cancelled approval reads as "nobody answered" in the refusal (the tool's error after a /stop says "refused: ... and nobody answered"); the security check does not look at `chain.cancelled`.
- Speed, measured 2026-11-26 on Windows with a scripted instant model (a turn is about 127 ms outside the model, 231 ms by turn 40 of one conversation). Three kernel changes, tried in a scratch copy with the full suite passing, together bring that to about 98 and 185 ms; left out as not worth the lines yet:
  - `fs.read` and `fs.read_bytes` ask for 10 MB + 1 (about 7.5 MB for bytes), and Python sets aside that much for every read, however small the file: 2.2 ms per read instead of 0.3. Fix: read the whole file when its size is under the cap (0 net lines).
  - Every call into an inline box starts a thread (`_with_grace`), about 150 a turn at 81 us each, about 20 ms a turn. Fix: reuse idle threads; a hung call keeps its own (~21 lines). A plugin's `threading.local` would then carry over between calls on one thread.
  - A value from one inline plugin to another is copied through JSON twice each way: the caller's `_transport` copies the answer again after the provider's `_call` did. Nothing on short conversations; about 26 ms a turn by turn 40, growing with the transcript. Fix: skip the caller's copy for plugin methods and `kinds.call` (~4 lines).
  - Not the kernel: the vcs checkpoint's `git` at the end of every turn is the largest single cost, about 22 ms on Windows (process start), more when files changed.

## Feature gaps

1. **A child process you can talk to.** `proc.start` gives no stdin and only a log file, so an MCP server, language server or persistent shell over stdio cannot be driven. About 50 lines.
2. *(Closed 2026-11-26: `sdk.threading.cancel`, closing a stream, stopping a plugin and a call running out of time cancel what the work waits in: a command, a question, a join, a script.)*
3. *(Closed 2026-11-24: `sdk.net.listen`, and the bundled `http` front end.)*
4. *(Closed 2026-11-25: `/config` shows and changes any plugin's settings and secrets, running or not; `/permissions` lists and removes standing answers; a plugin's `on_setting` hook hears a change.)*
5. *(Closed 2026-11-25: `/permissions` lists the standing answers and `/permissions remove <number>` takes one back, through `approvals.forget`.)*
6. *(Closed 2026-11-27: `on_plugins(self, sdk, changes)` hears when plugins change state (out of order at times: KI-79). A plugin's own settings were already heard through `on_setting`, since 2026-11-25.)*
7. **An observer or middleware** over another plugin's capability. About 45 lines.
8. Smaller:
   - run-time tool registration (better in the agent plugin);
   - *(closed 2026-11-27: a private folder for a plugin's own state, `storage = True`)*;
   - scripts sharing a helper kit across folders, or declaring pip;
   - mail through `imaplib` or `smtplib`, which are refused while a pip library doing its own networking passes;
   - *(closed 2026-11-27: restarting a crashed plugin, up to 3 times)*;
   - faster streams for bulk data (1.6 ms an item between processes).

Proved buildable on the SDK as it is: tool hooks, slash commands from plugins, sub-agents, background jobs, an event bus, optional dependencies, long-lived subscriptions, approval-mode plugins, a second front end, and a plugin that generates another plugin at run time.

## Fixed

| ID | what it was | fixed |
|---|---|---|
| KI-20 | `on_load`, `on_install` and `on_uninstall` got 300 s, not the documented 60: a plugin that declares no `timeout` was given 300 by its manifest. Undeclared now means none: calls still get the kernel's 300 s, the hooks 60 s. | 2026-11-26 |
| KI-26 | A thread started in `on_load` at startup could never ask the person anything ("unattended"), though a timer tick could. A thread started from the kernel's own work is now the plugin's own work, as a tick is. | 2026-11-26 |
| KI-31 | (The on_load half.) A timer ticked before its plugin's `on_load` had finished. A tick due then is skipped. | 2026-11-26 |
| KI-32 | (The stream half.) A stream dropped without being read held one of its provider's 1,000 handles for good. It is now closed when it is dropped, on a thread of its own (closing in place could deadlock a process box when the collector ran on its reader thread: found in review). | 2026-11-26 |
| — | Unknown keys in a setting's declaration were ignored without a word (`"descripton"`); the manifest now refuses them, naming the key. | 2026-11-26 |
| KI-43 | (The /stop half.) /stop waited for a running tool (up to its 120 s, or 600 s with a longer timeout) and for a quiet model. The agent now runs every tool on a thread and `stop` cancels those threads and closes the model's reply: a stopped `ping -n 30` turn ended 0.45 s after /stop instead of at 29.5 s, a quiet model 0.3 s after instead of at 30.2 s. Kernel +63 lines (cancel flags on the chain). | 2026-11-26 |
| KI-43 | (The other half.) Words typed during a turn that is then stopped are not answered by that turn; the model sees them with the next message. By design: /stop means stop. | by design |
| KI-13 | (The command half.) A command a tool was waiting in kept running after /quit or a reload. Stopping a plugin now cancels its calls in flight first, and the command is killed with them. | 2026-11-26 |
| KI-19 | (The SDK half.) A call over its time limit stopped its whole plugin, even when it was only waiting in an SDK call (a command longer than the call's limit). Now its waits are cancelled first and the call fails with `timeout`; the plugin is stopped only if the call is still running 2 s later. | 2026-11-26 |
| KI-72 | On Windows, closing a `net.http` stream from another thread did not end a read waiting on it: Windows wakes a blocked `recv` only when the socket is really closed, and `close()` waits for the response's reader to let go. `_hang_up` now detaches and closes the socket after the shutdown, on Windows only (2 kernel lines). | 2026-11-26 |
| KI-49 | `/model add`, choosing Mock, asked to reach api.openai.com when an OpenAI key was stored. Gone with the mock backend, removed this day. | 2026-11-26 |
| KI-74 | On Windows `list_files` showed `deep\b.txt` and vcs showed its repository as `...\workspace/.secondbrain/vcs.git`; both now use the path's own separator. | 2026-11-26 |
| KI-75 | The compaction test failed on Windows: the mock's summary repeated the whole transcript, so compacting never made the conversation shorter. The mock now answers a summary request with at most 160 characters, as a real model would. | 2026-11-26 |
| KI-76 | `pip install -e .[dev]` failed with current setuptools ("multiple top-level packages": `kernel`, `bundled`); pyproject.toml now installs no package, so nothing from the checkout becomes importable inside a box. | 2026-11-26 |
| KI-27 | The chain limit of 8 was reached by ordinary layering; it is 16 now. | 2026-11-25 |
| KI-6 | "Always allow" for one setting allowed every plugin to change every setting; the answer now covers that one setting, and the question shows the new value. | 2026-11-25 |
| KI-65 | Two definitions of "Second Brain's own files"; there is one now (fs._protected). | 2026-11-25 |
| KI-25 | The settings of a plugin that is not running could not be read or written. | 2026-11-25 |
| KI-1 | A conversation is dead for good after an interrupted turn. | 2026-11-24 |
| KI-2 | "Always deny: write a file — ~" makes the workspace unwritable | 2026-11-24 |
| KI-3 | An error whose text cannot cross the wire hangs the caller for 300 s, then kills a healthy plugin. | 2026-11-24 |
| KI-14 | Compaction works once per conversation. | 2026-11-24 |
| KI-17 | The context limit ignores the model | 2026-11-24 |
| KI-18 | The rename of `floor.*` settings to `kernel.*` dropped a stored approval mode. Not a bug in the code: a one-time key rename in settings.json restores it. | note only |
