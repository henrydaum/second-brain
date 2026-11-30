# Known issues

*The one list of known bugs, feature gaps and kernel cuts in Second Brain. Last full hunt: 2026-11-24. Last entry added: 2026-11-30 (feature gaps 12 and 13, MCP beyond tools and A2A; before it KI-92, a dict-valued secret the terminal could not set, fixed the same day). Before that 2026-11-29 (KI-90 and KI-91, with plugins.enable and disable; KI-86, with the files plugin, which also narrowed KI-44; KI-81 and KI-82, with @observe; before that the cuts and gaps rounds folded in: "Kernel cuts", "Feature gaps"). Last fixes: 2026-11-29, KI-7, 8, 11, 15, 23, 36, 46, 58 and 78, with the validator cut.*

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
| High | Something crashes, hangs, gets stuck or loses work; there is a way round (a restart, a reload, a command). | KI-12, KI-24 |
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
| KI-12 | High | discovery, docs | **A workspace plugin named like a bundled one replaces it without a word.** SDK.md's examples are named `agent`, `llm`; a copied `console` locks you out at the next start. | ~10 lines, and rename the examples |
| KI-19 | Medium | boxes | **A call over its time limit that runs on in its own Python stops the whole plugin** until it is loaded by hand. (A call that was waiting in an SDK call no longer does: see Fixed.) | ~8 lines (reload once) |
| KI-23 | High | lifecycle | **A plugin that failed on load because its provider was broken stays failed** after the provider is fixed and back; it loads only by hand. (The other half, the loser of a capability or kind clash, is fixed: see Fixed.) | ~3 lines: when a provider loads, set FAILED plugins that require it back to PENDING once |
| KI-24 | High | installs | **A first load that fails after pip or `on_install` leaves the install half done**: `on_install` runs again on every retry, and settings and packages are orphaned. | ~10 lines |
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
| KI-59 | Medium | wire, boxes | **A message the wire's reader cannot decode kills the reader thread silently.** The reader has no depth bound: nesting about 1,000 deep raises RecursionError, which `ProcessBox._read` does not catch. The thread dies with a traceback on the terminal, the box is not marked dead, and the call hangs to its time limit. A malformed `__bytes__` value does the same with nothing logged and the child left running. Through the SDK the writer refuses such messages first, so it takes a plugin that raised the recursion limit, or raw bytes on the pipe. The reader also accepts NaN, Infinity and lone surrogates that the writer refuses (harmless). | 1 line: decode errors become ProtocolError |
| KI-61 | Medium | lifecycle, installs | **Deleting a plugin after it crashed skips its `on_uninstall`.** The dead box stays in the dispatcher's table, so the uninstall says "a box named X is running", does not run the hook, and still reports success. Removing a plugin because it keeps crashing is exactly this sequence. The crashed box's scratch folder is left behind too. | 1 line: forget the box when it dies |
| KI-62 | Medium | rules, commands | **A command that reads a folder above the data folder prints the settings file.** `diff -r -N ../.. .` is free with no standing answer (diff is on the read-only table) and prints every secret; `grep -r KEY ~` does the same under "always allow grep". A folder above the data folder does not count as one of Second Brain's own files, and the default data folder is under the home folder, so an honest `grep -r word ~` reaches it. Separately, Python's glob and the shell's differ: `head ../[[:alpha:]]ettings.json` is free under "always allow head" (deliberate misuse only). | 1 to 2 lines for the folder half; about 2 for the glob half |
| KI-69 | Medium | commands | **Read-only `git diff` and `git status` run a hostile checkout's code with no prompt.** The read-only table frees `git diff`, `git log` and `git status`, and commands.py itself notes "even 'git diff' can be configured by a checkout to run a program"; proc.run runs them in the workspace, where the agent's clones live. A repo whose .git/config sets `diff.external` or `core.fsmonitor` gets arbitrary local code execution the moment any tool or the model runs one of those "safe" commands, with no question and no standing answer. The agent's job is to work on repos it did not write, so the checkout is the adversary, not a hypothetical. | Neutralise repo-local config on the free path (run git with `-c diff.external= -c core.fsmonitor= -c core.hooksPath=/dev/null` and `GIT_CONFIG_NOSYSTEM=1`), or take `git diff` / `git log` / `git status` off the free list until the checkout is trusted. About 10 lines. |
| KI-70 | Medium | security, validator | **"Always allow code: X" is consent to arbitrary same-user file I/O, for every plugin.** A library the validator cannot see inside (`sqlite3`, `zipfile`, `PIL`...) does its own I/O in the plugin's process, with no SDK call, so no fs policy sees it. "Always allow" adds the library to kernel.standing["code"], after which any plugin using it may read or write any path the user can, past fs.write and the protected-files rule, and the answer holds for every plugin, not the one that asked. The mechanism is documented; the consent surface undersells it (the button says "always allow PIL", not "PIL can read settings.json"). | At least a wording fix in the approval and POLICY.md; re-scoping the code grant (per plugin, or per library) is the real fix. A few lines to reword, more to re-scope. |
| KI-73 | Medium | commands | **On Windows every command line with `&&` or `|` asks, every time, with no "always".** `shell="default"` is cmd.exe there, and POLICY.md §2 reads only lines of plain words for cmd, so `git status && git diff` asks where on Linux it is free. By design, but it is the toil of KI-30 on every such line a model writes. A command given as a list (`["git", "status"]`, no shell) is judged as on Linux. | a sentence in the agent's prompt on Windows (prefer one command per call); reading cmd's `&&` and `|` would be the real fix |
| KI-90 | Low | syscalls/plugins | **A plugin the terminal's holder needs cannot be turned off, even to swap in a replacement.** `plugins.disable` refuses to stop the plugin holding the terminal or anything it loaded against, so the person cannot lock themselves out. Console requires only `conversations`, so the agent loop can be swapped (disable `agent`, enable your own); `conversations` and `database` cannot: a replacement providing the same capability fails "already provided" while the bundled one runs, and the bundled one cannot be turned off. Way round: with Second Brain closed, add the name to `"kernel.disabled"` in settings.json. Found while building disable (2026-11-29). | allow it when another plugin on disk provides everything the stopped one does (~6 lines), or leave it |
| KI-91 | Low | lifecycle, installs | **Two corners where the disabled list and the files drift apart.** A plugin turned off before it ever ran (so never installed) and then renamed starts on under its new name, and its old name stays on the list; one turned off before it ever ran and deleted while Second Brain was closed stays on the list for good. Both entries are inert unless a plugin of that name appears again, which then starts off (`plugins.list` says why). Installed plugins are carried over on rename and taken off at uninstall. Found while building disable (2026-11-29). | the startup sweep could drop names neither found nor installed, when every plugin folder read cleanly (~4 lines) |
| KI-89 | Low | syscalls | **A path written `//?/C:/...` or `\\localhost\C$\...` is not recognised as the place it names.** `resolve_path` strips only the backslash `\\?\` prefix, so deleting the workspace by such a spelling gets the ordinary "outside the workspace" question instead of the person-only one; `_protected` reads paths the same way. Found in review 2026-11-29; Windows only, and nobody writes it by accident. | strip the forward-slash and UNC-localhost forms in `resolve_path` (~2 lines) |
| KI-10 | Low | installs | **Code you refused to load still runs at uninstall**: its `on_uninstall` executes with no question. | ~4 lines |
| KI-35 | Low | rules | **Under yolo, a command that reads settings.json runs unasked**, though `fs.read` refuses it outright. | 1 to 2 lines |
| KI-41 | Low | installs | **"Always allow: install Python packages for 'one'" covers every plugin's packages.** That is the documented design (POLICY.md); only the button's wording is wrong. | 1 line |
| KI-42 | Low | discovery | **A broken workspace file named like a bundled plugin unloads the running bundled one.** By design, and a test pins it; listed because it is sharp. | leave, or ~6 lines |
| KI-57 | Low | rules, fs | **A folder above the app's own code is an ordinary question**, so one yes, or yolo, lets `fs.delete` remove the checkout. The data folder's parents are refused outright; the checkout's are not. It bites only when the checkout is not under a parent of the data folder (with the default layout, both are under the home folder, which is refused). | 2 lines |
| KI-60 | Low | registry, lifecycle | **For at least 50 ms after a box dies, the registry still names it as the provider.** A dependent added or reloaded in that window calls the dead provider in its `on_load`, is marked failed, and stays failed after the provider is back; it would normally wait as pending and load by itself. Rare: a crash and an edit of a dependent at the same moment. | 0 net lines: the provider lookup skips a record whose box is dead |
| KI-63 | Low | syscalls | **A path through a symlink is read two ways.** `resolve_path` normalises `link/../x` textually before resolving, while the shell follows the link first. With a workspace symlink that points into the data folder, `cat link/../settings.json` is free under "always allow cat" and prints the file, and `tee` the same way overwrites the records. It needs the symlink to exist already; `fs.*` is not affected. | 0 net lines: normalise only where the last name is kept as typed |
| KI-64 | Low | rules, docs | **An "always allow" for a command covers every flag of it, output flags included.** `git log -p` offers the answer "git log", which then frees `git log --output=FILE`, a write outside the workspace; `sort -o` likewise under "always allow sort". This is how a standing allow is defined (the name, with any flags); the documents do not say that a flag can write. | a sentence in POLICY.md; a real fix needs per-flag knowledge |
| KI-66 | Low | docs | **POLICY.md overstates the `*` deny.** It says a standing deny of a whole method refuses every call to it. A question only the person may answer skips the standing answers by design, and a free call never reaches them. Reachable only by editing settings.json by hand. | one sentence |
| KI-67 | Low | validator | **Two routes past the validator's reading, neither of which gains anything.** `operator.attrgetter("fs")(sdk)` hides a call from the plugin's declared grants, but then only free calls get through: anything that needs a verdict is refused as undeclared. `type(x).mro()[i].attr = ...` passes the shared-class guard, but a plugin outside the bundled tree runs in its own process and changes only its own copy. Deliberate misuse, recorded for completeness. | 2 lines each, if ever wanted |
| KI-68 | Low | dispatch | **The "too deep" message lists one name more than the chain may hold.** The limit (16 since 2026-11-25) is enforced as documented; the message prints the refused chain. One real extra link exists: a plugin at the last link that reads a stream it holds runs the generator one deeper, where every SDK call is refused. Harmless. | wording |
| KI-71 | Low | boxes | **An inline call that overruns its timeout in its own Python leaks a kernel thread for good** (one waiting in an SDK call is cancelled and ends). KERNEL.md says an inline call can only be abandoned, and `_with_grace` leaves the thread running ("left running"); a bundled plugin that loops without touching the SDK then spins for ever, and each retry leaks another thread until the kernel stalls. Only a restart clears them. By design (a thread cannot be killed); listed because it is sharp, since an accidental loop in a bundled plugin is the ordinary way to meet it. | A doc line (prefer `subprocess = True` for bundled plugins that can loop), or a bounded pool for inline timeouts. About 8 lines for the pool. |
| KI-80 | Low | lifecycle | **Whose work a plugin's `on_load` is depends on who loaded it.** At startup a thread started in `on_load` runs as the plugin's own work (KI-26's fix); after the person's `/plugins reload` the same thread runs as the person's (`sdk.caller` is `user`), with the person's standing answers. So a plugin can behave differently after a reload than after a restart. Seen by the gaps round (2026-11-25, before KI-26's fix), re-read against the code since, not re-run. | a design choice, not lines: root every `on_load` at the plugin |
| KI-82 | Low | boxes, observers | **A failing observer logs a full traceback on every event.** `kernel/observers.py` says "its observer ... failed" once until it works again, but the box logs every method that raises with its traceback (`Box._call`), so an observer of `"*"` that raises fills the log with one traceback per call. The same as a failing timer (Minor notes). Left as it is by the owner's choice (2026-11-29). | ~2 lines: no traceback for `observe:` calls |
| KI-83 | Low | observers, log | **A short or placeholder secret garbles the log and every error.** Since 2026-11-29 every stored `secret_` value of 4 characters or more, and every answer typed into a `type="secret"` dialog, reads `(secret)` in the log and in error messages too, not only in observer events. A placeholder key a local server documents (`ollama`, `lm-studio`) or a stray `test` typed into the key dialog blanks that word everywhere (`latest` becomes `la(secret)`); dialog answers are kept for the whole session, even after the key is replaced. | Raise the shortest hidden length for the log and errors (1 line), or forget answers once stored |
| KI-84 | Low | dispatch | **An error's secrets are hidden only if settings.json reads cleanly.** `Dispatcher.dispatch` suppresses only `Failed` while hiding, so an `OSError` reading settings.json (another program holding it, as in KI-77) replaces the call's own error, losing its type and code. With a damaged settings.json the log formatter writes lines unhidden, on purpose. | Suppress `Exception` there (1 line) |
| KI-85 | Low | config, observers | **A credential under a name without `secret_` is not treated as one.** Only the name says a setting is a secret, so a plugin that stores a key as `anthropic_key` keeps it in settings.json (which no plugin or command can read) but lets every plugin read it with `config.read`, and the log, errors, observers and approval questions show it plainly. Every bundled plugin that holds a key uses the prefix; AGENT_GUIDE.md tells the agent to. Guessing from the name was tried and dropped (2026-11-29): it is natural language, never reliable. | Treat a value stored from a `type="secret"` dialog's answer as a secret, whatever its name (kernel state, more than a few lines) |

## Open: the bundled plugins

| ID | Severity | Component | Issue | Suggested fix |
|---|---|---|---|---|
| KI-44 | Low | vcs | **/undo's approval shows a raw commit hash** (`git checkout <sha> -- :/a.txt`). Since 2026-11-29 /undo puts back only the files the undone turns changed (from the files plugin) and removes the ones they made; without the files plugin it still restores the whole workspace, reverting another conversation's later edits too. | describe the checkout in the question (vcs @policy, ~5 lines) |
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
| KI-86 | Low | files, commands | **The files list misses what a command changed without naming it.** `proc.run`'s `changed` (kernel/commands.py) compares only the paths a line names, before and after: `npm install`, `make`, `git checkout .`, a script's own output, a line with `>` or `$(...)`, `mv a dir/` (the new `dir/a`), and on Windows any shell line beyond plain words report nothing. What a library in `run_python` writes without `sdk.fs`, a `proc.start` program and the person's own calls outside a turn are never seen. A file that something else changes while a command naming it runs (a server's log under `tail`, a parallel helper's edit) is reported as the command's. A file made, one changed and a folder made all read "changed". By design (2026-11-29): a hint, never a promise. | none planned |
| KI-93 | Low | syscalls/plugins, lifecycle | **Enable may turn on a plugin the person was not named.** The `plugins.enable` question lists the turned-off plugins it needs, worked out when the call is judged; the lifecycle worker works the list out again when it carries the order out. If a plugin is turned off or a file is edited in the milliseconds between, the worker can turn on one the question did not name. Found by reading in review (2026-11-30), not reproduced. | Carry the approved list in the order and ask again on a mismatch, about 5 lines |

## Minor notes

Small things, not worth an ID each. Give one an ID when it starts to matter.

- Enabling a plugin whose turned-off dependencies cannot load (two that require each other, or one that waits for something nothing provides) still asks and takes them off the disabled list, then loads nothing; the plugin stays pending with its usual "waiting for" error. Seen in review, 2026-11-30.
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
- The validator (2026-11-29, found in review): any string with a format field reaching a dunder is refused, docstrings included, even if it is never formatted (`'see {obj.__dict__}'`; `__class__` is allowed); and the in-place rule would refuse a method called through a lower-case standard-library class (`deque.append(q, x)`). Both rare.
- Deleting the whole workspace is a person-only question, so like every such question it skips the person's standing "always deny fs.delete" and is still asked under the person's lockdown (KI-66 says the same of the `*` deny).
- A tool line is glued to the model's last word; control codes in tool results reach the terminal raw; `search_files` walks into the vcs folder; `todo` ignores `{"done": true}`; `schedule` does not understand "in 10 minutes".
- Ctrl-C or /quit in mid-turn gives about 10 seconds of silence.
- Time spent inside `sdk.proc.run` or `net.http` counts against the calling plugin's own time limit.
- A fact about the design: a plugin's pip packages go into whatever Python runs the app.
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

1. *(Closed 2026-11-27: `proc.start(stdio=True)` with `proc.write` and `proc.read`, and `env` to add a server's API key; the mcp plugin reaches stdio servers. Kernel +96 lines.)*
2. *(Closed 2026-11-26: `sdk.threading.cancel`, closing a stream, stopping a plugin and a call running out of time cancel what the work waits in: a command, a question, a join, a script.)*
3. *(Closed 2026-11-24: `sdk.net.listen`, and the bundled `http` front end.)*
4. *(Closed 2026-11-25: `/config` shows and changes any plugin's settings and secrets, running or not; `/permissions` lists and removes standing answers; a plugin's `on_setting` hook hears a change.)*
5. *(Closed 2026-11-25: `/permissions` lists the standing answers and `/permissions remove <number>` takes one back, through `approvals.forget`.)*
6. *(Closed 2026-11-27, redone 2026-11-29: `@observe("plugins")` hears when plugins change state, in order; `@observe("settings")` hears a plugin's own settings changed from outside. They replaced `on_plugins` and `on_setting`.)*
7. *(Observers closed 2026-11-29: `@observe("fs.write")`, `"fs.*"` or `"*"` hears calls after the fact, and cannot change them; +243 kernel lines, kernel/observers.py.)* Middleware stays out: one plugin silently changing every call to `fs.write` makes the chain hard to reason about; where wrapping is wanted, the provider offers a hook kind, as `conversations` does.
8. Smaller:
   - run-time tool registration (better in the agent plugin);
   - *(closed 2026-11-27: a private folder for a plugin's own state, `storage = True`)*;
   - scripts sharing a helper kit across folders, or declaring pip (KI-40: refusing the declaration with a message is ~2 lines; a real install with a record ~15);
   - mail through `imaplib` or `smtplib`, which are refused while a pip library doing its own networking passes;
   - *(closed 2026-11-27: restarting a crashed plugin, up to 3 times)*;
   - faster streams for bulk data (1.6 ms an item between processes): fine for text, slow for media.
9. **Connections other than HTTP**: raw TCP and WebSockets, for mail servers, database protocols and chat services. Today only through a helper program over stdio, which the policy can approve only as a whole command. The likeliest next door; it would also settle the `imaplib` inconsistency above. Not sized.
10. **Desktop integration**: opening a link or file with its default app, notifications, the clipboard. Reachable now through commands (`start`, `open`, `xdg-open`); a gap only if approval finer than "this command" is wanted. Not sized.
11. **Devices**: microphone, camera, serial ports. Only if Second Brain goes that way.
12. **MCP beyond tools** (the `mcp` plugin; noted 2026-11-30). The plugin is a client for tools only: the startup handshake, listing and calling tools, cancelling, over HTTP or a program it starts, with a fixed bearer token. Every row below is plugin work, not kernel; the order is by usefulness.

    | Missing | What it is | Fit and rough size |
    |---|---|---|
    | Elicitation | A server asks the person a question in the middle of a call | Maps directly onto the kernel's dialogs. Small. |
    | OAuth | The sign-in flow MCP specifies for remote servers | Many hosted servers require it, so bearer-only shuts them out. Medium, plus a browser step during setup. |
    | MCP Apps | A tool result points to an HTML page (`_meta.ui.resourceUri`) | The adapter in `docs/WEB_PLAN.md`: fetch it with `resources/read` and the shell shows it as a popup frame. Medium, after web step 4. |
    | Second Brain as a server | Other hosts (Claude Desktop, Claude Code, Cursor) use Second Brain's tools and memory | A separate plugin offering the `tool` kind's members over MCP; calls from outside count as the person's own, as over HTTP. Medium. |
    | Tool-list changes, rich results | `notifications/tools/list_changed`; images and `structuredContent` in results | Results are flattened to text today. Small each. |
    | Resources, prompts, sampling | Files and data, prompt templates, a server asking the person's model to think | Secondary. Sampling raises cost and approval questions. |

    *(See also gap 13, A2A, for agents rather than tools.)* Some of the standards around MCP are still settling, among them MCP Apps, Google's A2UI, AG-UI and WebMCP. The rule for all of them, from `docs/WEB_PLAN.md`: compatible where it costs nothing, never dependent.
13. **A2A, Agent2Agent** (noted 2026-11-30). This is the open protocol, under the Linux Foundation, for handing a job to an agent someone else runs.
    - **How it works.** An Agent Card at `/.well-known/agent-card.json` says what the agent does and where it is. You send it a message, which opens a task with states (submitted, working, input-required, completed, failed, canceled). Results come back as artifacts. JSON-RPC 2.0 over HTTP.
    - **Updates come three ways:** streamed (`message/stream`, server-sent events, picked up again with `tasks/resubscribe`), polled (`tasks/get`), or pushed to a webhook you register.
    - **Using other agents** (an `a2a` plugin, beside `subagents`; about the size of the `mcp` plugin, ~450 lines; all plugin work):
      - each configured agent is offered as a tool or a subagent;
      - progress becomes a stream through `net.http`;
      - input-required becomes a dialog, or a question back to the calling agent;
      - artifacts become workspace files, and `/stop` cancels the task;
      - the first call to each agent asks the person, since it sends data out, and "always" settles it.
    - **No webhooks needed for this.** Streaming covers a task while it runs, and polling `tasks/get` on a timer (`sdk.timers.every`) covers one that outlives the stream. A webhook would need an address the remote agent can reach. `sdk.net.listen` serves on 127.0.0.1 only, and the http plugin's rule is never to expose the port to the open internet (no `tailscale funnel`). So webhooks work only for an agent on the same computer or tailnet, and the plugin shouldn't ask for them otherwise.
    - **Being used by other agents** (an `a2a_server` plugin) is valuable but waits on a trust design. Over HTTP, a request counts as the person's own; a remote agent is not the person. So its tasks must run on a chain that doesn't start with the person: in lockdown, or asking for everything that isn't free. That runs straight into approval fatigue, so the design comes before any code. It should listen on its own port with `sdk.net.listen`, keeping the http plugin independent, and it has the same reachability limit: an agent on the internet can't reach it without a relay.
    - **Priority:** behind gap 12. MCP has far more real use. Using other agents is cheap and safe whenever it's wanted; serving them waits on the trust design.

Not kernel gaps (the gaps round, 2026-11-25, built each against the real bundled tree):

- **File watching**: `timers.every(1)` and `fs.list(details=True)`, the kernel's own plugin watcher's method; about 3 s from a file landing to a turn starting.
- **One-shot timers**: a thread with a sleep (it keeps the starter's chain and tags), or a timer that cancels itself on its first tick. A `once=` on `timers.every` would be ~4 lines and a second spelling of these; a sentence in SDK.md is enough.
- **Publish and subscribe between plugins**: a kind with listener members, found live through `kinds.list`; a kernel bus would be a second copy of kinds.
- **Progress a front end shows**: a `progress` or `status` event type in the console and http plugins, about 5 lines each. Today a background job can only send `text`.

Proved buildable on the SDK as it is: tool hooks, slash commands from plugins, sub-agents, background jobs, an event bus, optional dependencies, long-lived subscriptions, approval-mode plugins, a second front end, a plugin that generates another plugin at run time, a folder watcher that starts turns, and a server-sent-events feed pushed into a conversation.

## Kernel cuts

*The cap is 10,000 lines (`wc -l main.py kernel/*.py kernel/syscalls/*.py`, docstrings and comments included). On 2026-11-29, after the validator cut, the fixes of that day and the guards put back by name, the kernel is 9,811 lines: 189 left, room for the next door (feature gap 9, roughly 50 to 100). The candidates come from the cuts round (CUTS.md, written at f786364 and 9,620 lines; "measured" there means the cut was made in a scratch copy and that area's tests run), brought up to date against the code. Like a bug, a cut is listed here and taken only when the owner picks it.*

**Worth taking**, in order:

| cut | lines | how sized | why it can go |
|---|---|---|---|
| Prose: eleven module docstrings over 12 lines (as the cuts round counted them: listen 19, threads 17, boxes, security and config 15, seven at 14); the long docstrings in `plugin.py` (`Plugin` 51, `policy` 23, `capability` 20), which SDK.md gives in full; the stdio docstrings added to `proc.py` | about -100 | estimated | Nothing lost that a doc does not hold. Keep `wire.py` (the protocol), `Question.data`'s field list, and the syscall method docstrings (`info.describe` serves them to the agent) |
| `memory_mb`: the declaration, its checks and the ceiling | about -10 | the earlier round's estimate | It has no effect on Windows or macOS, and no bundled plugin sets it |

The first, prose, would leave about 330 under the cap.

**Possible, if lines run short.** Each is a feature for plugin authors that no bundled plugin uses today:

| cut | lines | note |
|---|---|---|
| plugin-offered approval modes (`JUDGE_TIMEOUT`, plugins as members of the kind `approval_mode`) | about -110 | No bundled plugin offers one; tenet 4 names it, so the tenet would change too |
| `subprocess = True` | about -10 | No bundled plugin sets it. (`autoload` was cut on 2026-11-29: the person turns plugins off with `plugins.disable` now) |
| `approvals.in_force` | about -7 | No bundled caller |
| `net.http` gzip and deflate | about -35 | Servers send plain text when asked for it; a few will not |
| install rename tracking | about -39 | It moves a renamed plugin's settings and storage folder; without it a rename loses them |

**Ruled out since the cuts round**, and why:

- **Inbound HTTP out of the kernel** (`syscalls/listen.py` and `net.listen`, -258). The web app framework depends on it: the shell's port, and requests rooted at the person (`user → http → app`), which is what gives each app its own approvals. Moving it would also let bundled code use `open()`, `exec` and the like, a trap AGENTS.md records on purpose.
- **The read-only command table** (`commands.py`, -184). Without it every `git status` asks once, and lockdown work (subagents, the timekeeper) cannot run one until the person says "always". MCP servers and apps bring questions of their own, so approval fatigue argues for keeping it.
- **`proc.start`, `status`, `stop`** (-125). They now carry stdio programs and MCP servers.
- **The Windows branches** (-30). Windows is where Second Brain runs day to day.
- **`timers.list`, `scripts.list`, `app.restart`, `plugins.unload` and `reload`**. The http plugin's bridge and the console use them; cutting each costs a plugin edit as well.

**Already taken** since the cuts round: the validator's run-time import machinery (2026-11-29, -207, then +37 for guards put back the same day: it imported every pure standard-library module and followed `module.attr.attr` for real; it now reads names only. Put back by name, at the owner's choice, because nothing legitimate needs them: a module reached through another (`random._os`), a module under another name (`j = json`), a pure module's own data changed (`types_map[...] =`, `knownfiles.append`), format fields that reach internals, and star imports. Left out, because honest code does them: another object's private parts (`other._x` in `__eq__`) and string annotations read as code (`typing.get_type_hints`, which would run them, is still refused)); `by_hand` no longer names the terminal; `plugins.list` has no branch for a missing lifecycle; Second Brain's own files have one definition (`fs._protected`). Before it (research/kernel-plan): the old settings shapes, dead names, the pushed method table, hard-link defences, `sdk.call`, `--check`, and a first prose trim.

**Must not be cut** (the cuts round's list, still true): `dispatch.py`, the verdict order, `Chain` and the standing answers; `threads.py` (the chain on threads) and `handles.py` with the pull streams; the hash check of the bytes the manifest read; the validator's import classification and banned builtins; `commands.segments`, `command_prefix`, `RUNS_ANYTHING` and `_names_own_file`; the watcher's same-twice rule, `installs.unsafe`, lockdown, closed kinds, `@policy`, timers and dialogs.

## Fixed

| ID | what it was | fixed |
|---|---|---|
| KI-92 | A secret setting that holds a dict could not be set from the terminal: `/config <plugin>.secret_<name>` wrote the hidden answer as plain text, which `config.write` refuses for a dict default, so `mcp.secret_tokens` and `mcp.secret_env` could only be set by editing settings.json. The hidden answer is now read the way a typed value is, as JSON for a dict. | 2026-11-30 |
| KI-58 | Code piped into a bare interpreter ran without a question: `cat prog.py \| python3` (also `python` and `node`) was free, because a bare interpreter matched the read-only row kept for `python3 --version`. A program that runs anything is read-only now only with one of its listed flags; `python3 --version` stays free. Kernel 0 net lines. | 2026-11-29 |
| KI-87 | After the validator cut, a star import from a pure module was not checked (`from posixpath import *` then `exists('x')` passed as trusted). Star imports are refused now, but from the plugin API: what one brings in cannot be read by name. | 2026-11-29 |
| KI-88 | After the validator cut, any attribute named `main`, `_main` or `_test` after a pure module was refused as a command-line entry point (`argparse.Namespace.main`). Now only one after a lower-case name, a module's. | 2026-11-29 |
| KI-7 | `fs.delete(".")` deleted the whole workspace, vcs history included, without asking. Deleting the workspace folder itself asks now, and only the person may answer (no approval mode, no "always"), so a reset is still possible; what is in it is deleted as before. Kernel +5 lines. | 2026-11-29 |
| KI-8 | Editing a pip version (`six>=1.0` to `six>=1.1`) uninstalled the package for good. An install's packages are matched by distribution now, not by the spec's text, and a package that went missing since is installed again at the next load. Kernel +1 line. | 2026-11-29 |
| KI-11 | A workspace plugin providing a bundled capability (`web`, `tools`) took it over at the next start, by alphabetical load order. Bundled plugins load first now, and a bundled plugin defines a kind before another plugin of an earlier name does; the other one fails "already provided" (or "already defined") and loads once the bundled one stops (KI-23). Kernel +2 lines. | 2026-11-29 |
| KI-15 | One invalid byte typed or pasted ended the session. The terminal's input replaces an undecodable byte now, as its output already did. Kernel +1 line. | 2026-11-29 |
| KI-23 | The loser of a capability or kind clash stayed failed for ever once the winner was gone. A plugin that failed with `conflict` is tried again whenever another plugin stops or dies, after the others, so an edited or restarted plugin keeps what it provided (found in review: without that, an edit handed the capability to the copy). (The other half, a plugin that failed in its `on_load` because its provider was broken, still stays failed until loaded by hand.) Kernel +11 lines. | 2026-11-29 |
| KI-36 | Any plugin could unload the console, leaving a dead terminal. Unloading the plugin holding the terminal, or a plugin it requires (found in review: unloading `conversations` stopped the console), is refused now (`never`); reloading either still works. Kernel +4 lines. | 2026-11-29 |
| KI-46 | A workspace tool named like a bundled one (`todo`, `info`) renamed both, and a workspace command named `quit` or `stop` replaced the console's. The bundled tool keeps its plain name now, and the console and the HTTP page run the bundled command of a name first. | 2026-11-29 |
| KI-78 | Quitting while a plugin's process was still starting waited out its `on_load`: a stop that came before the process existed had nothing to kill. `ProcessBox.start` kills the new process at once if a stop already gave a reason. The validator cut (Kernel cuts) made the race happen every time in `test_stop_does_not_wait_out_a_hanging_on_load`: 62 s, 0.27 s with the fix. Kernel +2 lines. | 2026-11-29 |
| KI-81 | A secret could reach an observer as a plain value: an API key typed into `/model add` (the answer to `dialog.ask`, then `set_key`'s argument), and a token mcp revealed and put in a request's `Authorization` header or a server's environment. Observers now get every secret hidden by value: each stored `secret_` setting's value, and each answer to a dialog asked with the new `type="secret"` (which the console uses for keys and the HTTP page shows as a password field), read `(secret)` wherever they appear. | 2026-11-29 |
| KI-79 | `on_plugins` could hear two quick changes out of order: each lifecycle order told each listening plugin on a thread of its own. `@observe("plugins")`, which replaced it, tells each observing plugin on one queue and one thread, in order (tests/kernel/test_observers.py). | 2026-11-29 |
| KI-13 | A `proc.start` program outlived what started it: it survived its plugin's reload, deletion and uninstall. Now every program a plugin starts ends when the plugin stops (`Proc._drop`, at withdraw); one a script starts in the background still outlives the script, since a script ending is not its work going away. Kernel +3 lines. | 2026-11-27 |
| KI-77 | On Windows, swapping a file or folder into place (`store.write`'s JSON records, the uninstall copy in `installs.keep_copy`, a renamed plugin's copy and storage) failed "Access denied" when a virus scanner or indexer had just opened what was written; a plugin then "failed to load". `store.replace` now retries for up to a second (`RETRY`). `tests/plugins` alone on 8 workers: 0 failed runs in 25, was 2 in about 25; the full suite on 20 workers: none in 3 runs, was a test or two most runs. Kernel +15 lines. | 2026-11-27 |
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
