# Known issues

*The one list of known bugs and gaps in Second Brain. Last full hunt: 2026-11-24.*

## How this list is used

Second Brain has bugs and always will. The rule for them is Henry's, by analogy with video games: the bugs worth fixing are the ones that **crash, hang, lose work, or add toil every time**. A loophole that nobody trips over in ordinary use is written down and left alone. So:

- **When you see a bug, add it here.** Give it the next number; numbers are never reused. Say what goes wrong in one or two sentences, where, and the smallest fix you can see.
- **Do not fix a bug just because it is listed.** The owner picks. A fix that adds a mechanism is held to a higher bar than one that moves two lines.
- **When a bug is fixed, move its line to "Fixed" at the end**, with the date.

Each entry has a **kind**:

| kind | meaning |
|---|---|
| breaks | a crash, a hang, a stuck state or lost work; the first to fix |
| toil | friction that repeats: a needless question, a missing command, a limit hit in ordinary use |
| wrong | output or behaviour that misleads, without breaking anything |
| loophole | a safety rule with a hole; it matters only if something walks through it |

Every entry below was reproduced by running it during the hunt of 2026-11-24, by one of two independent teams or by both. The fix sizes are estimates.

## Open: the kernel

| # | kind | where | what goes wrong | smallest fix |
|---|---|---|---|---|
| 4 | loophole | kernel commands | **`uniq a.txt /any/path` is judged read-only**; its second operand is an output file it overwrites, anywhere, with no question. | 2 lines |
| 5 | loophole | kernel rules | **One question for two places.** A download to a new site asks about the site only, and the same yes writes the file, unnamed. A move between two outside folders names only the source. | ~10 lines |
| 6 | loophole | kernel config | **"Always allow" for one setting lets every plugin change every setting**, secrets included, silently; the question never shows the new value. | 1 to 4 lines |
| 7 | breaks | kernel fs | **`fs.delete(".")` deletes the whole workspace**, vcs history included, without asking. | 2 to 3 lines |
| 8 | breaks | kernel installs | **Editing a pip version uninstalls the package** (`six>=1.0` to `six>=1.1`), for good. The same fix makes a package that went missing get reinstalled. | ~4 lines |
| 9 | loophole | kernel manifest | **A plugin named `kernel` writes the kernel's settings** at install: a setting default of "yolo" switches your approval mode, unasked. | 2 lines |
| 10 | loophole | kernel installs | **Code you refused to load still runs at uninstall**: its `on_uninstall` executes with no question. | ~4 lines |
| 11 | breaks | kernel registry | **A workspace plugin that provides a bundled capability (`web`, `tools`) takes it over at the next start**; the bundled one fails "already provided". Alphabetical load order decides. | 1 line: bundled first |
| 12 | breaks | kernel discovery, docs | **A workspace plugin named like a bundled one replaces it without a word.** SDK.md's examples are named `agent`, `llm`, `mock`; a copied `console` locks you out at the next start. | ~10 lines, and rename the examples |
| 13 | breaks | kernel proc | **Commands outlive what started them.** A command the agent runs survives /quit; a `proc.start` program survives its plugin's reload, deletion and uninstall. | ~12 lines |
| 15 | breaks | kernel main | **One invalid byte typed or pasted ends the session.** | 1 line |
| 19 | breaks | kernel | **One call over its time limit stops the whole plugin** until it is loaded by hand. The agent can lose its tools for the session. SDK.md never says so. | 1 line (say so) to ~8 (reload once) |
| 20 | breaks | kernel | **`on_load`, `on_install` and `on_uninstall` get 300 s, not the documented 60**, and hold up every other load meanwhile. A hanging `on_uninstall` delays quitting by 5 minutes; a hanging `on_load` blanks the screen at start. | 1 line: no default timeout unless declared |
| 21 | toil | kernel | **Quitting waits 5 + 5 s for each stuck plugin, one after another** (31 s seen), and a second Ctrl-C does nothing. | ~6 lines for a second Ctrl-C |
| 22 | breaks | kernel | **Nested calls with equal limits kill the caller first**, and it never sees a timeout error. | ~7 lines |
| 23 | breaks | kernel | **The loser of a capability or kind clash stays failed for ever** once the winner is gone, and so does a plugin that failed on load because its provider was broken. | ~8 lines |
| 24 | breaks | kernel | **A first load that fails after pip or `on_install` leaves the install half done**: `on_install` runs again on every retry, and settings and packages are orphaned. | ~10 lines |
| 25 | toil | kernel | **The settings of a plugin that is not running cannot be read or written**, so a plugin that fails for want of a key cannot be given one from inside the app. | ~4 lines |
| 26 | toil | kernel | **A thread started in `on_load` can never ask the person anything** ("unattended"), though a timer tick can. | 1 to 3 lines |
| 27 | breaks | kernel | **The chain limit of 8 is reached by ordinary layering**: a helper's `run_python` calling a plugin that calls another that calls `db` fails `too_deep`. | 1 line: 12 or 16 |
| 28 | loophole | kernel | **Commands: the first argument counts as a sub-command for every program.** "Always allow" on `rm a1` also covers `rm a1 -rf ~/x`, while `touch t1` covers only `touch t1`. | ~5 lines |
| 29 | toil | kernel | **vcs asks on every turn when the conversation's title has ( ) & ; |** in it, even after "Always allow git commit", and /fork titles do. | 1 line in vcs |
| 30 | toil | kernel | **Common read-only commands ask every time**: `head -5`, `tail -20`, `git status -sb`, `git log -3`, `du -sh`, `grep`, `echo`, `date`. | ~7 lines |
| 31 | toil | kernel | **A timer ticks before `on_load` has finished**, and a tick that needs approval asks at every tick after "Deny once". | 3 lines + ~4 |
| 32 | breaks | kernel | **A handle that is dropped is never released.** After 1,000 the provider hands out nothing, streams included. `sdk.stream.close(handle)` works but is undocumented. | a doc line, or 3 lines |
| 33 | breaks | kernel | **`fs.list` fails for a whole folder if one file name is not UTF-8**; `fs.search` too. | ~3 lines each |
| 34 | breaks | kernel | **A workspace folder that cannot be created is used anyway**, unloading every workspace plugin. | 0 net lines |
| 35 | loophole | kernel | **Under yolo, a command that reads settings.json runs unasked**, though `fs.read` refuses it outright. | 1 to 2 lines |
| 36 | breaks | kernel | **Any plugin may unload the console**, leaving a dead terminal. | a few lines |
| 37 | breaks | kernel | **Two copies of the app on one data folder** both load everything and both run uninstalls. | ~8 lines |
| 38 | breaks | kernel | **A folder plugin that writes a data file beside its code is "changing" for ever**; its edits never load. | 1 line |
| 39 | breaks | kernel | **Saving a plugin once without one of its settings discards the stored value**, an API key included. | 1 to 2 lines |
| 40 | toil | kernel | **A script cannot declare pip packages**; `pip = [...]` in a script is silently ignored, so the approval is followed by ModuleNotFoundError. | ~4 lines |
| 41 | wrong | kernel | "Always allow: install Python packages for 'one'" covers every plugin's packages. This is by design (POLICY.md); only the button's wording is wrong. | 1 line |
| 42 | wrong | kernel | A broken workspace file named like a bundled plugin unloads the running bundled one. This is by design, and a test pins it. | leave, or ~6 lines |

## Open: the bundled plugins

| # | kind | where | what goes wrong | smallest fix |
|---|---|---|---|---|
| 16 | wrong | plugin console | **After "Deny once" on loading an untrusted plugin, the console says "(loaded the plugin)".** My code from today: `plugins.load` returns rather than raises. | 3 lines |
| 43 | toil | plugin | **/stop does not stop a running tool**; it waits up to 120 s, and words typed after /stop are never answered. | agent ~8, console ~6, or tools ~15 |
| 44 | wrong | plugin | **/undo leaves the files the undone turn created** and says "files: unchanged". It restores the whole workspace, so it also reverts another conversation's later edits. Its approval shows a raw commit hash. | vcs ~6 |
| 45 | toil | plugin | **While a question is showing, everything typed is its answer**: /quit, /stop, even a pasted key ("/quit" was stored as an API key). | console |
| 46 | breaks | plugin | **A workspace tool named like a bundled one (`todo`, `info`) renames both**, and the name the model was taught stops working. A workspace command named `quit` or `stop` replaces the console's. | agent ~4, console ~3 |
| 47 | wrong | plugin | **Hooks are not chained**: a second `before_model` hook gets the original messages and can undo compaction. | ~6 lines |
| 48 | toil | plugin | **The `info` tool says "no plugin named X" for a plugin the validator refused**, though the prompt sends the agent there to learn why. | ~4 lines |
| 49 | toil | plugin | **`/model add`, choosing Mock, asks to reach api.openai.com** when an OpenAI key is stored. | ~4 lines |
| 50 | wrong | plugin | **The `info` tool numbers a document's sections its own way**: "KERNEL.md section 10" returns the wrong section. | ~3 lines |
| 51 | wrong | plugin | **Tool arguments are not checked against their types**; the model gets a Python `AttributeError`. | ~10 lines |
| 52 | toil | plugin | **Terminal input**: a line over 4,095 characters is cut, arrow keys type `^[[A`, and a multi-line paste becomes several messages, a "/" line among them run as a command. | console |
| 53 | toil | plugin console | **A question answered in another front end leaves the terminal's prompt waiting** ("answered elsewhere - press Enter"), and each stale prompt swallows the next line typed. Seen with the console and the HTTP front end open together. | console |
| 54 | wrong | plugin agent | **Some nodes reach a follower twice**: the agent publishes them as events as well as appending them. The HTTP front end drops the duplicate. | agent |
| 55 | toil | plugin console | **After a restart that repaired an interrupted turn, /undo and /fork are refused** until a message is sent or /stop is typed. | console: a few lines |
| 56 | wrong | plugin agent | **A turn that is larger than the model's context by itself still fails**; compaction only folds what came before the turn. | agent |

## Rough edges

- Wording that leaks the machinery: "you did not allow 'bundled:console' to load pyg", "through console and console", "takes a int", "/mode bogus" naming `approvals.modes()`, a timer's log line naming its generated id.
- Returning a stream you were given says "a Stream cannot cross the box boundary"; it should say "yield its items". `next(stream)` fails until `iter()`. A script entry that yields returns a dead handle.
- A script over its memory limit says only "MemoryError".
- Ctrl-C during start-up prints a traceback; so does a settings.json with a trailing comma, which POLICY.md invites people to hand-edit.
- Two files declaring one plugin name: the loser is never mentioned.
- Unknown keys in a setting's declaration are silently ignored.
- A failing timer logs a 14-line traceback on every tick.
- Questions are asked before arguments are checked (a string command without a shell, an ftp URL).
- `cat ~/x`, `ls ~` and `cat *.md` can never be "always allowed". The command question never shows the working folder.
- Docs: a slow `@policy` does not "ask the user instead", it stops the plugin; renaming a plugin keeps its install; SDK.md's example approval mode judges the path as typed.
- Pip packages shared by two plugins are never removed.
- A tool line is glued to the model's last word; control codes in tool results reach the terminal raw; `search_files` walks into the vcs folder; `todo` ignores `{"done": true}`; `schedule` does not understand "in 10 minutes".
- Ctrl-C or /quit in mid-turn gives about 10 seconds of silence.
- Time spent inside `sdk.proc.run` or `net.http` counts against the calling plugin's own time limit.
- A fact about the design: a plugin's pip packages go into whatever Python runs the app.

## Gaps: what the kernel cannot do yet

1. **A child process you can talk to.** `proc.start` gives no stdin and only a log file, so an MCP server, language server or persistent shell over stdio cannot be driven. About 50 lines.
2. **Cancelling a call in flight.** Only streams can be closed; a slow tool runs to its end after /stop. About 40 lines, or 15 in the tools plugin.
3. *(Closed 2026-11-24: `sdk.net.listen`, and the bundled `http` front end.)*
4. **Settings from outside the plugin**: for a plugin that is not running (25), and a person-facing command to set any plugin's setting or secret; today only `/model key` exists.
5. **Seeing and revoking standing answers.** An "Always deny" cannot be undone from inside the app, which is what makes 2 bite.
6. **Lifecycle events.** Plugins must poll `plugins.list()` and miss quick reloads; there is no hook when a setting changes.
7. **An observer or middleware** over another plugin's capability. About 45 lines.
8. Smaller:
   - run-time tool registration (better in the agent plugin);
   - a private folder for a plugin's own state;
   - scripts sharing a helper kit across folders, or declaring pip;
   - mail through `imaplib` or `smtplib`, which are refused while a pip library doing its own networking passes;
   - restarting a crashed plugin;
   - faster streams for bulk data (1.6 ms an item between processes).

Proved buildable on the SDK as it is: tool hooks, slash commands from plugins, sub-agents, background jobs, an event bus, optional dependencies, long-lived subscriptions, approval-mode plugins, a second front end, and a plugin that generates another plugin at run time.

## Fixed

| # | what it was | fixed |
|---|---|---|
| 1 | A conversation is dead for good after an interrupted turn. | 2026-11-24 |
| 2 | "Always deny: write a file — ~" makes the workspace unwritable | 2026-11-24 |
| 3 | An error whose text cannot cross the wire hangs the caller for 300 s, then kills a healthy plugin. | 2026-11-24 |
| 14 | Compaction works once per conversation. | 2026-11-24 |
| 17 | The context limit ignores the model | 2026-11-24 |
| 18 | The rename of `floor.*` settings to `kernel.*` dropped a stored approval mode. Not a bug in the code: a one-time key rename in settings.json restores it. | note only |
