# Known issues

*The one list of known bugs, feature gaps and kernel cuts in Second Brain. Last full hunt: 2026-11-24. Last change: 2027-01-01, KI-257 to KI-259 found and fixed, from finding the real cause of those approvals. Before it the same day, KI-254 to KI-256 found and fixed and KI-132 fixed, all from approvals that came up while two tasks opened web pages. Before it the same day, KI-250 to KI-252 found and fixed and KI-253 closed without a fix, all from a look at the auto approval mode. Before it 2026-12-31, KI-101 measured and left closed. Before it the same day, KI-249 found and fixed while combining kernel code. Before it the same day, KI-236 to KI-248 found and fixed, all from a security check of the network and the review of its kernel change. Before it 2026-12-30, KI-235 found and fixed. Before it the same day, KI-233 fixed and KI-234 added, both from the review of the network's kernel changes. Before it the same day, KI-230 and KI-231 fixed, and KI-228 to KI-232 added. Before it 2026-12-27, KI-226 and KI-227 found and fixed in the kernel review. Earlier the same day, KI-225 fixed. Before it 2026-12-26, a sweep of every open entry: 63 fixed (35 of them in the kernel), 13 found fixed already, 67 closed, KI-221 to KI-224 added and settled, KI-132 and KI-170 left open. Before it 2026-12-23, KI-220 fixed, moving a file over one being read on Windows. Before it 2026-12-22, KI-219, the browser view's sharpness and speed. Before it 2026-12-21, KI-12, KI-23 and KI-24 fixed. Before it 2026-12-18, KI-217 fixed, no direct video on a new tab. Before it the same day, KI-215, shared browser input. Before it 2026-12-17, KI-216, zoom buttons moving during clicks. Before it the same day, KI-215, watching and taking over a tab. Before it the same day, KI-214, a browser view showing another tab. Before it the same day, KI-213, the codex backend's reliance on OpenAI's private interfaces. Before it the same day, KI-212, delayed browser input and reconnects. Before it KI-211, typing lost on the browser page (docs/BROWSER_VIEW.md). Before it 2026-12-16, KI-208 to KI-210 found and fixed, and a minor note on a page socket's speed, half of it fixed, from measuring the browser's live view. Before it 2026-12-15, KI-207, from the agent's own report on reading the web. Before it the same day, KI-203 to KI-205, from a frozen browser page, and KI-203 again and KI-206 (fixed the same day) after the browser's view was rebuilt. Before it 2026-12-14, the review of the bundled plugins: KI-199 to KI-202, KI-125 measured and largely fixed, and notes on KI-128, KI-177 and KI-189. Before it 2026-12-11, KI-181 to KI-187, what the review of the auto approval mode left. Before it 2026-12-01, two minor notes: a warning the tests give now and then, and values a forged pipe line can carry now that a call's values are copied once. Before it the same day, three changes from the Cordis comparison (KI-100: a broken edit keeps the last good copy running; stored settings are checked when read, the last part of KI-94; settings.json holds only values other than the default), and KI-101 and KI-102 written down from it. Before it the same day, the shortest hidden secret raised to 8 characters, narrowing KI-83 and KI-96. Last entry added: 2026-12-02 (KI-105, what the review of the web front end left; before it the same day KI-103 and KI-104, from its sync). Before that 2026-12-01 (KI-101, KI-102). Before that 2026-11-30 (feature gaps 12 and 13, MCP beyond tools and A2A; before it KI-92, a dict-valued secret the terminal could not set, fixed the same day). Before that 2026-11-29 (KI-90 and KI-91, with plugins.enable and disable; KI-86, with the files plugin, which also narrowed KI-44; KI-81 and KI-82, with @observe; before that the cuts and gaps rounds folded in: "Kernel cuts", "Feature gaps"). Last fixes: 2026-11-29, KI-7, 8, 11, 15, 23, 36, 46, 58 and 78, with the validator cut.*

## How this list works

This file does the job an issue tracker does for a team, kept in the repository so that it travels with the code. Every entry has the fields a tracker would give it:

| field | meaning |
|---|---|
| **ID** | `KI-` and a number. Numbers are never reused; cite them in commits ("fixes KI-19"). |
| **Severity** | How much it hurts when it happens, on the usual four-step scale (below). |
| **Component** | Where the cause is: a kernel file, or a bundled plugin. |
| **Issue** | A title in bold, then what goes wrong, when, and how likely it is in ordinary use. |
| **Suggested fix** | The smallest change known to fix it, with its rough size. Not a promise. |

Status is shown by where an entry sits: an open table, or "Closed without a fix" or "Fixed" at the end, with its date.

**Severity**

| level | meaning | examples |
|---|---|---|
| Critical | Work is lost or the app cannot be used, on a main path, with no way round. | none open |
| High | Something crashes, hangs, gets stuck or loses work; there is a way round (a restart, a reload, a command). | none open |
| Medium | Friction every time it comes up, or a safety rule an honest mistake can get past. | KI-229 |
| Low | Misleading output, a wording fault, or a hole only deliberate misuse reaches. | KI-170, KI-228, KI-232, KI-234 |

**Which bugs get fixed.** Second Brain has bugs and always will. The rule is the owner's, by analogy with video games: fix the bugs that crash, hang, lose work or add toil every time; write the rest down and leave them. A program patched against every loophole turns into a mess. So:

- **When you see a bug, add it here** with the next number. Say what goes wrong in two or three sentences a newcomer could follow, and keep the evidence (a script, a transcript) somewhere you can name.
- **Do not fix a bug because it is listed.** The owner picks. A fix that adds a mechanism is held to a higher bar than one that moves two lines.
- **When a bug is fixed, move its line to "Fixed"** with the date. One not worth fixing goes to "Closed without a fix", with the reason.

Every open entry was reproduced by running it: in the two bug hunts of 2026-11-24, or in the specification work that followed (KI-57 onward), and each was cross-checked on this code.

## Open: the kernel

| ID | Severity | Component | Issue | Suggested fix |
|---|---|---|---|---|
| KI-228 | Low | run.py | **A plugin written while Second Brain starts can wait 30 seconds to load.** `Kernel.start` loads every plugin first, and only then lets the watcher take its first look, which counts what it finds as already known. A plugin saved in between is on disk but does not run until the watcher's 30th look, which compares everything. Reproduced 2026-12-30 with a plugin that writes another one as it loads: 30.5 s, and 2.2 s with the watcher started first. | start the watcher before `lifecycle.start()` (one line moves) |
| KI-234 | Low | sdk.py | **A generator that keeps a `sdk.scope` block open can take an `unattended` mark away.** It has to be a generator of the code's own that opens the block, is started before a `with sdk.scope(unattended=True)` block and ends inside it. As its block ends, the tags are put back to what they were when it began, so the rest of the unattended block may ask the person. While it rests at a `yield`, its tags are on the calls around it too. Rare, and a stream that another plugin reads is not affected: the kernel keeps its scopes apart. | when a block ends while a later one is open, take away only its own tags (`scope`, about 1 line) |

## Open: the bundled plugins

| ID | Severity | Component | Issue | Suggested fix |
|---|---|---|---|---|
| KI-229 | Medium | agent | **Words typed while an answer streams are sent to the model before that answer.** The agent calls the model again to answer them, but the answer is stored after them, so the new request ends with the assistant's own message. Claude models since 4.6 are reported to refuse such a request with a 400, which would end the turn in an error. Another model may think it has answered already. Reproduced 2026-12-30 with a scripted model, and through the anthropic plugin's own conversion. Not tried with a real key. | keep on ModelSaid the last node the model had read, and have `compose.messages` put the answer right after it (a few lines) |
| KI-232 | Low | network | **What a call from another node leaves behind isn't cleared until a restart.** A live object given to another node is kept for it (about 1,000, then no more), and a copy cut off by a lost connection leaves its part in the other computer's temp folder. | give a node's objects back when it has been away for a while, and delete a part that is a day old |
| KI-170 | Low | browser | **The page's elements are read from the top document only.** What sits in a frame (an embedded payment form, a comment widget, a sign-in box from another site) is not listed, so the agent cannot click or type into it. Second Brain's own pages are drawn in such a frame, so the check-a-page skill looks at them in pictures and clicks them by position. | read same-site frames in the snapshot; others need their own session, as the guard has |

## Minor notes

Small things, not worth an ID each. Give one an ID when it starts to matter.

- `plugins.describe` of a name no plugin has reads every plugin on disk before it says so (one just written is not registered yet): 1.25 s on the owner's Mac Mini. Fine now and then, never in something that runs on every call (KI-257).
- A chat costs more the longer it is. Measured 2027-01-01 on a 20-core PC with a main chat of 15,000 nodes (the owner's after four weeks) and one of 150,000: a node added takes 14 and 124 ms, the first read after a start 0.3 and 3.2 s, and the path kept in memory is 77 and 548 MB. Reading it for the page and for auto stays the same. Keeping only what came since the last compaction in memory would end that.
- Stopping Second Brain while the network plugin holds a connection it opened logs a warning, "its thread _dial failed: no timer ... of yours". The kernel has cancelled the plugin's timers by then, and `_left` cancels the connection's own once more. Nothing is lost. Seen 2026-12-31 and 2027-01-01.
- A thread its own plugin cancels (`sdk.threading.cancel`) is logged as a warning, "its thread x failed: cancelled", like any thread that fails (kernel/syscalls/threads.py, `run`), though the plugin asked for it. The codex plugin, which takes its sign-in question down so, catches the cancel in the thread to keep the log quiet. Seen 2026-12-17.

- A process box that writes its own pipe lines, bypassing its SDK, can hand an inline plugin a `NaN`, an `Infinity` or a lone surrogate character (`"\ud800"`): `wire.read` accepts them from JSON, and since 2026-12-01 an inline plugin no longer copies arguments or results that came from another box, which is the copy that refused them. The SDK refuses these values on the sending side, so only deliberate misuse reaches this. Found by that day's review, by sending raw lines to `ProcessBox._serve`.

- The full test suite on Windows (`-n 8`) now and then ends with "1 warning": `Exception ignored while finalizing file <_io.BufferedWriter name=18>`, `OSError: [Errno 22] Invalid argument`, put on `tests/kernel/test_lifecycle.py::test_the_running_kernel_follows_the_folders`. Seen 2026-12-01 in about one full run in three, with and without that day's change to the kernel's copying of call values; never with the test file alone (24 runs). Probably a process box's input pipe whose last write failed when the box died, flushed again when it is collected (inferred, not traced). Test noise: every test passes.

- Enabling a plugin whose turned-off dependencies cannot load (two that require each other, or one that waits for something nothing provides) still asks and takes them off the disabled list, then loads nothing; the plugin stays pending with its usual "waiting for" error. Seen in review, 2026-11-30.
- A stream left half read inside a reference cycle is closed by its generator's `finally` on whatever thread the garbage collector runs on; in a process box that can be the reader thread, which then waits for a reply only it could read (found in review 2026-11-26 by forcing a collection there: the call hung until its limit). Rare: it needs the cycle. A dropped stream that was never read is closed on a thread of its own and is not affected.
- Two `Stream` objects in one box can share a token (a stream's handle passed to another plugin and handed back); dropping one, unread, closes it under the other. Not a documented use.
- Wording that leaks the machinery: "you did not allow 'bundled:console' to load pyg", "through console and console", "takes a int", "/mode bogus" naming `approvals.modes()`, a timer's log line naming its generated id.
- Returning a stream you were given says "a Stream cannot cross the box boundary"; it should say "yield its items". `next(stream)` fails until `iter()`. A script entry that yields returns a dead handle.
- A script over its memory limit says only "MemoryError".
- A copy kept running after a broken edit (KI-100) sends no `"plugins"` event: a front end learns of it only when it lists the plugins again. The console's hint for a number does not show its `minimum` or `maximum`; the person learns the range from the refusal. A data folder from before 2026-12-01 still holds the defaults earlier installs wrote to settings.json; they are harmless, but they do not follow a default that changes later until removed by hand.
- Ctrl-C during start-up prints a traceback; so does a settings.json with a trailing comma, which POLICY.md invites people to hand-edit.
- Two files declaring one plugin name: the loser is never mentioned.
- A failing timer logs a 14-line traceback on every tick.
- Questions are asked before arguments are checked (a string command without a shell, an ftp URL).
- `cat ~/x`, `ls ~` and `cat *.md` can never be "always allowed". The command question never shows the working folder.
- Docs: a slow `@policy` does not "ask the user instead", it stops the plugin; renaming a plugin keeps its install; SDK.md's example approval mode judges the path as typed.
- Pip packages shared by two plugins are never removed.
- The validator (2026-11-29, found in review): any string with a format field reaching a dunder is refused, docstrings included, even if it is never formatted (`'see {obj.__dict__}'`; `__class__` is allowed); and the in-place rule would refuse a method called through a lower-case standard-library class (`deque.append(q, x)`). Both rare.
- Deleting the whole workspace is a person-only question, so like every such question it skips the person's standing "always deny fs.delete" and is still asked under the person's lockdown (KI-66 says the same of the `*` deny).
- A tool line is glued to the model's last word; control codes in tool results reach the terminal raw; `todo` ignores `{"done": true}`; `schedule` does not understand "in 10 minutes".
- Ctrl-C or /quit in mid-turn gives about 10 seconds of silence.
- Time spent inside `sdk.proc.run` or `net.http` counts against the calling plugin's own time limit.
- A fact about the design: a plugin's pip packages go into whatever Python runs the app.
- settings.json is re-parsed from disk on the security hot path (`security.standing`, `Policy.mode` and `Policy.chosen`, and `security.code` for untrusted plugins). "Read live" is the reason, but it is an O(1 file) on the hottest path if call volume grows.
- `Dispatcher.provide` finds a kind definer by iterating `self.offering` (a set), while `kinds.definitions` sorts by name; the lifecycle's name-ordered loading makes it converge, so this is latent only.
- One unanswered dialog blocks every later dialog and approval asked here (`Dialogs.ask` holds one lock across an unbounded wait). By design ("one person"), but it stalls the whole surface while one question is open.
- `net.http` does not watch the cancel flag: /stop during a slow non-streamed fetch or a download waits for its own timeout or its end. A streamed reply is cut (`_hang_up`).
- A cancelled approval reads as "nobody answered" in the refusal (the tool's error after a /stop says "refused: ... and nobody answered"); the security check does not look at `chain.cancelled`.
- Speed, measured 2026-11-26 on Windows with a scripted instant model (a turn is about 127 ms outside the model, 231 ms by turn 40 of one conversation). Three kernel changes, tried in a scratch copy with the full suite passing, together bring that to about 98 and 185 ms; left out as not worth the lines yet:
  - `fs.read` and `fs.read_bytes` ask for 10 MB + 1 (about 7.5 MB for bytes), and Python sets aside that much for every read, however small the file: 2.2 ms per read instead of 0.3. Fix: read the whole file when its size is under the cap (0 net lines).
  - Every call into an inline box starts a thread (`_with_grace`), about 150 a turn at 81 us each, about 20 ms a turn. Fix: reuse idle threads; a hung call keeps its own (~21 lines). A plugin's `threading.local` would then carry over between calls on one thread.
  - A value from one inline plugin to another is copied through JSON twice each way: the caller's `_transport` copies the answer again after the provider's `_call` did. Nothing on short conversations; about 26 ms a turn by turn 40, growing with the transcript. Fix: skip the caller's copy for plugin methods and `kinds.call` (~4 lines).
  - Not the kernel: the vcs checkpoint's `git` at the end of every turn was the largest single cost, about 22 ms on Windows (process start), more when files changed. The backups plugin that replaced it (2026-12-05) looks on a thread of its own, after the turn has ended.
- Speed of a page's socket, measured 2026-12-16 with the browser's live view (a client acting as the browser page, profiled with cProfile, which sees every thread on Python 3.14). Python spends about 6 ms of CPU on each picture of a light page and 22 ms on each 335 KB one, nearly all of it kernel work, so a view at 30 a second costs 20% to 67% of a core. A view of 2560 by 1600 pixels (a Retina screen) is held back by Python: 1.2 MB pictures came 13.7 a second, at a full core. Two causes, both cut the same day (+33 kernel lines), after which the heavy page took 49% of a core and the Retina view 28.7 pictures a second:
  - `wire.roundtrip` copied bytes by base64 and JSON, though bytes cannot change, and a picture crosses about four times. Bytes now go through as they are, counted at their base64 size. Still left: long text is JSON-encoded about 6 times a picture (the DevTools message), about a third of what remains.
  - A `kinds.call` (every message on a page's socket is one, so every `drawn`) walked and sorted every running plugin's methods in `kinds.members`, sorted every manifest by a `Path.is_relative_to` key twice (`kinds.definitions`), and read `inspect.signature` twice. It now looks up its one member, keeps the manifests' order until they change, and reads each function's signature once. Still left: the thread per call (above).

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
9. **Connections other than HTTP**: raw TCP, for mail servers and database protocols. Today only through a helper program over stdio, which the policy can approve only as a whole command. It would also settle the `imaplib` inconsistency above. Not sized. *(WebSockets closed 2026-12-10: `sdk.net.websocket` and `sdk.net.send`, judged as `net.http` is, for chat services, home hubs and a browser's DevTools. Kernel +235 lines, kernel/syscalls/websocket.py.)*
10. **Desktop integration**: opening a link or file with its default app, notifications, the clipboard. Reachable now through commands (`start`, `open`, `xdg-open`); a gap only if approval finer than "this command" is wanted. Not sized.
11. **Devices**: microphone, camera, serial ports. Only if Second Brain goes that way.
12. **MCP beyond tools** (the `mcp` plugin; noted 2026-11-30). The plugin is a client for tools only: the startup handshake, listing and calling tools, cancelling, over HTTP or a program it starts, with a fixed bearer token. Every row below is plugin work, not kernel; the order is by usefulness.

    | Missing | What it is | Fit and rough size |
    |---|---|---|
    | Elicitation | A server asks the person a question in the middle of a call | Maps directly onto the kernel's dialogs. Small. |
    | OAuth | The sign-in flow MCP specifies for remote servers | Many hosted servers require it, so bearer-only shuts them out. Medium, plus a browser step during setup. |
    | MCP Apps | A tool result points to an HTML page (`_meta.ui.resourceUri`) | Not planned: built 2026-12-05 and taken out 2026-12-06, since no server's view did anything a page of our own could not (`docs/MCP_APPS_PLAN.md`). |
    | Second Brain as a server | Other hosts (Claude Desktop, Claude Code, Cursor) use Second Brain's tools and memory | A separate plugin offering the `tool` kind's members over MCP; calls from outside count as the person's own, as over HTTP. Medium. |
    | Tool-list changes, rich results | `notifications/tools/list_changed`; images and `structuredContent` in results | Results are flattened to text today. Small each. |
    | Resources, prompts, sampling | Files and data, prompt templates, a server asking the person's model to think | Secondary. Sampling raises cost and approval questions. |

    *(See also gap 13, A2A, for agents rather than tools.)* Some of the standards around MCP are still settling, among them MCP Apps, Google's A2UI, AG-UI and WebMCP. The rule for all of them: compatible where it costs nothing, never dependent.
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
14. **The chat page can't tell that a turn waits for the person's answer** (noted 2026-12-03). While an approval or a `dialog.ask` is open, the activity line under the answer still says "working · <the tool>": pages don't see dialogs (only the shell does, through the http plugin), and a dialog's detail names its chain, not its conversation. The dialog itself is on screen in the shell, so no separate state is needed now. If one is wanted: the http plugin passes open dialogs to pages (an http change), or the chat plugin hears them through a `dialog`-kind member, either way with a way to match a dialog to its conversation.

15. **A task cannot speak to the main agent in the middle of its work** (noted 2026-12-03). Its one way back is ending a turn the agent asked for (a report) or `finish_task`; what the person says to it, and its answers, stay in the task. The person can copy what they want across, which is why the "send back" button was taken off the task view. If it is wanted: a `tell_main(text)` tool for tasks that appends a report and wakes the parent (subagents, ~15 lines), counted against `max_rounds`.
16. **Done (2026-12-04): the model sees pictures.** A message's attachments (the person's, and a tool's `{text, attachments}`, which `read_file` returns for an image, PDF or audio file) go to `llm.chat` as paths; the router reads the newest 20 (10 MB in all) and the anthropic and openai_compat backends send them as their API takes them. A model that refuses a request with files gets their names only, until a restart. Not tried against a real provider yet; video goes to no backend.

Not kernel gaps (the gaps round, 2026-11-25, built each against the real bundled tree):

- **File watching**: `timers.every(1)` and `fs.list(details=True)`, the kernel's own plugin watcher's method; about 3 s from a file landing to a turn starting.
- **One-shot timers**: a thread with a sleep (it keeps the starter's chain and tags), or a timer that cancels itself on its first tick. A `once=` on `timers.every` would be ~4 lines and a second spelling of these; a sentence in SDK.md is enough.
- **Publish and subscribe between plugins**: a kind with listener members, found live through `kinds.list`; a kernel bus would be a second copy of kinds.
- **Progress a front end shows**: a `progress` or `status` event type in the console and http plugins, about 5 lines each. Today a background job can only send `text`.

Proved buildable on the SDK as it is: tool hooks, slash commands from plugins, sub-agents, background jobs, an event bus, optional dependencies, long-lived subscriptions, approval-mode plugins, a second front end, a plugin that generates another plugin at run time, a folder watcher that starts turns, and a server-sent-events feed pushed into a conversation.

## Kernel cuts

*There is no fixed cap since 2026-12-10 (it was 10,000 lines, and kept moving): the kernel is kept as small as practically possible, counted with `wc -l main.py kernel/*.py kernel/syscalls/*.py`, docstrings and comments included. On 2026-11-29, after the validator cut, the fixes of that day and the guards put back by name, the kernel was 9,811 lines. On 2026-12-01, after KI-100 and the settings changes, it was 9,998, and on 2026-12-10 it is 10,174. The candidates come from the cuts round (CUTS.md, written at f786364 and 9,620 lines; "measured" there means the cut was made in a scratch copy and that area's tests run), brought up to date against the code. Like a bug, a cut is listed here and taken only when the owner picks it.*

**Worth taking**, in order:

| cut | lines | how sized | why it can go |
|---|---|---|---|
| Prose: eleven module docstrings over 12 lines (as the cuts round counted them: listen 19, threads 17, boxes, security and config 15, seven at 14); the long docstrings in `plugin.py` (`Plugin` 51, `policy` 23, `capability` 20), which SDK.md gives in full; the stdio docstrings added to `proc.py` | about -100 | estimated | Nothing lost that a doc does not hold. Keep `wire.py` (the protocol), `Question.data`'s field list, and the syscall method docstrings (`info.describe` serves them to the agent) |
| `memory_mb`: the declaration, its checks and the ceiling | about -10 | the earlier round's estimate | It has no effect on Windows or macOS, and no bundled plugin sets it |

The cuts no longer have to make room for anything. Take one only when it is worth it for itself.

**Possible, if lines run short.** Each is a feature for plugin authors that no bundled plugin uses today:

| cut | lines | note |
|---|---|---|
| `subprocess = True` | about -10 | No bundled plugin sets it. (`autoload` was cut on 2026-11-29: the person turns plugins off with `plugins.disable` now) |
| `approvals.in_force` | about -7 | No bundled caller |
| `net.http` gzip and deflate | about -35 | Servers send plain text when asked for it; a few will not |
| install rename tracking | about -39 | It moves a renamed plugin's settings and storage folder; without it a rename loses them |

**Ruled out since the cuts round**, and why:

- **Inbound HTTP out of the kernel** (`syscalls/listen.py` and `net.listen`, -258). The web app framework depends on it: the shell's port, and requests rooted at the person (`user → http → app`), which is what gives each app its own approvals. Moving it would also let bundled code use `open()`, `exec` and the like, a trap AGENTS.md records on purpose.
- **The read-only command table** (`commands.py`, -184). Without it every `git status` asks once, and unattended work (subagents, the timekeeper) cannot run one under ask until the person says "always". MCP servers and apps bring questions of their own, so approval fatigue argues for keeping it.
- **`proc.start`, `status`, `stop`** (-125). They now carry stdio programs and MCP servers.
- **The Windows branches** (-30). Windows is where Second Brain runs day to day.
- **`timers.list`, `scripts.list`, `app.restart`, `plugins.unload` and `reload`**. The console uses them, and the http plugin's bridge `app.restart`; cutting each costs a plugin edit as well.
- **`fs.search` into the tools plugin** (about -70). Measured on 2026-12-31: 8 to 9 times slower over `fs.list` and `fs.read` (400 files: 888 ms against 102 ms).
- **`scripts.run_code` into the code plugin** (about -23). Other computers call it by its name (`sdk.node("X").scripts.run_code`).

**Already taken** since the cuts round: the validator's run-time import machinery (2026-11-29, -207, then +37 for guards put back the same day: it imported every pure standard-library module and followed `module.attr.attr` for real; it now reads names only. Put back by name, at the owner's choice, because nothing legitimate needs them: a module reached through another (`random._os`), a module under another name (`j = json`), a pure module's own data changed (`types_map[...] =`, `knownfiles.append`), format fields that reach internals, and star imports. Left out, because honest code does them: another object's private parts (`other._x` in `__eq__`) and string annotations read as code (`typing.get_type_hints`, which would run them, is still refused)); `by_hand` no longer names the terminal; `plugins.list` has no branch for a missing lifecycle; Second Brain's own files have one definition (`paths.protected`). On 2026-12-31, a round that combined code without cutting features (-646, to 10,349): each built-in's rule sits in its own `@policy` method (`rules.py` is gone), a method is described in one place, the JSON Schema a model is given for a tool is the agent plugin's work, a box takes its manifest, discovery makes the registry's records, the built-ins keep things for plugins in one table (`syscalls/kept.py`), and `plugins.install`, `fs.write_bytes` and `net.push` went, since `load`, `fs.write` and `net.send` do their work. Before it (research/kernel-plan): the old settings shapes, dead names, the pushed method table, hard-link defences, `sdk.call`, `--check`, and a first prose trim.

**Must not be cut** (the cuts round's list, still true): `dispatch.py`, the verdict order, `Chain` and the standing answers; `threads.py` (the chain on threads) and `handles.py` with the pull streams; the hash check of the bytes the manifest read; the validator's import classification and banned builtins; `commands.segments`, `command_prefix`, `RUNS_ANYTHING` and `names_own_file`; the watcher's same-twice rule, `installs.unsafe`, the unattended mark, closed kinds, `@policy`, timers and dialogs.

## Closed without a fix

*Real or not, judged not worth a fix. The full text of each is in this file's history (`git log -p docs/KNOWN_ISSUES.md`).*

| ID | issue | why it is closed | closed |
|---|---|---|---|
| KI-253 | In auto, a script job the agent scheduled by itself counts as one the person set up | The owner judged it no issue and wants it left as it is. | 2027-01-01 |
| KI-10 | Code you refused to load still runs at uninstall | Only an edit that was refused and then deleted. The fix cost 8 lines and could leave a box running. | 2026-12-26 |
| KI-21 | Quitting waits 5 + 5 s for each plugin stuck in its own Python | About 10 s at most, and only for a plugin stuck in its own Python. | 2026-12-26 |
| KI-22 | Nested calls with equal limits kill the caller first | Only when the provider loops in its own Python under an equal limit. Both are started again. | 2026-12-26 |
| KI-31 | A tick that needs approval asks at every tick after "Deny once" | "Deny once" means once. "Always deny" and turning the plugin off are there. | 2026-12-26 |
| KI-32 | A plain handle that is dropped is never released | Takes 1,000 handles never released. The error says what to do. | 2026-12-26 |
| KI-35 | Under yolo, a command that reads settings.json runs unasked | Yolo is the person's choice to allow everything. | 2026-12-26 |
| KI-42 | A broken workspace file named like a bundled plugin unloads the running bundled one | By design, and a test pins it. | 2026-12-26 |
| KI-51 | Tool arguments are not checked against their types | Goes with KI-101. | 2026-12-26 |
| KI-52 | Terminal input | The terminal only runs short commands now. | 2026-12-26 |
| KI-56 | One message larger than the model's context still fails | Needs one message larger than the whole model. The error is clear. | 2026-12-26 |
| KI-63 | A path through a symlink is read two ways | Needs a link in the workspace that already points into the data folder. | 2026-12-26 |
| KI-67 | Two routes past the validator's reading, neither of which gains anything | Deliberate misuse that gains nothing. | 2026-12-26 |
| KI-68 | The "too deep" message lists one name more than the chain may hold | The message shows the chain that was refused, so one name more is right. | 2026-12-26 |
| KI-69 | Read-only `git diff` and `git status` run a hostile checkout's code with no prompt | `git clone` does not copy the hostile settings (tried). POLICY.md says it does not guard against a hostile checkout. | 2026-12-26 |
| KI-71 | An inline call that overruns its timeout in its own Python leaks a kernel thread for good | By design: a thread cannot be killed. | 2026-12-26 |
| KI-82 | A failing observer logs a full traceback on every event | Left as it is by the owner's choice. | 2026-12-26 |
| KI-83 | A short or placeholder secret garbles the log and every error | Hiding too much is the safe side. | 2026-12-26 |
| KI-85 | A credential not declared `"writeOnly": True` is not treated as one | By design: the declaration is the rule. | 2026-12-26 |
| KI-86 | The files list misses what a command changed without naming it | By design: a hint, never a promise. | 2026-12-26 |
| KI-89 | A path written `//?/C:/...` or `\\localhost\C$\...` is not recognised as the place it names | Nobody writes those spellings by accident, and it still asks. | 2026-12-26 |
| KI-90 | A plugin the terminal's holder needs cannot be turned off, even to swap in a replacement | A replacement saved in the workspace under the same name takes over without turning anything off. | 2026-12-26 |
| KI-91 | Two corners where the disabled list and the files drift apart | Leftover names that do nothing. | 2026-12-26 |
| KI-93 | Enable may turn on a plugin the person was not named | Needs an edit within milliseconds of the yes. | 2026-12-26 |
| KI-94 | A stored secret is known to be one only once its plugin's declarations are read | In the cases left, the plugin that knows the secret is not running. | 2026-12-26 |
| KI-96 | Hiding a secret by its value tells a guesser when the guess is right | Only deliberate guessing reaches it. | 2026-12-26 |
| KI-101 | Call arguments are not checked against the method's own annotations | By the owner's decision: the check is not worth building now. Its agreed design is in this file's history. Built in a scratch copy and measured on 2026-12-31: 22 kernel lines and about 3 microseconds a call. But none of 6,191 real tool calls had an argument of the wrong type, and it refuses the plain text steps `tools.todo` takes on purpose. | 2026-12-26 |
| KI-102 | A kind's `meta` values are not checked at all, and the plugin's declarations are checked by hand | By the owner's decision. The design is in this file's history. | 2026-12-26 |
| KI-103 | Every observed call reads settings.json from disk | 0.08 to 0.16 ms a call (measured), and no bundled plugin observes every call. | 2026-12-26 |
| KI-104 | A page is not told every change, and a call id is forgotten on reload | Hearing every call would put http in the way of all of them. A page that shows such data can follow it with a shared stream. | 2026-12-26 |
| KI-105 | What the cold review of the web front end left (2026-12-02) | Six rare corners. None crashes or loses work. | 2026-12-26 |
| KI-117 | A plugin named shell, kit or pages loses its deep links | Needs a plugin named exactly shell, kit, pages or api. HTTP.md says so. | 2026-12-26 |
| KI-123 | A chat page kept hidden still counts as showing its conversation | By the owner's decision. It would come back with the presence work, if that does. | 2026-12-26 |
| KI-125 | Every step reads the whole conversation (largely fixed 2026-12-14) | What is left is 58 ms a step at 3,848 nodes, and chats are compacted long before that hurts. | 2026-12-26 |
| KI-127 | A report that came back just before Second Brain stopped does not wake its parent | By design: nothing starts working by itself after a restart. | 2026-12-26 |
| KI-128 | Reasoning effort fails on Claude 5 models | The request matches the API reference now. Not run with a real key. | 2026-12-26 |
| KI-130 | A message to a task that is already running joins that turn on its first waker's chain | A rare overlap, and the next turn is on the right chain. | 2026-12-26 |
| KI-133 | A task made a side chat still counts in the main chat's files | Nothing puts files back on undo any more. A parent listing its task's files is fair. | 2026-12-26 |
| KI-134 | The chat page's `follow` says "ready" before it follows | The page reads the transcript again at every change, which heals it. | 2026-12-26 |
| KI-135 | The context limit ignores the room the answer needs | One refused request, then it recovers. | 2026-12-26 |
| KI-136 | Two costs of compaction go unseen | Summaries are counted on the Token usage page. The repeated listing happens only while every listing comes back empty. | 2026-12-26 |
| KI-137 | Two odd turns read oddly on the chat page | The crash half is fixed (KI-159). The other is two paragraphs with no mark between them. | 2026-12-26 |
| KI-140 | Deleting a chat leaves what other plugins keep about it | The rows left are tiny and never shown. | 2026-12-26 |
| KI-153 | An attachment is read again from disk at every step | Needs a copy of every attachment, to keep an old message showing an old file. | 2026-12-26 |
| KI-155 | A push reaches a device that has the app open too | A notice no longer raises a toast in the app, so the push is the only alert. | 2026-12-26 |
| KI-156 | `test_both_kinds_of_server_list_and_call_their_tools` failed once in a full run on 8 workers; | It has not failed again: 8 of 8 runs passed under load. | 2026-12-26 |
| KI-160 | A stream's items are not hidden from an `sdk.dialog.answer` | No bundled stream takes a secret, and SDK.md warns of it. | 2026-12-26 |
| KI-161 | One call can still bring two questions with `sdk.dialog.answer` | Two questions instead of one, when two rare things meet. | 2026-12-26 |
| KI-162 | A typed answer that fails the call's own check is lost | SDK.md says to give a fitting schema. | 2026-12-26 |
| KI-163 | All custom servers share one API key | By the owner's decision. One custom server with a key works. | 2026-12-26 |
| KI-175 | A command's "always" for a program given by its path is matched as a prefix with a space | Needs a program whose path is an allowed path plus a space. | 2026-12-26 |
| KI-176 | This computer spelt another way is judged by its bare host in `net.http` | Only odd spellings of this computer, and the result is one more question. | 2026-12-26 |
| KI-177 | Nothing judges what a page sends | The guard for this was built and dropped as more than it is worth. | 2026-12-26 |
| KI-181 | Keys pasted into the chat reach the decision model | Stored secrets are hidden from the decision model. A key pasted into the chat was already sent to the chat model. | 2026-12-26 |
| KI-182 | The pip judge may ask about real packages | At worst one extra question about a niche package. | 2026-12-26 |
| KI-183 | The decision model check polls while nobody can answer | Each try is refused at once, with no network. Backing off would delay the question. | 2026-12-26 |
| KI-185 | A task's situation holds what the person said after it started | Later words are still the person's own, and can take consent back too. | 2026-12-26 |
| KI-186 | Every question reads the conversation, even one a rule answers | 30 ms for a 302-node turn (measured). | 2026-12-26 |
| KI-187 | Small gaps in what the judges see | Act when a real miss calls for it. | 2026-12-26 |
| KI-188 | Approving ahead of time matches entries exactly | One extra question, once. About 15 kernel lines is too much for that. | 2026-12-26 |
| KI-193 | Two actions on one tab at once can lose one | Not reproduced in 25 rounds of 6 parallel fills. | 2026-12-26 |
| KI-199 | Every turn's end walks the whole workspace | A deliberate trade-off: 0.2 s for 5,000 unchanged files, on its own thread (measured). | 2026-12-26 |
| KI-201 | A task's brief is judged among the person's words | By the owner's decision. Not measured. | 2026-12-26 |
| KI-203 | A page stuck in its scripts freezes every page, until the person ends a process | Chrome puts every page in one process, and no page can change that. The shell says what to do, and the likeliest cause was rebuilt. | 2026-12-26 |
| KI-211 | Typing into a popup could miss the field | By the owner's decision. The two losses reproduced are fixed; the original site was never tried again. | 2026-12-26 |
| KI-212 | A live tab can feel unresponsive | By the owner's decision. The delays reproduced are fixed; the original site's failure was never explained. | 2026-12-26 |
| KI-213 | The codex backend rests on OpenAI's private interfaces | By the owner's decision. It has only run against a fake server. | 2026-12-26 |
| KI-222 | Reasoning effort on Claude Haiku 4.5 should fail with a 400 | By the owner's decision. A profile for Claude Haiku 4.5 should leave the reasoning effort unset. | 2026-12-26 |
| KI-223 | On Windows, `sort a.txt /O b.txt` is judged read-only | By the owner's decision. `sort` with `/O` on Windows writes a file without asking. | 2026-12-26 |

## Fixed

| ID | what it was | fixed |
|---|---|---|
| KI-259 | "Always allow" or "Always deny" did not settle the same question already waiting. Questions are put one at a time, and the standing answers were read only before a question got in line, so six pages of one site opened at once were six questions that look the same, and the button seemed to do nothing. They are read again when a question's turn comes, and the next one waits until the "always" is kept (`Policy._ask_person`, 12 lines of kernel). Six questions are one now, tried in the app with both answers. | 2027-01-01 |
| KI-258 | In auto, the person's answers to the agent's own questions still never reached the judge (KI-251): `conversations.said` looked for `tools__ask_question`, and a chat keeps the name the model used, `ask_question`. Both names count now, and the test uses the one chats have. | 2027-01-01 |
| KI-257 | In auto, tasks that opened several web pages at once were asked about them ("looking up what you asked for took more than 10 seconds"), and everything was slow meanwhile. For the step that led to a request, the agent asked the kernel to describe a plugin named after the tool (`fetch_url`). There is none, so the kernel read every plugin on disk again, each time: 1.25 s of work on the owner's Mac Mini, 15 s for twelve pages. It also left the step without what the tool does. The tool is looked up among the running ones now. With a copy of the owner's chat's shape, two tasks opening 24 pages took over 50 s with 6 questions, and take 12 s with none. This, not the chat's length (KI-254), was the cause. | 2027-01-01 |
| KI-256 | On the web page, an approval that was answered did not change until Second Brain had taken the answer, and more clicks did nothing. While it was busy (KI-254) the button looked broken for seconds. The answer is seen in the drawing at once now. If it could not be delivered the question comes back and says why. | 2027-01-01 |
| KI-255 | In auto, looking up what was asked for had 5 seconds, which a busy moment (KI-254) could use up, and the question then named plugins instead of saying what went wrong. It has 10 now, and says so in plain words. | 2027-01-01 |
| KI-254 | The whole of a long chat was read where a part would do. On the owner's main chat (14,900 nodes, 21 MB) the plan of a task forked from it, one tool call shown in full and the Files tab all went over the 16 MB one call can hand back, so they failed or came up empty. Each try held everything else up for about 0.65 s, and the chat page asks for the plan again and again while a task runs, so auto could run out of time and ask about plain web pages. What was said and the plan are read back from the chat's end now, `conversations.read` takes `since` and `kinds`, and a fork uses its parent's path instead of reading it again. Seven judgments at once beside a running task took 3 to 5 s, and take 0.3 s. | 2027-01-01 |
| KI-132 | Listing a chat's files read its whole path and every task's, each time. Only the turns are asked for now, a task's from where it was forked, and they are kept until the chat goes on. | 2027-01-01 |
| KI-252 | In auto, what no chat led to was judged as if the person had asked for nothing: a setting changed on the Settings page, a command typed by hand, a plugin's own timer. Of the 265 questions auto asked on the owner's own instance from 2026-12-11 to 2027-01-01, 117 were about something done by hand and 20 were notices to the owner's own devices. The judge is told who started the work now: the chat, a button or a command, a scheduled job, or a plugin by itself. What the person does by hand on Second Brain's own pages is not judged, and neither is what its own plugins do by themselves. | 2027-01-01 |
| KI-251 | In auto, an answer to the agent's own question (`tools.ask_question`) was not among what the person said. It is now, with the question it answers. | 2027-01-01 |
| KI-250 | In auto, the judge could lose what the person said earlier in the chat, behind 200 steps of work or one long paste. It gets their last 30 messages however far back they are, and a long one is cut by itself (`conversations.said`). | 2027-01-01 |
| KI-249 | An answer typed into `sdk.dialog.answer` that landed on something the person always denies (a file in a denied folder) crashed the call with an AttributeError. It is refused now. Nothing was written either way. | 2026-12-31 |
| KI-248 | A secret typed for a computer further on could be read on the one in between, by a plugin that observes `net.send`. Answers go as bytes now, of which an observer sees the size. The messages have a new version, so computers connect only when all of them are updated. | 2026-12-31 |
| KI-245 | A `sdk.dialog.answer` question from another computer's work was asked on the computer that did the work, and could push a question of its own person off the terminal. It goes to where the work started now, as `sdk.dialog.ask` does. Kernel +1 line. | 2026-12-31 |
| KI-246 | In auto, questions of two computers judged at the same moment could be mixed up, as both count theirs "d5". Each judging has an id of its own now. | 2026-12-31 |
| KI-247 | A question whose work was cancelled while it waited in line still showed for up to half a second. | 2026-12-31 |
| KI-244 | A question was refused, with nobody asked, when both computers had one open for the other, and always when a call came back to the computer it started from (`network.copy` run there, to here). One side let go because each held up the other. Since KI-243 neither does, so the rule is gone. | 2026-12-31 |
| KI-243 | While a question waited on another computer, this one's own questions waited too. One that another computer's work raised no longer takes a place in the line here. Kernel +2 lines. | 2026-12-31 |
| KI-242 | With a computer in between, the approval mode of the one where the work started was passed over: in lockdown its person was asked, and in yolo too. The one in between asked it as a question of its own, after its own mode had the chance to answer. A question goes to the computer where the work started alone now, as the approval it is, and those in between only pass it on. | 2026-12-31 |
| KI-236 | A connection with an invitation could make calls before it was paired, also after the invitation was used by another, and was never listed. It is hung up now when it says anything before its hello, and an invitation that is too old no longer pairs a connection that was opened in time. | 2026-12-31 |
| KI-237 | Removing a computer failed, and its key stayed good, when the file of a plugin used from it could not be deleted (one held open on Windows). The key goes first now, and a file that stays is named. | 2026-12-31 |
| KI-239 | A computer renamed to the name of a connected one hid it, so a call meant for the other ran here. The connected one gets a number now ("Tower 2") before this one takes the name, and a notice says so. | 2026-12-31 |
| KI-240 | A computer that joined with the id of one known already took its place, and the notice said only that it joined. It names the one it replaces now. | 2026-12-31 |
| KI-241 | The Tailscale button got a standing yes to every `tailscale serve`, which can share any port or folder. That command asks by itself now. A yes given before stands until it is taken back on the Permissions page. | 2026-12-31 |
| KI-238 | Another computer's agent could answer into any chat here, and the turn that woke could ask the person. It answers only in a chat that spoke to it now (the chat's meta "spoke_to"). | 2026-12-31 |
| KI-230 | A question about a call from another computer did not say which computer it was for, on the one that does the work. It reads "started by the computer Mac Mini, through network" now. | 2026-12-30 |
| KI-235 | Without a console on Windows (`pythonw`), a restart ended Second Brain instead: Python has no input or output streams there (`sys.stdin` is `None`), and `main.py` failed on them before its first log line. It skips a stream that is not there now. | 2026-12-30 |
| KI-233 | The question of KI-230 still named the wrong starter when it came up inside a stream (another computer's model, any method that yields). What a stream does is the work of whoever reads it, and the network plugin read it as its own. It reads it as the other computer's work now. | 2026-12-30 |
| KI-231 | A changed `network.name` never reached the computers already connected. A computer is known by an id now, and a new name is sent to the others, which rename it and the plugins used from it. | 2026-12-30 |
| KI-227 | A known secret used as a dictionary key stayed visible in observed events and approval arguments. Both now hide keys as well as values. | 2026-12-27 |
| KI-226 | An integer password returned in a login object reached the plugin that asked for it through `dialog.answer`. Answer results and `config.hide` now share a walk that checks numbers by their digits, including short answers on an exact match. | 2026-12-27 |
| KI-225 | DeepSeek could reject a follow-up with HTTP 400 when tools were enabled. The backend now saves and returns reasoning for ordinary replies as well as tool calls. Tested against the fake server. | 2026-12-27 |
| KI-73 | On Windows every command line with `&&` or `|` asked, with no "always". A cmd line of plain words is split at `&&`, `||`, `|` and `&` now, and each command is judged by itself. One with a quote, a backslash or a `%` still asks. | 2026-12-26 |
| KI-221 | Claude's thinking between tool calls was sent back in another order: every thinking first, then the text, then the calls. The replay now keeps where each came. Tested against the fake server only. | 2026-12-26 |
| KI-224 | `cd` was not followed when the rest of a line was judged. Each later command is now judged in every folder it may run in, and `cd` itself is free, so `cd repo && git log` runs without asking. A `cd` that can't be followed (`cd -`, a pattern) asks. | 2026-12-26 |
| KI-4 | `uniq` with a file name was judged read-only, though a second name is written to. It asks now; after a pipe it stays free. | 2026-12-26 |
| KI-5 | One question for two places. A move or a download that needs two yeses names both, and its "always" covers both. | 2026-12-26 |
| KI-9 | A plugin could be named `kernel`, `user` or `plugin`, the words `sdk.caller` uses when no plugin called. Those names are refused. | 2026-12-26 |
| KI-28 | The first argument counted as a sub-command, so "always allow" on `rm a1` covered `rm a1 -rf ~/x`. Programs that take files are named by themselves now. Old answers such as "rm a1" no longer match. | 2026-12-26 |
| KI-30 | Common read-only commands asked every time. `head -5`, `git status -sb`, `git log -3`, `du -sh`, `grep`, `echo` and `date` are free now. | 2026-12-26 |
| KI-33 | One file name that is not Unicode failed `fs.list` and `fs.search` for the whole folder. Such a character reads `?` now. | 2026-12-26 |
| KI-34 | A workspace folder that could not be created was used anyway. The old one is kept now. | 2026-12-26 |
| KI-37 | Two copies of the app could run on one data folder. The second says so and stops (`running.lock`). The Mac and Linux half has not been run. | 2026-12-26 |
| KI-38 | A folder plugin that writes a data file beside its code was "changing" for ever. Only its Python files are watched now. | 2026-12-26 |
| KI-39 | Saving a plugin once without one of its settings discarded the stored value. It is kept until the plugin is uninstalled. | 2026-12-26 |
| KI-40 | A script's `pip = [...]` was ignored without a word. It is refused, saying to make it a plugin. | 2026-12-26 |
| KI-41 | The "always" button for Python packages named one plugin, though it covers every plugin's. It names none now. | 2026-12-26 |
| KI-57 | A folder above the app's own code could be deleted after one yes. It is refused. | 2026-12-26 |
| KI-59 | A message the wire's reader could not decode killed the reader thread, and the call hung. The box is stopped with an error now. | 2026-12-26 |
| KI-60 | For a moment after a box died it still counted as a provider. It does not now. | 2026-12-26 |
| KI-61 | Deleting a plugin after it crashed skipped its `on_uninstall` and left its scratch folder. A crashed box is tidied away now. | 2026-12-26 |
| KI-62 | A command reading a folder above the data folder could print the settings file. It asks every time now, with no "always". A shell pattern such as `[[:alpha:]]ettings.json` is left, as deliberate misuse only. | 2026-12-26 |
| KI-64 | POLICY.md now says that an "always" for a command covers its output flags. | 2026-12-26 |
| KI-66 | POLICY.md overstated the `*` deny. Corrected. | 2026-12-26 |
| KI-70 | POLICY.md now says that a library does its own file access, and that its "always" holds for every plugin. The grant is still for all plugins. | 2026-12-26 |
| KI-80 | Whose work a thread started in `on_load` was depended on who loaded the plugin. It is always the plugin's own. | 2026-12-26 |
| KI-84 | An error lost its message and code when settings.json could not be read. It keeps them. | 2026-12-26 |
| KI-95 | The kernel's own settings could not be shown or set with /config. `/config kernel` works. | 2026-12-26 |
| KI-97 | The console showed what is typed for a secret. The terminal hides it now. The Mac and Linux half has not been run. | 2026-12-26 |
| KI-98 | `is_json` accepted NaN, names that are not text and nested tuples. It refuses them. | 2026-12-26 |
| KI-165 | A cancel, a time limit or a stop did not end a read inside one of the kernel's own streams. It does now, always as `cancelled`. | 2026-12-26 |
| KI-178 | A bare `import scripts` passed the checks and failed when run. It is refused. | 2026-12-26 |
| KI-180 | A long argument holding a handle showed its generated id in a question. It is hidden first, then shortened. | 2026-12-26 |
| KI-189 | The same as KI-97. | 2026-12-26 |
| KI-194 | `sdk.scripts.run("peek")` did not find `peek.py`. It does. | 2026-12-26 |
| KI-196 | Two Second Brains on Windows shared one port without a word. The second is refused. | 2026-12-26 |
| KI-205 | Every script's start logged "memory limit not applied" where there is none. It is tried on Linux only. | 2026-12-26 |
| KI-218 | A script stopped at its time limit lost everything it printed. The error ends with the last 2,000 characters. | 2026-12-26 |
| KI-45 | /quit typed at an open question in the terminal was taken as its answer. It quits now; anything else typed is still the answer. | 2026-12-26 |
| KI-48 | The `info` tool said "no plugin named X" for a refused plugin. It gives the reason now. | 2026-12-26 |
| KI-50 | "KERNEL.md section 10" gave the wrong section. A number that fits two sections now lists both by title. | 2026-12-26 |
| KI-107 | A page left open lost its own files after a restart. A page's key is now made from its name and a secret kept in http's storage folder, so it does not change or run out (an `sb.url` address still does). | 2026-12-26 |
| KI-108 | Fields drawn from a schema had no name for a screen reader. They are tied to their label and hint now. | 2026-12-26 |
| KI-109 | A notice's outside link replaced Second Brain in the same tab. It opens a new one, and `/\host` is refused. | 2026-12-26 |
| KI-110 | The Danger button in the dark and the toned pills in the light were hard to read. All now measure 5.5:1 or more there. | 2026-12-26 |
| KI-112 | A `public_url` with no scheme, or with the default port written, was refused with a 403. https is assumed now and a default port is dropped. | 2026-12-26 |
| KI-113 | /web's "pages open" counted browsers. It says "browsers open". | 2026-12-26 |
| KI-114 | A list where a stream route expects text gave a 500. It gives a 400. | 2026-12-26 |
| KI-116 | `HEAD /api/events` counted as a connected browser. Only GET opens the stream. | 2026-12-26 |
| KI-118 | A bare `/` in the command bar hid all commands past the eighth, and Enter ran the first. It lists them all, and Enter does nothing there. | 2026-12-26 |
| KI-119 | Keyboard and screen-reader rough edges in Menu, Tabs, Field, the command bar and Settings' index. | 2026-12-26 |
| KI-120 | Diagnostic's "passed" was dim in the dark. It uses the kit's green. | 2026-12-26 |
| KI-121 | A page's stream could lose items while tabs handed the event stream over. The new part of an overlapping batch is kept now. | 2026-12-26 |
| KI-122 | A popup just opened did not take the keyboard. It is focused once it can be seen. | 2026-12-26 |
| KI-126 | Many tasks pushed old side chats off the chat page. It now asks for main and side chats by kind. A false `meta` value in `conversations.list` also matched any text, and no longer does. | 2026-12-26 |
| KI-139 | Reading far back in a chat, then getting new messages, left a gap. The items in between are kept now. | 2026-12-26 |
| KI-145 | A skill in the open Agent Skills format was listed as "---". Its YAML header is read now. | 2026-12-26 |
| KI-154 | A tool set that changes mid-chat could get every later Claude request refused, since thinking is signed for the tools before it. The anthropic backend now asks again with the old thinking dropped. From the docs, tested against the fake server only. | 2026-12-26 |
| KI-158 | The compaction test broke whenever the system prompt grew. Its budget is now worked out from the prompt's length. | 2026-12-26 |
| KI-169 | A link opening a new window did nothing for the agent: Chrome gives every pop-up an empty address at first, so each became a hidden window. The pop-up's first request is now caught, and the tab goes there. One filled only by `document.write` still stays hidden. | 2026-12-26 |
| KI-184 | A decision model that is down cost its whole time limit at every request. After one timeout it is left alone for 30 seconds and the person is asked at once. Its own limit is 8 s now, from 10. | 2026-12-26 |
| KI-198 | A sign-in left unfinished kept its private tab open. The tab closes when the sign-in's 15 minutes run out. | 2026-12-26 |
| KI-200 | An Ollama model reads only its server's default context. The Models page's hint for Ollama now says to raise it. | 2026-12-26 |
| KI-204 | `close` given a tab's name crashed. It takes a name now. | 2026-12-26 |
| KI-207 | Reading a section on Wikipedia gave only its heading. The text after the heading's wrapper is read now. | 2026-12-26 |
| KI-19 | A call that ran on past its time limit stopped its plugin until it was loaded by hand. A stopped plugin is started again, up to 3 times. | found fixed 2026-12-26 |
| KI-54 | Some nodes reached a follower twice. The agent no longer publishes nodes as events. | found fixed 2026-12-26 |
| KI-55 | After a restart that repaired a turn, /undo and /fork were refused in the terminal. The terminal has no conversation any more. | found fixed 2026-12-26 |
| KI-99 | A dialog answer that is not a JSON object gave a 500. Found giving a 400. | found fixed 2026-12-26 |
| KI-111 | A Menu near the left edge opened off screen. It opens rightwards when there is no room. | found fixed 2026-12-26 |
| KI-115 | The bridge reported any TypeError as bad arguments. Found not to happen: a plugin's bug comes back as a 500. | found fixed 2026-12-26 |
| KI-138 | Every scheduled run raised a notice. Only its report does. | found fixed 2026-12-26 |
| KI-159 | A turn cut off by a crash showed as working, with no Stop button. It shows as stopped. | found fixed 2026-12-26 |
| KI-197 | Two windows on one tab sized it in turn. Only the view in control sizes it. | found fixed 2026-12-26 |
| KI-202 | A drag did not move what a page made `draggable`. It does with today's Chrome (run); a file dropped on a zone was not tried. | found fixed 2026-12-26 |
| KI-214 | The browser's video could show Chrome's settings, or frames of the wrong size. The guards against both are in the code (read, not run again). | found fixed 2026-12-26 |
| KI-215 | Using the viewer blocked the agent. The two share the tab. | found fixed 2026-12-26 |
| KI-216 | Zoom buttons moved during a click. Toolbar presses no longer take the focus. | found fixed 2026-12-26 |
| KI-220 | On Windows, `fs.move` over a file failed ("the operating system refused") if something was reading that file at that moment. The backups plugin saves its list with a write and a move, so a turn's backup was now and then left out of the list, with only a warning in the log. `fs.move` now uses `store.replace`, which tries again for up to 1 s (KI-77). | 2026-12-23 |
| KI-12 | A workspace plugin named like a bundled one replaced it without a word. It still replaces it (that is how a bundled plugin is changed), but the log warns, `plugins.list` carries a note, and `plugins.validate` lists it among its warnings, so the agent hears before or just after it saves. SDK.md's examples `agent` and `llm` are now `assistant` and `model_router`. | 2026-12-21 |
| KI-23 (the rest) | A plugin that failed on load because its provider was broken stayed failed after the provider was fixed. When a plugin loads, the failed ones that require it are tried again, once. | 2026-12-21 |
| KI-24 | A first load that failed after pip or `on_install` left the install half done: `on_install` ran again on every retry, and settings and packages were orphaned. The entry in installed.json is now written once pip is done and marked installed once `on_install` has run, before `on_load`. A retry goes on from there, and deleting the plugin cleans up what was done. | 2026-12-21 |
| KI-219 | The browser's live view was blurred and scrolled at 4 to 13 pictures a second. Chrome drew one pixel to each CSS pixel, video shrank that again (a tall phone's most, by a cap meant for wide windows), and VP8 ran on the processor. Chrome now draws two, the cap counts pixels, and H.264 on the graphics chip is used where there is one: 37 to 60 a second on Windows, at the screen's own pixels on High. The capture's frames are sent again until the picture settles (stream/offscreen.js), since the encoder could hold the last one of a change for up to 2.4 s. Measured on one Windows laptop, not yet on the Mac Mini. At 2 Mbit/s neither the old view nor this one was usable. | 2026-12-22 |
| KI-217 | A new tab stayed on JPEG pictures until Reconnect. The + opens Google, which navigates itself as it loads (to `?zx=...`). When that landed while direct video was being set up, Chrome took back the extension's grant to capture the tab ("Extension has not been invoked for the current page"), and nothing asked again: 3 new tabs in 4 failed on Windows, against none in 4 on example.com. `_offer` now tries again after 1 s, up to 3 times; all 4 Google tabs then got direct video on the second try. | 2026-12-18 |
| KI-208 | A view's last picture of a change could come 3 s late: `watch` worked out its wait before a picture came, and a picture that came early was not sent when it fell due, so the last one of a scroll or a click waited for the next event or the 3 s `STILL`. Measured on Windows: after a scroll, 3 s late in most runs (p90 3,013 ms). `watch` now works the wait out at each wake: a scroll settles in 8 to 25 ms median, with no stall in 120 tries. | 2026-12-16 |
| KI-209 | A view got 26 pictures a second, not 30, and `picture_rate` could not raise it: `watch` took `fps=30` by default, and each picture was due `1/fps` after the last was sent, so a late wake was lost every time. `fps` is now 0 by default (the setting rules), the beat is steady, and the setting's default is 60 (measured 59.7 a second, 55 to 60 while scrolling). | 2026-12-16 |
| KI-210 | A device with a long round trip got its pictures in pairs: with `AHEAD = 2` a view 80 ms away got 21.5 a second, two at a time. `AHEAD` is now 3 (30.0 a second at 80 ms, 60 at 40 ms), at the cost of one more picture in flight on a link short of bandwidth. | 2026-12-16 |
| KI-206 | Tabs outlived a killed Second Brain: the next start used the browser it left running, with an empty list of tabs, so the old ones stayed open, unseen on the browser page and unreachable, until the browser stopped. It now closes, on connecting, every page but a blank one and every private profile (`_close_left`): a browser it starts itself has only its blank page. A reload of the plugin closes its browser, so leaves nothing. | 2026-12-15 |
| KI-195 | The browser's client hints gave it away: replacing "HeadlessChrome" in the user agent emptied `navigator.userAgentData.brands` and the `Sec-CH-UA` headers, which no ordinary Chrome does. It reads the browser's own hints at start (on its DevTools page, which never leaves the computer) and sends them with the user agent. Prompted by a Google captcha on the Browser page. | 2026-12-14 |
| KI-190 | `press` knew no letters or digits, so a page's shortcuts (a game's R) were reached only through `evaluate`. It presses one character now, as the key that types it. | 2026-12-12 |
| KI-191 | `type` left a time or date field empty in Chrome. A date, time, month, week or color field is now set with the events a choice fires, and a value in the wrong form is refused with the form it wants. | 2026-12-12 |
| KI-192 | `read` in words found only controls. It also offers the page's headings (their sections), lists and tables. | 2026-12-12 |
| KI-179 | A `@policy` on a method that takes a handle always failed: the request held the handle, which the policy's box, called as the kernel, was never given, so every call asked "could not judge this request". A policy now sees a handle as an observer does, "(an object)" or "(a stream)" (`_judge_policy` in kernel/dispatch.py). Kernel +1 line. | 2026-12-11 |
| KI-164 | The error-code test no longer read SDK.md's table, padded to line its columns up, so tenet 12 went unchecked. Its pattern now takes any spaces around a cell (tests/kernel/test_error_codes.py), and the codes match the table | 2026-12-11 |
| KI-157 | `test_tasks_run_unattended_when_set` failed under load: between making a task and waking it, the task reads as paused ("interrupted"), and the test took that for its turn ending. It now waits for the task's tool answer itself. `test_turn_starting_adds_a_note_before_the_model_or_ends_the_turn_without_it`, which failed the same way once, said its second message before the first turn had ended; it now waits for the end | 2026-12-11 |
| KI-144 | `test_a_write_tells_every_device_a_read_never_echoes_and_a_call_sent_again_is_done_once` failed under load: what loading the plugins told the devices came late, after the reads, and counted as their echo. It now waits for a second with nothing new on the stream before the reads | 2026-12-11 |
| KI-166 | Every start of the browser asked, with no "always": a program given by its path had no name. Now a full path is its name, lower-cased (kernel/commands.py), unless it lies in the data folder or the workspace; interpreters by path still have none. Kernel +8 lines. | 2026-12-10 |
| KI-167 | An "always" for the browser's connection allowed 127.0.0.1 for every plugin. A site on this computer is now asked about by its port (`127.0.0.1:9222`, kernel/syscalls/net.py), and the browser keeps one port per data folder (falling back to any port, which asks, if it is taken). An answer for a bare host still covers all its ports. Kernel +11 lines. | 2026-12-10 |
| KI-168, KI-171, KI-172, KI-173, KI-174 | Gone with the browser's guard, taken out to be done again (commit 026fbc6a has it) | 2026-12-10 |
| KI-29, KI-44, KI-143 | Gone with the vcs plugin, which the backups plugin replaces (no git, so no question in a scheduled run, and nothing kept inside the workspace): vcs asked on every turn of a chat whose title had shell characters (KI-29); /undo's approval showed a raw commit hash (KI-44); its tests failed without the plugin (KI-143). `agent.undo`/`redo`, which put files back from it, went too; the chat's undo is `conversations.undo` and moves only the conversation. | 2026-12-05 |
| KI-147 | A reply always cut off at its length looped without end (98 calls in 4 s from a scripted model). The agent now counts cut-offs in a turn, and the fourth in a row ends it "blocked"; a test pins it. | 2026-12-05 |
| KI-148 | A task whose turn ran past about 200 nodes never reported back: who asked for the turn was looked for in the last 200 nodes. The task's meta keeps it now ("asked": agent, schedule or person). | 2026-12-05 |
| KI-149 | Anthropic: thinking was sent the old way (`budget_tokens`, which current models refuse) and only the last reply's thinking was sent back. Effort goes as `output_config.effort` with adaptive thinking, temperature and top_p only when set, and every reply's thinking goes back (dropped from before a compaction). The default max_tokens is 32000. Not yet run against the real API. | 2026-12-05 |
| KI-150 | The person's words in a task, while a turn the agent asked for ran there, took the turn for theirs, and its report never came. Such words now join the agent's turn, whose answer goes back. | 2026-12-05 |
| KI-151 | Scheduled runs piled up as paused tasks of the main chat. A run is stopped ("finished") once its quiet report is sent, so listings skip reading it, and list_tasks leaves the runs out. The timekeeper finds a job's runs by their meta "job"; its table's `conversation` column is no longer written or read. | 2026-12-05 |
| KI-152 | MCP: the tool list changed mid-conversation (mcp_search's description listed every reachable server's tools), so the cache missed. `mcp_search` and `mcp_call` are plain tools now, and the servers' tools are listed in a context note. Standing grants are kept under `mcp.mcp_call`. | 2026-12-05 |
| KI-153 (part) | Only the newest 20 attachments were shown, so each new one past that turned the oldest into a note and the cache missed. Past 20, the oldest now drop out ten at a time. | 2026-12-05 |
| KI-131 | A context limit learned from an "out of context" error was forgotten at a restart. The llm plugin learns it now, and keeps it in its ledger (`llm_limits`, the lowest figure per backend, provider and model); `llm.context` gives it when it is lower. | 2026-12-05 |
| KI-146 | A compaction taken back with undo did not bring the chat's token count back. The count is no longer kept by llm: the chat reads it from its latest reply's usage, which follows the head. | 2026-12-05 |
| KI-141 | `test_words_said_while_a_turn_runs_are_answered` failed, by 2026-12-05 nearly every run. Half was the agent: a step read the transcript, then appended its context note, and took the note as the last node it had read, so words that landed between the two were behind it, and the turn ended without answering them (a 20 s time-out in the test). The step now remembers the last node it read. Half was the test: words in before the first model call are answered with the first message in one reply, which it took for a failure; it accepts both orders now. Passed 8 runs of 8 alone, and the full suite. | 2026-12-05 |
| KI-129 | Scheduled tasks piled up under the main chat: every run of a job is a task, and listing a chat's tasks read each one's plan and last words, more every day, and stopped at 500. `subagents.tasks` now reads every page of them (`conversations.list` pages with `before` and filters on `meta`), takes `scheduled` to leave a schedule's runs out (the page) or keep only them (timekeeper, which also reads each job's runs by its `job`), and tells a stopped task's plan and last words only when it is named (`task=`). 1,201 tasks list in 0.05 s. The page shows the tasks not done, with the done ones folded under "Done (N)", 20 at a time. | 2026-12-03 |
| KI-142 | The Settings page took seconds to open, more with every plugin: `all_settings` called `plugins.describe` for each plugin, and each one rediscovered every plugin in every tree (0.39 s for the 19 bundled; 13.9 s in all with a few more). `describe` now takes the manifest the lifecycle holds, with the kinds as the kernel goes by them now (`kinds.definitions_of`), and rediscovers only a plugin it has no record of. The page's call: 21 ms. Kernel 0 net lines. | 2026-12-03 |
| KI-106 | `tests/plugins/test_model_command.py` could not be collected: it imported `waits_for` from the console's tests, which no longer have it. It tested `/model`, which went with the old console; the file is deleted (a Models page replaces the command). | 2026-12-03 |
| KI-53 | A question answered in another front end left the terminal's prompt waiting ("answered elsewhere - press Enter"), and each stale prompt swallowed the next line typed. The console, rebuilt as a bare terminal that answers questions and runs commands, reads the terminal in one place now: a question takes the next line only while it is open, and one answered elsewhere lets go of it. A command runs on a thread of its own, so what it asks is answered at the same prompt. | 2026-12-02 |
| KI-16 | After "Deny once" on loading a plugin, the console said "(loaded the plugin)": `plugins.load` returns the plugin's entry rather than raising. The rebuilt console looks at the entry's state. | 2026-12-02 |
| KI-100 | A saved edit that did not read (a syntax error, a validator refusal) stopped a running plugin and everything that loaded against it: a typo saved into `conversations` took the console, the agent and the HTTP front end down with it. Now, after Cordis's hot reload, the last good copy keeps running, `plugins.list` gives it the error "still running the last good copy; ...", the log says it once, and a later good save reloads it; when that copy next stops (a reload, a crash) it fails with the new file's error. Only an edit of the running plugin's own files: a member that no longer fits a kind its definer changed is unloaded as before, and a broken draft in another tree still stops the copy it shadows (KI-42). Reviewed cold the same day; the review's four wrong-state findings (a kind's member kept, the warning repeated at every sync, a sync with the file still being written dropping the note, a stopped copy still called running) were fixed before it was handed over, and the kernel's own `kernel.workspace` is now read as `config.read` shows it. Kernel +15 lines. | 2026-12-01 |
| KI-94 (part) | A stored value that no longer fit its declaration (settings.json edited by hand, or a plugin changed a setting's type) was handed to the plugin as it was, so plugins coerced their own settings (`agent`'s `_setting_int`). `config.values` now passes it over for the default and logs why, once; `minimum` and `maximum` joined the schema keywords, and the agent declares them instead. Separately, settings.json holds only values other than the default: writing the default removes the key and installing writes none, so the install record keeps only the setting names and the code that moved values left at an old default (`add_settings`, `follow`) is gone; a changed default reaches everyone who left the setting alone. Kernel +16 lines for the check, -19 for storing only what differs. | 2026-12-01 |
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
| KI-65 | Two definitions of "Second Brain's own files"; there is one now (paths.protected). | 2026-11-25 |
| KI-25 | The settings of a plugin that is not running could not be read or written. | 2026-11-25 |
| KI-1 | A conversation is dead for good after an interrupted turn. | 2026-11-24 |
| KI-2 | "Always deny: write a file — ~" makes the workspace unwritable | 2026-11-24 |
| KI-3 | An error whose text cannot cross the wire hangs the caller for 300 s, then kills a healthy plugin. | 2026-11-24 |
| KI-14 | Compaction works once per conversation. | 2026-11-24 |
| KI-17 | The context limit ignores the model | 2026-11-24 |
| KI-18 | The rename of `floor.*` settings to `kernel.*` dropped a stored approval mode. Not a bug in the code: a one-time key rename in settings.json restores it. | note only |
