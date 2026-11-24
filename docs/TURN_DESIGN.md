# The turn — a design for the bundled plugins

*2026-11-23, for Henry's review. Nothing here is built. Research behind it: `~/research/turn/` (the old Second Brain's state machine, hooks, commands, forms, front ends, tools and subagents; the DeepSeek Harness's loop, hooks, tools, sessions and subagents; Poker Monster's typed actions), each with file and line.*

## In one paragraph

A conversation is an **append-only log of typed actions**, each node pointing at its parent, so it is a DAG: a fork is a second child of one node, and a branch is a head. The **state** of a conversation is derived from the path root → head, the way Poker Monster derives what is legal from the phase; every change is an **action class** with `is_legal()` and `enact()`. The **agent loop** is one of several actors that enact actions on a conversation; the person, commands, subagents and hooks are the others, and they all act through the same door, at any time. **Tools, front ends, commands and hooks are kinds.** **Undo** is moving a head to an earlier node; a git checkpoint per turn undoes the workspace to match. Six bundled plugins: `conversations`, `llm` (with a `mock` backend), `agent`, `tools` (the basic ones), `console` (a front end and the commands), `vcs` (the git checkpoints).

## 1. Conversations: the DAG and the state machine

**Storage** (tables owned by the plugin, in the db): `conversations_nodes(id, conversation, parent, kind, body JSON, by, at, turn)` — appended, never updated; `conversations_heads(conversation, head, title, created, parent_conversation, forked_at)`. A conversation is a head plus everything reachable from it. A fork makes a new head on an existing node: the two conversations share their prefix by reference, nothing is copied, and the parent is recorded on the child — the one thing DeepSeek's design leaves out (its DAG lives only in its storage layer).

**Actions** (one class each, Poker Monster style — `is_legal(phase) -> (ok, reason)`, `nodes()`, `enact()` = check, append, move the head, fire hooks):

| action | who | body |
|---|---|---|
| UserSaid | a front end | text, attachments |
| ModelSaid | the agent | text, tool calls, usage; `interrupted` if cancelled |
| ToolCalled / ToolAnswered | the agent | tool, args / result, error, attachments |
| CommandRun | a front end | the command, its arguments, its output |
| FormStep | a front end | one answer in a form |
| ApprovalAsked / ApprovalAnswered | the floor, through the agent | the question, the answer |
| Compacted | the agent | summary; the span it stands for (the old nodes stay) |
| Forked | whoever forks | the new conversation's id |
| SubagentSpawned / SubagentReturned | a tool | child conversation; its report |
| TurnBegan / TurnEnded | the agent | reason: completed, cancelled, error, blocked |

**Phase** is a small derived object: `turn_open`, `awaiting` (model | tool ids | approval | form), `depth`. **Legality** is a table, like Poker Monster's ACTION_MAP: ModelSaid only while a turn is open and the model is awaited; ToolAnswered only for a pending call; FormStep and ApprovalAnswered only while that question is open, and only from a front end (`sdk.caller` says so, and cannot be forged); TurnBegan illegal while a turn is open on that head; Compacted and Forked between turns only.

**UserSaid and CommandRun are legal at any time, mid-turn included.** This is the fix for the old pain: the person never waits. What they append is picked up by the loop at its next read (DeepSeek's "steer"); a command runs at once and its node is in the log, so the model sees what the person did (the old `reveal_user_commands`, now the default: names and arguments, never secret values).

**Undo** moves a head back; nothing is deleted, and the abandoned tail can become a branch. Poker Monster's rule — no cancel after information was revealed — returns in another form: moving the head back past a ToolCalled undoes the transcript, not the world. Section 6 undoes the world.

**The capability** `conversations`: `create`, `act(conversation, action)` (the one door; illegal → `Failed` with the reason), `read(conversation, until=None)` (the path, for prompts), `fork(conversation, at=None)`, `undo(conversation, to)`, `list`, `follow(conversation)` — a long-lived **stream** of nodes as they are appended, plus ephemeral events (model tokens, tool progress) that are never stored. Front ends and subagent waiters read that stream. `publish(conversation, event)` lets the agent send the ephemeral events.

## 2. Hooks: first-class this time

One kind, `hook`, defined by `conversations`: `@capability("memory", kind="hook", points=["turn_ended"], order=50) def remember(self, sdk, event)`. Hooks fire inside `enact`, after the append, so **every action is a hook point**, not only the agent's. The points are the action names plus four that the agent fires around the model call (all declared in the one definition, so a misspelt point fails at load):

| point | may return | used for |
|---|---|---|
| `<action>` (after any action) | nothing | observers: ledger, git checkpoint, notifications |
| ~~`before_prompt`~~ | — | *replaced (2026-11-23) by the `prompt` plugin's kind `prompt`: members with `where="system"` (stable text, cached) or `where="context"` (per-turn facts, sent as a note at the tail only when they change)* |
| `before_model` | the messages, changed | compaction, context trimming, injecting memory |
| `before_tool` | `{"args": ...}` or `{"deny": reason}` | agent-level vetoes (the floor's policy still judges the call itself) |
| `turn_ending` | `{"send_back": note}` | the old EndTurn verdict: make the model keep going |

Rules, written down once: handlers run in `order`, then by name; a handler that raises is logged and skipped — a hook can never break a turn (the old rule, kept); a misspelt point fails at load (the definer validates `points`); the agent lists hooks once per turn. What goes wrong if we skip this: the old app had six hooks bolted onto the loop and a separate event bus for everything else, and `end_turn` fired on two of nine exits.

## 3. The agent loop

`agent.turn(conversation)` — called by a front end with `with sdk.scope(conversation=c, by="user")` after it appended UserSaid. Steps, copied from DeepSeek where they fit:

1. TurnBegan. Claim what is new since the last turn (UserSaid, CommandRun nodes).
2. Assemble: the system prompt from `prompt.build` (byte-identical while nothing stable changes, so caching works; per-turn facts go in a ContextNoted node at the tail, only when they change), the path as messages, the tool list (`sdk.kinds.list("tool")`, filtered by the conversation's profile). `before_model`.
3. Call `sdk.llm.chat(messages, tools)` and read the stream; publish tokens as ephemeral events; on the end append ModelSaid (or, if cancelled, ModelSaid with `interrupted`).
4. If it called tools: `before_tool` for each; run the batch through `sdk.kinds.call("tool", ...)` — in parallel on threads, except tools marked `exclusive`, which run alone; append ToolAnswered in the model's order; a tool that was started but never answered gets "outcome unknown", never an automatic retry. Back to 2.
5. If it answered in text: `turn_ending`; a send-back re-enters at 2. Else TurnEnded.

Everything the loop needs it reads from the log; it keeps no message list in memory, so a crash or a reload loses nothing but the step in flight. **Cancel**: `agent.stop(conversation)` sets a flag the loop checks between steps and between tools; a running tool finishes or times out (the kernel has no cancellation yet — the one piece of this design that would improve with one). Tags: every call the loop makes runs under `scope(conversation, turn)`, so tools, the database and hooks know their branch without being told.

**Compaction** is a `before_model` hook, not loop code: when the context is near the limit it appends Compacted and returns the shortened messages. The old nodes stay; `read` skips what a summary covers.

## 4. Tools, front ends, commands

| kind | definer | member | keywords | closed |
|---|---|---|---|---|
| `tool` | agent | any signature; docstring + `Args:` become the schema | `exclusive=False`, `prompt=""` (static text for the system prompt), `schema=None` (escape hatch) | no — a script may call a tool directly |
| `command` | console | `run(self, sdk, conversation, args)` | `usage=""`, `form=None` (a list of fields), `show_to_model=True` | no |
| `frontend` | conversations | `show(self, sdk, event)` | `display_name`, `supports_streams` | yes |

**Tools** return a JSON value, or `{"text": ..., "attachments": [paths]}`; they raise `Failed` to fail. The agent renders results for the model and spills very large ones to a file with a preview. Model-facing names replace the dot (`weather__forecast`). Because a tool is a capability method, the floor's policy, labels and standing answers apply to every call, and approvals carry the conversation tags. The `tools` plugin ships the basic set by wrapping the built-ins: read, write and edit a file, list, search, run a command, run a script.

**Front ends** need almost no contract: one reads `conversations.follow` and calls `agent.turn` and commands. The kind exists so the conversations plugin can push a notice when nobody is following, and it doubles as the floor's `dialog` member so approvals land in the same window. The `console` plugin is the first: a terminal REPL, also the definer of commands.

**Commands** run at once, in the caller's thread, never through the model; the console appends CommandRun. A command with `form` is driven by the console: one FormStep per field (a dialog per field on a terminal; one screen on a richer front end), then one call with the answers — so a form never blocks a turn, and a half-filled form survives a restart because its steps are in the log. The model may not fill forms (the old rule, kept).

## 5. Subagents

A subagent is a **fork plus a turn**: `conversations.fork(c)` gives the child the same context by reference; `agent.turn(child)` runs it; the parent's tool reads `follow(child)` until TurnEnded and appends SubagentReturned with the report. Several children run in parallel because each `agent.turn` is its own call on its own thread. The spawning tool sets `min_approval_mode = "lockdown"`, so a child cannot ask the person — the old rule for free. Depth is bounded by the floor's chain limit; the spawner also keeps a count. A fresh (unforked) child is `create` + `turn`. What a child inherits is the transcript, not the workspace: see the next section.

## 6. The workspace under git

A `vcs` plugin, a hook at `TurnEnded`: `git add -A` and `git commit` through `sdk.proc.run` (two "always" answers from you, once), the commit message carrying the node id, a table `vcs_commits(node, sha)`. No change, no commit. **Revert** to a node: find the commit at or before it, `git checkout <sha> -- .`, then a new commit "revert to n123" — so a revert is itself undoable, and nothing is ever reset hard. Hand edits found at revert time are committed first as "your edits", so every point stays real; untracked files are left alone. The repository is kept out of the person's way: a separate git dir under the data folder with `--work-tree` on the workspace and an exclude list (temp, environments, big files), not a `.git` dropped into their folder. `conversations.undo` and `vcs.revert` are two calls; the console's `/undo` does both.

The honest cost: **parallel forks share one working tree.** Two children editing files at once step on each other. The answer is either transcript-only children (they read, they don't write — good for research subagents), or a `git worktree` per writing child, merged by the person. I would start with the first and add the second when a case needs it.

## 7. Build order and size

1. `conversations` (DAG, actions, hooks, follow) — about 600 lines.
2. `llm` (router, profiles, `llm_backend` kind) with `mock` — about 300.
3. `agent` (the loop, the `tool` kind, compaction hook) — about 500.
4. `tools` (the basic set) — about 300.
5. `console` (REPL front end, the `command` kind, `/undo`, `/fork`, forms) — about 400.
6. `vcs` — about 150.

Each step is testable with the mock model, and each is a plugin: none of it touches the kernel.

## Decisions I need from you

1. **Actions as the one door** (`conversations.act(c, action)`), with the person's actions legal mid-turn — yes?
2. **Hooks as one kind with `points`**, firing on every action — yes? (The alternative, one kind per point, gives load-time checks but a new point means a new definition.)
3. **Forms as steps in the log** driven by the front end, never blocking the loop, not fillable by the model — yes?
4. **Git as a separate git dir** in the data folder, never a `.git` in the workspace — yes?
5. **Subagents transcript-only at first** (no writes to the workspace), worktrees later — yes?
6. **Build order** as above, starting with `conversations` — go?
