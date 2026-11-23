# Retrospective — November 2026

Where Project Sinnoh stands before the bundled plugins (agent loop, conversations, database, REPL, tools). Four sub-agents researched it: the state of the work against the spec, the old Second Brain, Cordis and the DeepSeek Harness, and footguns in the plugin contract. Their full reports are in `docs/retrospective/`. "Verified" means someone ran it; "inferred" means it was read in code but not run.

*Since this was written (same day): the demo videos, the tour transcript, the old plan documents and the audit were removed from the repository, and background script runs were removed from the SDK. The reports cite some of those documents (AUDIT.md, KERNEL_REVIEW.md, the plans); they are in git history at commit a956797.*

## The short version

The kernel is in good shape for **direct calls**: one call path, one policy, sturdy boxes, 891 passing tests and a 472-check tour. What it lacks is almost everything a plugin needs for **work that is not a direct call**: knowing who a call is for, stopping a call, calling a tool picked at run time, having more than one provider of a kind, and things that happen on their own (events, timers). Each of these decides how plugins are written. They are cheap to add now and expensive after fifty plugins. I recommend we settle the ten items in "Decide before the first plugin" first; most are small kernel changes.

## What is done

| Spec checkpoint | Status |
|---|---|
| 1. Plugin base class, manifest, blank SDK, main.py | Done. The manifest is read from the source without importing it. |
| 2. Subprocess boxes, policy, approval | Done, and well beyond the brief (modes, `@policy`, standing answers, dialogs). |
| 3. Install: dependency order, watcher, **pip**, **install record in SQL** | Half. Ordering and the watcher work. Nothing installs pip packages, and there is no install record. |
| 4. Uninstall "without a trace", dispose, safe shutdown | Half. Unloading works. Uninstall does not: delete a plugin and its settings stay in settings.json (verified). |
| 5. Capabilities appear and disappear with plugins | Done. |
| 6. Conversation DAG and agent loop as plugins, stored in SQL | Not started. |
| 7. REPL and mock LLM plugins; the model writes a plugin | Not started, and blocked by a contract question (below). |

The repo's demos called "checkpoint 3" and "checkpoint 4" show the spec's checkpoint 5 and half of 4. The install half was deferred by your decision, but from outside it reads as "3–5 done".

Size: about 8,100 lines of runtime (floor 4,157, syscalls 2,099, secondbrain 1,737), 6,700 of tests, 1,850 of tour, and 4,400 of docs. No third-party dependencies.

## What works well

1. **One call path.** Every SDK call goes dispatch → rule → policy → act. Any "can X happen?" question is answered by reading one function.
2. **The manifest is read, not run.** The floor never imports a plugin to learn about it, and a refusal names the file and line.
3. **One lifecycle rule.** "A plugin runs only while everything it requires is provided by an active plugin" handles edits, deletions, crashes and shutdown.
4. **Boxes.** Process and inline boxes share one interface, error codes cross the wall intact, and timeouts pause while the person is being asked.
5. **Error messages teach.** "use sdk.fs.write instead of >" is the kind of message a model can act on.
6. **Small and tested.** The kernel is a fifth of the old one's size, and bugs found by the audit were fixed the same day.

## What is unfinished or rough

- **Install, pip, uninstall record.** The spec wants the record in SQL; FLOOR.md says the floor keeps no database. One of the two has to give.
- **Scope creep in a sensitive place.** The approval system (modes, `@policy`, `@approval_mode`, `@dialog`, argument-aware rules, the shell parser) is the largest piece beyond the spec; the last four commits added 4,400 lines. It is good work, but every decorator is one we must keep supporting.
- **Open audit items:** signal order in main.py, plain handles never released, validator names derived at run time, duplicated `_protected`/`_own_secrets`.
- **FLOOR.md §6 promises "listeners, timers" undone on unload.** Neither exists.
- **main.py has nobody to answer questions**, so every ask is refused until a front end exists.
- **Spec systems with no design yet:** subagents, the Timekeeper, the system prompt and prompt caching, skills, workspace version control, live voice, computer use.
- **Repo hygiene:** 21 MB of video committed; two plan documents lack the "Historical" banner.

## What the others had that we don't

**The old Second Brain** had an event bus, timers and cron, a ledger of what each approval granted, hooks, LLM profiles and budgets, subagents, attachment parsing, a settings schema for the UI, and a package manager. Most of these can be plugins, but only if the contract lets them be (items 1, 3, 4 and 7 below). Its lessons still apply: order must never depend on file names; every "started" needs a "stopped"; uninstall reads its record; unattended work refuses rather than waits; `on_load` must not create state that uninstall can't remove.

**The DeepSeek Harness** is built on "seams": one registry with many providers (LLM backends, subagents, tools, compaction). Its conversations are an append-only event log with a versioned format; it writes a checkpoint before each model request and tool run and marks an interrupted tool "outcome unknown" rather than retrying it; its tools carry per-parameter descriptions for the model; it spills big results to files. All worth borrowing for the bundled plugins.

**Cordis** charges effects to the caller: a registration made by plugin B is undone when B unloads. We have the start of this in handles, but no idiom. Cordis has no versioning and came to regret it.

## Decide before the first plugin

These change how every plugin is written. Each is ranked by how much it would cost to add later.

1. **Call context.** A plugin method gets `(self, sdk, args)` and nothing else: no caller, no conversation, no turn, no way to be stopped. Closing a running stream from another thread failed and killed the plugin (verified). *Fix:* an opaque context on the chain — `sdk.context` (caller, root, tags like conversation and turn), `with sdk.scope(conversation=c):` to add tags, and `sdk.cancelled()`, with every SDK call in a cancelled scope failing with code `cancelled`. This is the single change that unblocks the most.
2. **A slow call kills the whole plugin.** A call over its timeout stopped the process, left the plugin failed until its file changed, and sent everything that required it to pending, state lost (verified). Inline boxes behave differently: the same plugin acts one way bundled and another installed. *Fix:* a timeout fails that call and cancels it; kill the process only if it stops answering a ping; restart it automatically with backoff; give streams an idle limit per item.
3. **No calls chosen at run time.** `sdk.call(name)` with a computed name is refused (verified). The agent loop, the REPL and the Timekeeper all need it. *Fix:* one sanctioned dynamic path, judged per call at dispatch, asking with the real method and arguments.
4. **One provider per capability, and the alphabetically first wins** (verified). LLM backends, tools, front ends, parsers and search engines all want many. `@approval_mode` and `@dialog` are already special cases of this. *Fix:* one general rule for "many providers of a role", with a way to list them and call one, and a setting to pick the default.
5. **Reserved names.** A capability may not share a name with anything on the SDK, and that list is computed from the class. Adding `sdk.context` later breaks any plugin already called `context`. *Fix:* reserve a word list now (context, scope, cancelled, caller, emit, events, spawn, schedule, call, stream, handle, version, …).
6. **Tool descriptions for models.** Parameters have no descriptions and no JSON Schema. *Fix:* one convention — Google-style `Args:` in the docstring, a fixed set of types, turned into JSON Schema by `info.describe`.
7. **No events, and streams arrive in batches of 64.** Twenty tokens sent 0.1 s apart arrived all at once after 2 s (verified). *Fix:* deliver what is ready; let a subscription be a long-lived stream.
8. **The REPL can't be a plugin.** `input()` is refused and a box's stdin is empty. *Fix:* decide between a REPL built into main.py and a "console front end" contract.
9. **No contract version.** *Fix:* one class attribute, defaulting to 1, so the floor can load version-1 plugins after version 2 exists. This is what would have saved your fifty-plugin rewrite.
10. **Nothing starts work as the person.** Only the test harness sets the chain root to "user", so a message typed into a front end looks like a plugin acting on its own. *Fix:* a sanctioned way for a front end to say "this came from the person".

## Decide soon

- **Background work** (`sdk.spawn`, timers) that carries the chain. Today a thread makes a plugin untrusted and loses the chain.
- **Shared base classes.** `@capability` on a base class is silently dropped (verified), and no other decorator is allowed. A shared "Tool" base class is the first thing an author will write.
- **Plugin settings** are not type-checked (`"lots"` was accepted for an int; verified), and `self.settings` never refreshes after a write — the old app's copy bug.
- **net.http can't stream and proc has no stdin**, so an LLM backend and a shell session can't be trusted plugins.
- **Install hooks**, a data folder per plugin, and the install record.
- **A rule for reloads:** memory is a cache; what matters lives in the database or in files.
- **A fake SDK for plugin tests**, before every plugin invents its own.
- **One person or several?** It changes the chain root, standing answers and settings scope.

## Hot takes

- **The fragile heart of the contract is the manifest reader.** Reading grants from literal source text is clever and keeps the floor honest, but it is what refuses dynamic calls, shared base classes and computed settings. Each exception we add weakens it. Decide how far it goes before the first plugin, not case by case.
- **We over-built approvals and under-built everything else.** The policy system is richer than anything the spec asked for, while the agent loop — the point of the app — has no home yet. Freeze the policy surface now.
- **Most "features" of the old app should stay plugins.** Event bus, cron, ledger notes, widgets: keep the floor to mechanisms (context, cancel, roles, timers) and let plugins own the meaning.
- **Commit the video elsewhere.** 21 MB in git will be 200 MB by checkpoint 7.

## Crazy ideas

1. **The workspace is a git repo.** Auto-commit after every agent turn, tied to the node in the conversation DAG. Undo and time travel come free: "go back to before turn 12" checks out the commit and forks the conversation.
2. **Every turn is recorded and can be replayed.** Log every SDK call and its result per turn. Replay a turn with a mock LLM to get a regression test, or to show the person exactly what happened.
3. **Plugins prove themselves.** A plugin ships tests; the floor runs them before promoting an edit, and keeps the old version running if they fail.
4. **Rehearsal mode.** Run a turn against a copy-on-write workspace, show the person the diff of all its effects, and approve them as one batch.
5. **Approval modes earn trust.** A new mode runs in shadow first, guessing the person's answer; once it agrees 95% of the time over fifty questions, offer to let it decide.
6. **Scoped grants.** "Yes for this conversation" or "yes for the next hour", expiring by themselves.
7. **Policies in plain words.** "Never touch my tax folder" is compiled into a standing deny and shown back for confirmation.
8. **Budgets on the chain.** Tokens, dollars and seconds travel with the chain like a clock; a subagent gets a slice of its parent's.
9. **Self-healing plugins.** When a plugin crashes, hand the traceback and the file to the agent and offer its fix as an edit for approval.
10. **Live type stubs.** Generate `sdk.pyi` from `info.describe` so an editor, and the model, sees every capability with its types.

## Proposed order

1. Agree on items 1–10 above (a conversation, then small kernel changes).
2. Build the bundled plugins in dependency order: database, conversation log, mock LLM, agent loop, basic tools, REPL.
3. Finish install and uninstall (checkpoints 3–4) once the database plugin exists, since the record may live there.
