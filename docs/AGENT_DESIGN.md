# Second Brain as I would want it — the agent design

*2026-11-23. Henry handed me the bundled plugins ("Build your ideal AI agent using the plugin system we've laid out"), with one rule: no kernel changes. This is the plan; what was built, and how it felt, is at the end.*

## What an agent like me actually leans on

Working in this desktop for forty hours, the things that made me effective were, in order:

1. **Running code.** Nearly everything I do is a short program: read files, count, compare, call tools in loops. One tool that runs code against the SDK beats a dozen narrow tools.
2. **Notes that outlive the conversation.** `~/notes/` — who the person is, how they like to work, what is in flight — read at the start of every turn. Without them every conversation starts from zero.
3. **Helpers in parallel, with briefs.** Research split across several sub-agents, each told exactly what to find and where, reporting to a file.
4. **A plan I keep current.** The status line I update as pieces finish.
5. **Checking before claiming.** Run it, read the output, then say it. A habit, so it belongs in the system prompt.
6. **Procedures I can reuse.** How to record a demo, how to brief a verifier — written once, followed again.
7. **Being able to undo.** Git, checkpoints.

The kernel and the plugins built so far already give 4 (todo), 5's tools, 7 (vcs), and the skeleton of 3 (spawn_subagent). The rest is this plan.

## The plugins

| plugin | what it adds | the tools the model sees |
|---|---|---|
| **code** | run Python against the SDK, with `print` captured and JSON variables kept between runs per conversation | `run_python(code)` |
| **memory** | durable notes in `workspace/memory/`: an index in the system prompt (it changes rarely, so the cache holds), notes read on demand | `remember`, `recall`, `memory_note` |
| **skills** | reusable procedures in `workspace/skills/<name>/SKILL.md`: one line each in the system prompt, the full text loaded when needed; the agent may write new ones | `use_skill`, `save_skill` |
| **subagents** (extended) | several helpers at once, each with a brief and an optional fresh start; results gathered | `delegate(tasks)` alongside `spawn_subagent` |
| **web** | fetch a page as readable text; search through a provider whose key is a secret setting | `fetch_url`, `web_search` |
| **timekeeper** | jobs that run an agent turn on a schedule in their own conversation, and notify when done | `schedule`, `schedules`, `unschedule` |
| **prompt** (rewritten text) | working principles: verify before claiming, keep the plan current, use code for data work, write notes, ask when unsure, how to extend Second Brain | — |
| **tools** (extended) | plugin development: scaffold a plugin, read its recent log lines, check it loaded | `new_plugin`, `plugin_status` |

Each is a plugin on the contract as it is. Where the contract gets in the way, that goes into the feedback at the end, not into a workaround that hides it.

## What was built

All plugins, no kernel change. Tool names are what the model sees (a method's own name unless two tools share it).

| plugin | tools | notes |
|---|---|---|
| code (new) | run_python | the model's code runs as a script in its own process with `sdk` in scope; `print` and the last line's value come back; a `state` dict of JSON values survives between runs in a conversation; refusals point at the model's own line numbers |
| memory (new) | remember, recall, forget | notes as .md files in workspace/memory/; their index sits in the system prompt and stays byte-identical while notes are appended to, so the cache holds |
| skills (new) | use_skill, save_skill | procedures in workspace/skills/<name>/SKILL.md, listed in the system prompt; three seed skills shipped: write-a-plugin, research-with-helpers, check-your-work |
| subagents | spawn_subagent, delegate | delegate runs up to six helpers at once (forked or fresh), each brief ending with a request for a short report; stopping the parent's turn stops them; helpers never ask for approval |
| web (new) | fetch_url, web_search | pages as readable text (headings, lists, useful links), read on with start=; search through DuckDuckGo (no key), Brave (key) or SearXNG |
| timekeeper (new) | schedule, schedules, unschedule; /jobs | schedules in plain words ("every day at 08:00"); each job runs an agent turn in its own conversation and the person gets a notice with the answer; jobs never ask for approval |
| vcs | checkpoints, restore_checkpoint | the model can now list checkpoints and put the files back (the person is asked); helpers' and jobs' turns no longer try to checkpoint (they may not run git) |
| prompt | — | system.md rewritten as working principles: understand first, plan with todo, prefer code, check before claiming, delegate with briefs, remember, reuse skills, be plain |
| agent, console | — | tools get short names; the model may also use the long spelling; each turn ends with one dim line in the console: tokens in, how many came from the prompt cache, tokens out |

Tried end to end in the REPL with the mock model: run_python with state across calls, remember and recall, use_skill, two helpers through delegate, a scheduled job and /jobs, and restoring a checkpoint. The cache line showed the prompt prefix holding (81%, then 100% on later turns of a conversation).

## How it felt to build on this kernel

Honestly: good. Five plugins were written by sub-agents and one by me in about an hour, none needed the kernel changed, and the pieces composed without wiring:

- **Kinds carry the design.** A tool, a console command, a prompt section and a hook are each one decorator on a method; the agent, the console and the prompt plugin find them by themselves. The timekeeper's author summed it up: "tools, a console command and a prompt note are three decorators, and the other plugins pick them up with no wiring."
- **Safety costs plugin authors nothing.** Every effect goes through the SDK, so a tool's code is just its logic; approvals, standing answers and secret handles happen around it. `min_approval_mode = "lockdown"` made helpers and scheduled jobs safe in one line.
- **Tags on the chain earned their keep immediately.** run_python keeps state per conversation, the read-before-write gate is per conversation, the timekeeper's prompt section knows it is in a scheduled run, /model knows the person is at the console — all from `sdk.context`, with no parameter threaded anywhere.
- **The validator's messages teach.** Every refusal said what to write instead, and fixes were immediate.

Where it rubbed, in order of how often we hit it:

1. **Work in parallel loses the chain.** delegate, the console and the timekeeper all needed threads. A plugin's own thread drops the call's chain, tags and clock, and keeping them took `contextvars.copy_context()` — which leans on how the inline box stores the chain. Threads also make any non-bundled plugin untrusted, so outside the bundled tree nobody can do this at all.
2. **Running code means writing files.** `scripts.run` wants a file in the scripts folder and sends `print` to the log, so run_python writes a temporary script into the person's workspace, wraps `print`, and translates line numbers back. A persistent interpreter is impossible because `exec` is refused even for bundled code.
3. **A plugin-level lockdown outranks the person's "always allow".** Correct by the rules, but it means a hook firing inside unattended work (the git checkpoint) fails even for a command the person always-allowed.
4. **Small SDK gaps, each found by one plugin:** net.http ignores a page's charset and offers no raw bytes; a redirect to the same host asks twice; there is no way to ask "is this secret set?" without revealing it; a plugin cannot find its own folder; `fs.list` answers absolute paths while `fs.search` answers relative ones; `plugins.validate` passes a misspelt kind silently; a timer tick's time limit is undocumented; nobody hears when a hook fails.

## Kernel suggestions, most valuable first

1. **`sdk.spawn(method, args)` / `sdk.parallel(calls)`** — run work of one's own in parallel *under the current call*: same chain, tags and clock, visible to the floor, cancelled with it. Replaces every hand-made thread above and lets non-bundled plugins do it without becoming untrusted. A one-shot `sdk.timers.after(seconds, method, args)` belongs with it (exact wake-ups, no polling).
2. **`sdk.scripts.run_code(text, state=...)`** — run source text without a file, and return what it printed alongside its value. Optionally, later, a persistent session per caller.
3. **Decide whether "always allow" passes a plugin's lockdown.** Either is defensible; today it silently breaks hooks in unattended work.
4. **Surface hook failures** — to the person as a notice, or to the model in the next context note — instead of only the log.
5. **net.http:** honour the charset (or return bytes on request); follow same-host redirects under the one approval.
6. **Small ones:** `terminal.read(hidden=True)` for keys; `config` "is this secret set?"; `sdk.paths.get("self")`; a relative-paths option on fs.list; validate warns about a kind nobody defines; a line number on declaration errors; timer tick limits in the docs.

Of these, only the first two change what plugins can be; the rest are polish.
