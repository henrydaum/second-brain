# Working on Second Brain

*Read this before you change the kernel. It is what the people and agents who built it learned the hard way. Henry Daum owns the project; where this file quotes him, those are his rules.*

## What it is

Second Brain is an operating system that AI agents are installed onto. The **kernel** (`kernel/`, about 10,200 lines of pure Python) loads plugins, runs each in a box, and mediates every single SDK call a plugin makes: who started the work, which plugins it passed through, and whether this call may happen now. Everything else is a plugin in `bundled/plugins/`, including the agent loop, the conversation store, the model backends, the tools, the terminal front end and the HTTP front end. An agent can write a new plugin, and the kernel loads it live and asks the person before it runs code it cannot see inside.

Read these four files, in this order:

1. `docs/KERNEL.md`: the map, with every kernel file listed by the system it belongs to.
2. `docs/SDK.md`: the plugin author's reference. Everything a plugin can call is here.
3. `docs/POLICY.md`: the security policy. It is the part most often got wrong.
4. `tests/README.md`: the twelve tenets the kernel promises, which the tests pin.

`docs/AGENT_GUIDE.md` is what the running agent reads about itself. Keep it true whenever you change a tool or a plugin.

## The rules

- **Keep the kernel as small as practically possible.** There is no fixed cap: the old one (10,000 lines) kept moving, so it was dropped on 2026-12-10. Count with `wc -l main.py kernel/*.py kernel/syscalls/*.py` and report the count, and what the change adds, with every kernel change. A change must be worth its lines. Don't make room by squeezing code or cutting the prose that explains it.
- **Kernel changes need the owner's OK before they happen.** Plugins are free to change. Propose a kernel change with what it fixes and its cost in lines. Measure the cost in a scratch copy rather than guessing it.
- **"Prevent stupidity, not maliciousness. Pragmatism is the goal."** A guard earns its place if it cheaply stops an honest mistake by a plugin author or a model. Do not add friction against a determined attacker, and do not defend against things nobody would write.
- **Plugins never decide their own safety.** Trust comes from where the code lives (the bundled tree is trusted and runs inline) and from the validator, never from a plugin's own attributes. A plugin may tighten its rules (`@policy`, `sdk.scope(unattended=True)`), never loosen them.
- **Nothing becomes a setting unless someone is likely to change it.**
- **Output is for people.** Human-readable everywhere, no generated ids ever shown, and plain ASCII on the terminal.
- **Tests are tripwires on the tenets, not a specification.** Add a test only when breaking it would break a promise in `tests/README.md`. Do not pile them on.
- **Write bugs down; fix few.** `docs/KNOWN_ISSUES.md` is the one list. When you see a bug, add it there. Fix only the ones that crash, hang, lose work or add toil every time, and only when the owner picks them: a program patched against every loophole turns into a mess.
- **Mutable data never lives in the checkout.** The data folder (settings, installed plugins, the agent's workspace, logs) sits outside it. Use `SECOND_BRAIN_DATA=/tmp/something` for experiments.
- **The owner commits himself.** Leave changes uncommitted and say which files changed.

## How to run and check things

    python -m venv .venv && .venv/bin/pip install -e .[dev]   # no runtime dependencies; dev adds pytest and pytest-xdist
    .venv/bin/python main.py                                  # the REPL; /help lists the commands
    .venv/bin/python -m pytest -q -p no:cacheprovider -n 8    # about 435 tests: under a minute on 8 workers, a few one at a time
    .venv/bin/python -m pytest -q -p no:cacheprovider -n 8 tests/kernel     # or tests/plugins: one half

On Windows: `py -3 -m venv .venv`, then `.venv\Scripts\python` wherever `.venv/bin/python` is written. The tests about symlinks are skipped unless the account may make them (Developer Mode, or an administrator). To script a REPL session there, `pip install pywinpty` into the venv for a pseudo-console. Python's temp folder must be outside the checkout: the kernel refuses to write test data into its own code folder, and Python falls back to the current folder when it cannot write to `%TEMP%`.

- The kernel's tests are in `tests/kernel/`, the bundled plugins' in `tests/plugins/` (tests/README.md says what belongs where). While you work, run the test files for what you touched. Run the full suite once at the end, on 8 workers (`-n 8`), and never two full runs at once: several tests are timing-sensitive and fail under load. 8 workers ran clean three times out of three on a 20-core machine; 20 (`-n auto`) takes about 20 s, and once KI-77 was fixed (2026-11-27) failed one run in three, on KI-78's test. If a test fails once, run it alone before you believe it.
- **Drive the REPL after any change a person would see.** It needs a real model, and none is set up at first: add a profile on the Models page (`/llm/models`) or with `/config llm.profiles`; the first one is the default until another is chosen. There is no offline model since 2026-11-26, so no test runs a model turn, and the agent loop is checked here by hand. To script a session, run `main.py` under a pseudo-terminal with a scratch `SECOND_BRAIN_DATA`. The vcs plugin asks before its first `git add` and `git commit`; answer "2" (always) once.
- No real model has been run end to end in the build environment, which had no internet. The OpenAI-compatible and Anthropic backends are tested against a fake server only. Try one with a real key before you trust it.

## How the kernel fits together

- **One call path.** Every call, from a box's pipe or an inline box, goes through `dispatch.py`. It checks that the caller's code shows the call, extends the **chain** (who started the work: the person, the kernel or a plugin on its own; then every plugin it passed through), asks `security.py` for a verdict, and calls the provider's box.
- **Verdicts are free, ask or never.** The order is fixed: a standing "always deny", a standing "always allow" (the person outranks every plugin and mode), then the approval mode (lockdown refuses), then the person — unless the work is **unattended** (`sdk.scope(unattended=True)` anywhere up the chain: the one tag the kernel reads, and it sticks), where what would reach the person is refused instead. Attendance is not a mode: one mode, the person's, answers everything. The person's lockdown refuses approvals only; ordinary `dialog.ask` questions still reach them.
- **Boxes.** Bundled code runs inline. Everything else runs in its own process, and only JSON crosses the wall. Generators become **pull streams**: a read runs the generator to its next `yield` on the reader's thread, with no feeder thread and no read time limit. Objects become **handles** owned by the plugin that made them.
- **The box side of the kernel** is `__init__.py` (the one door plugins import: `from kernel import Plugin, capability, policy`), `plugin.py`, `sdk.py`, `sandbox.py`, `wire.py` and `loader.py`. These files are stdlib-only and import nothing else from the kernel; a test pins that. A process box empties the kernel package's import path after boot, and the validator refuses every other kernel module in plugin code.
- **The lifecycle** (`lifecycle.py`, one worker thread) is the only thing that changes a plugin's state. A plugin runs only while everything it requires is provided. An edit reloads it and its dependents.
- **Every call can be observed.** A method marked `@observe` hears each SDK call after it happens, with its arguments, caller and result (`proc.run`'s result even lists the files it changed). To react to what a plugin or the agent did, observe the call; don't poll and don't watch files. Before designing a new mechanism, check whether observers, kinds or an existing call's result already give you what you need.

## Traps we fell into

- **A plugin's own `threading.Thread` loses the chain.** Its calls become "a plugin on its own", so its tags, the unattended mark among them, are silently dropped. Always use `sdk.threading.start/join`. The validator points there.
- **Streams run on the reader's thread.** Never hold a lock, a `threading.local` or a sqlite connection across a `yield`. A read that the provider's stop cuts must raise, never end cleanly; a clean end once recorded a truncated model reply as complete.
- **Guards judged by spelling leak.** A shell glob (`head ../s*`), a Windows `\\?\` prefix, a trailing dot, or another case on a Mac all reached `settings.json` at some point. Judge what a path actually resolves to or matches, and fold case where the disk does.
- **The terminal gives the next line to the newest read.** A question asked before the main loop starts reading loses its answer to it.
- **Names collide.** The kernel's policy module became `security.py` because `kernel.policy` was also the decorator plugins import.
- **The validator refuses `exec`/`eval` even in bundled code**, and a module-level `timeout` or a misspelt declaration (`sub_process`) is refused on purpose. A plugin that should run may not be able to. Read the error; it says what to write instead.
- **A `@capability` on a mixin or other base class is ignored without a word.** The kernel reads only the plugin class's own body. Mark methods on the plugin class itself.
- **Approval fatigue is the real product risk, more than any hole.** Before you add a question, ask whether a standing answer or the chain already covers it.

## How to work

- **Plan kernel work with line counts before you write it.** Then build it in parts, reporting after each, rather than in one long sweep.
- **Have someone else review every kernel change.** Independent reviewers, whether people or sub-agents reading the code cold and running experiments, found real bugs in every round of this project: a silently truncated stream, a thread cap that failed whole turns, a glob that read the secrets, a lockdown that lapsed when its plugin stopped.
- **Say what you ran and what you inferred, in different words.** Linux is where it was built. Windows 11 (Python 3.14) was run on 2026-11-26: the full suite, and a REPL session under a pseudo-console with the mock backend (chat, the vcs questions, files, a command, `run_python`, `/help`, `/quit`). It works there; `docs/KERNEL.md` §10, "Limits", says what differs, and KI-73 is what is still open. Nothing has run on macOS.
- **Keep experiments in a scratch folder.** Leave nothing stray in `bundled/`, `docs/` or the data folder.
