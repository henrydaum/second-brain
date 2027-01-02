# What the tests pin

The kernel is stable, so its tests are tripwires, not a specification: one or a few tests per
**tenet** below, each checking the principle, not a message's wording or a variable's name. The
bundled plugins are still changing, so their tests are looser and may be rewritten freely.

A test earns its place if breaking it would mean Second Brain broke a promise below.

The two live apart: `tests/kernel/` pins the tenets, `tests/plugins/` holds the bundled plugins'
tests (one file per plugin, named after it). `tests/conftest.py` serves both: every test gets its own
data folder. Run one half with `pytest tests/kernel` or `pytest tests/plugins`. A kernel test builds
the small plugins it needs itself and never depends on a bundled one; a test that loads the bundled
tree belongs in `plugins/`.

## The kernel's tenets

1. **The manifest is read, never run.** A plugin's declarations (name, requires, settings, kinds,
   capabilities, policies, observers, the SDK calls it makes) come from its source text; the kernel never imports
   plugin code to learn about it. A broken plugin is refused with the file and line and what to write.
2. **The validator decides trust.** Pure standard library plus the SDK is trusted; a way around the
   SDK (files, network, processes, the interpreter's internals) is refused with the SDK way to do it;
   a library the kernel cannot see into makes code untrusted: it runs in its own process and needs the
   person's yes. Everything in the bundled tree is trusted and runs inside the kernel.
3. **One call path.** Every SDK call goes through one dispatcher: the caller's code must show the call
   (or the kind it reaches through; a plugin that ships with the app may pass on a call by its name,
   judged like any other), the chain records who called whom, and it is bounded in depth.
4. **The policy decides: free, ask or never.** Built-in rules judge by arguments (folders, sites,
   commands, settings); a plugin's own @policy can only tighten; standing answers ("always") are kept
   per method and grant, and settle the same question already waiting in line; the approval mode (lockdown, ask, yolo, a plugin's mode) answers, after the
   person's "always deny" and "always allow", for unattended work too (sdk.scope(unattended=True)),
   which never reaches the person, down the whole chain; nobody there to answer means no.
5. **Boxes keep plugins apart and alike.** Process and inline boxes behave the same; only JSON crosses
   the wall; generators become streams and objects become handles owned by their maker; a crash or an
   overrun fails the call, not the kernel, and the plugin is started again a few times; a call's clock
   stops while the person is being asked.
6. **The lifecycle settles by one rule.** A plugin runs only while everything it requires is provided
   by an active plugin; an edit reloads it and what depends on it (an edit that does not read leaves the
   last good copy running); a deletion unloads it after its
   dependents; the workspace shadows installed, which shadows bundled; shutdown unloads dependents first;
   a plugin the person turned off stays unloaded through restarts and edits until turned back on.
7. **Installing and uninstalling.** The first load installs (pip after a yes, a storage folder,
   on_install); deleting uninstalls (on_uninstall, settings, the storage folder, the
   packages it added, its place on the disabled list) — and nothing is uninstalled on a guess.
8. **Kinds.** A kind is a label on capability methods: members are listed and called through it by a
   literal kind name; a closed kind answers to its definer only; the kernel's own kinds (dialog,
   approval_mode, repl) are called by the kernel alone.
9. **Context.** sdk.caller is the kernel's word and cannot be forged; tags set with sdk.scope ride every
   call beneath and end with the block.
10. **The built-in calls keep their rules.** Files: the workspace and a plugin's own storage folder
    are free, elsewhere asks, Second Brain's own files never. Network: a new site asks; an error never shows a secret. Commands: what is safe runs, the rest asks;
    a start that sets variables only adds them, and is free only when always allowed. Settings: your own
    are free, another's ask, the kernel's protected ones never; a secret is read only by the plugin that
    declared it; a value read always fits its declaration. Scripts: judged call by call. Timers and threads: your own
    methods only; a thread keeps the chain of the call that started it (one started in on_load or
    on_install is the plugin's own work, as a tick is). Terminal: only its holder.
11. **Dialogs reach every answerer, and the first answer wins**; they wait until answered and are
    cancelled when the app stops. An answer asked with `sdk.dialog.answer` goes only into the call
    that holds it, and its writeOnly parts never come back in that call's result; that one question is also
    the call's approval.
12. **Errors have one list.** Every code the kernel raises is in docs/SDK.md, "Error codes", and comes
    as the class and with the retryable the table gives it: `Denied` when a call may not happen,
    `Failed` when it could not be done.
13. **Observers only watch.** An @observe method hears calls and the kernel's events after the fact:
    what it answers is ignored and its failure never fails the call; it hears in order; nobody hears
    what their own observing caused; secrets are never observed, logged, or shown in an error or an approval question.

## The bundled plugins

Each plugin's tests show its main paths work end to end on a real kernel: a conversation's DAG and
legality rules, the tools, the console and its commands, the backends against a fake server, install
hooks. No test runs a model turn: the offline mock model was removed on 2026-11-26, so the agent's
turn, subagents, compaction and the front ends' turns are checked by hand in a chat front end. They are fewer and broader than the kernel's, and are
expected to change with the plugins.
