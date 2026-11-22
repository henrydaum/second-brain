*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# The kernel, reviewed (2026-11-21)

Where things stand after the architecture phase, before bug-hunting. I
re-read every file in floor/ and secondbrain/ for this. 5,900 lines (4,169
without blanks, comments and docstrings); 538 tests; no dependencies beyond
the standard library.

## The eight systems

### 1. Plugin contract — secondbrain/plugin.py, manifest.py (600 lines)

A plugin is a file, or a folder with plugin.py and helpers imported
relatively. It declares name, description, requires, pip and settings as
literals; it marks methods with `@capability("db")`; every method and hook
takes `sdk` as an argument. The manifest reader parses all of this without
running the code, hashes every file, derives provides from the marks and
grants from the `sdk.x.y(...)` calls it finds, and refuses what it cannot
see through (renamed imports, a stored sdk, computed names). Symlinks and
imports outside the folder are refused.

*Rough edges:* `pip` is declared and checked but nothing installs it yet.
`hooks` is recorded but unused.

### 2. Validator — floor/validator.py (660 lines)

An allow-list reader of the code. Pure standard library plus the plugin API
is trusted; os, subprocess, open() and the like are errors that name the SDK
call to use; foreign libraries and stdlib off the list load untrusted. It
follows module chains (shlex.os), closes the corners it found in pure
modules, and checks strings and annotations. It is the largest file and the
one most likely to need tending: the pure list and the impure-names table
are judgement calls, and a false refusal is a plugin that cannot load.

### 3. Sandbox — secondbrain/{wire,loader,box}.py, floor/{boxes,handles}.py (1,270 lines)

A process box is `python -I` talking JSON lines over pipes; an inline box
is the same loader inside the floor, for bundled code only. Both hash-check
every file they load, normalise every value that crosses, hand out handles
for live objects and streams for generators, pause timeouts while the user
is being asked, and die cleanly (a crash steps aside; a runaway call kills
the box). The wall is for containment, not security (Henry's call).

*Rough edges:* the memory ceiling is Linux-only; the environment passed to a
box is a short allow-list; nothing here has run on Windows or macOS.

### 4. Security policy — floor/policy.py, rules.py (400 lines)

Every call is judged fresh: free, ask or never, from the call's arguments,
the chain of callers, the validator's verdict on the code that will run, and
the four standing lists (hosts, writable folders, commands, imports), which
only a user's "always allow" can extend. Plugin methods are judged like
scripts. An "ask" goes to the person; approval modes are being redesigned
(APPROVAL_MODES_PLAN.md). Nobody there means refused, never waiting.

*Found today and fixed:* a plugin could put another plugin's secret handle
(`<secret:mail.secret_password>`) in a net.http request and send it to an
allowed host; `secrets.reveal` refused this, `net.http` did not. Now the
same rule applies to both: a secret is used only by its owner or by a plugin
the owner called.

*Rough edges:* the "always allow" offer is made for any command, including
shells and interpreters (the old app never offered those); there is no way yet to list or revoke the standing lists
except by editing settings.json; `sdk.security.ask(reason)` (a plugin
asking the user itself) is designed, not built.

### 5. SDK — secondbrain/sdk.py and floor/syscalls/ (1,700 lines)

The SDK object is blank: `sdk.cap.method(...)` becomes one call to a
transport, and the floor does the rest. The built-ins: fs (read, write,
list, search, move, delete, temp), net.http (secrets swapped in on the way
out, downloads, no redirects followed), proc (run, start, status, stop; own
process groups; credentials stripped from the environment), scripts.run,
config and secrets, paths.get, plugins (list, describe, validate, load,
unload, reload), log, app (shutdown, restart), info (list, describe).
Errors are `sdk.Failed` with a code, `sdk.Denied` for the policy.

*Rough edges:* fs and the policy each have their own idea of "protected"
(fs: the floor's record files, reads included; rules: the data folder and
the checkout, writes only) — one definition would be better. Several
limits (10 MB reads, 16 MB messages, 1,000 handles, 64 pending requests)
are constants that have never been tuned against real use.

### 6. Watcher — floor/watcher.py (135 lines)

Polls once a second; judges each plugin by itself; reports a plugin once it
looks the same on two looks; names the ones still changing so the lifecycle
leaves them alone; asks for a hash comparison every thirty looks. Standard
library only.

### 7. Registry — floor/registry.py (175 lines)

One record per plugin name: manifest, validator verdict, tree, state, box,
last error, and which provider it loaded against. Answers who provides what
and who depends on whom; computes who is ready, who is stale, and why a
plugin waits. In memory, rebuilt from the folders at every start.

*Rough edges:* nothing is persisted, so "unloaded on request" is forgotten
at restart; the install record (plugins.json) is mentioned in store.py but
does not exist.

### 8. Lifecycle — floor/lifecycle.py, run.py, main.py (420 lines)

One worker thread, a queue of orders, the Cordis states, one settle rule:
a plugin runs only while everything it requires is provided by an ACTIVE
plugin; providers first, dependents first. Edits reload; deletions dispose;
crashes fail the plugin and park its dependents; shutdown unloads
everything dependents-first. `python main.py` runs it until Ctrl-C or
`kill`.

*Rough edges:* a plugin whose code needs approval stays pending at startup,
since there is no front end to ask; two providers of one capability are
decided by name order; loading runs one plugin at a time.

## What the tests cover, and what they don't

538 tests drive every system through its public surface: the manifest and
validator on written-out plugins, boxes end to end with real subprocesses,
every syscall against a temporary data folder and a local HTTP server, the
policy's verdicts and prompts, the lifecycle with plugins that require each
other, the watcher with real files. What they do not cover: Windows and
macOS; real pip packages; hours of running (leaks, log growth, orphaned
processes); many plugins at once; a hostile plugin author beyond the
validator's tricks.

## Not built, by decision

- Installation: pip packages, consent recorded at install, plugins.json, the
  store. Henry: a separate system, later.
- A front end: the approver that shows a question and takes an answer.
  Until then `main.py` refuses every ask, and the demos supply their own.
- Conversations, the agent loop, LLM backends, tools — plugins, all of them.

## Suggested finishing touches, in order

1. **Unify "protected".** One function saying which paths the floor keeps
   to itself, used by fs, rules and plugins.validate.
2. **Never offer "always allow" for shells, interpreters and package
   managers** (sh, bash, python, pip, npm, sudo, ssh, curl): the old app's
   NEVER_OFFERED list.
3. **Retire the plan documents** (SDK_BUILTINS.md, SYSCALLS_PLAN.md) or mark
   them historical; they still talk about ratings.
4. **Run on macOS and Windows once** — paths, signals, process groups and
   the memory ceiling are the likely breaks.
5. **Build `sdk.security.ask`** when you say so.
6. Then bug-hunting: a soak test (many plugins, many edits, an hour), and a
   second adversarial pass at the validator and the policy.
