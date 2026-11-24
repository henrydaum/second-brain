# Fixed limits

Every fixed number in Second Brain that a person might wonder about, and where
it lives. None of these is a setting: change one by editing the constant named
here. (Settings are only for what a person is likely to change; see the list
at the end.)

## Plugins and calls

| limit | value | where |
|---|---|---|
| one call into a plugin | 300 s, unless the plugin sets `timeout` (up to 3600 s) | `CALL_TIMEOUT`, kernel/dispatch.py; `MAX_TIMEOUT`, kernel/plugin.py |
| a plugin's `on_load` | 60 s, or the plugin's own `timeout` when that is longer, up to 10 minutes | `LOAD_TIMEOUT`, `LOAD_TIMEOUT_MAX`, kernel/boxes.py |
| a box starting up (import and answer "ready") | 60 s | `START_TIMEOUT`, kernel/boxes.py |
| stopping: calls in flight, then `on_unload`, then exit | 5 s each | `STOP_GRACE`, kernel/boxes.py |
| memory for a plugin in its own process | 4096 MB, unless it sets `memory_mb` (64 to 16384); applied on Linux only (macOS and Windows ignore it) | `MEMORY_MB`, kernel/boxes.py; `MAX_MEMORY_MB`, kernel/plugin.py |
| requests one process may have waiting at once | 64 | `MAX_REQUESTS`, kernel/boxes.py |
| calls one plugin may be running at once | 128; more get `busy` | `MAX_CALLS`, kernel/boxes.py |
| stack reserved per call thread in a process box | 2 MB | `THREAD_STACK`, kernel/sandbox.py |
| what a script printed, handed back with its value | the last 1 MB (characters) | `PRINTED_CAP`, kernel/sandbox.py |
| what a script had printed when it failed, added to the error | the last 2,000 characters | `PRINTED_TAIL`, kernel/sandbox.py |
| plugins calling plugins, deepest | 8 | `MAX_DEPTH`, kernel/security.py |
| tags on a chain (`sdk.scope`) | 16 tags, 1024 bytes as JSON | `MAX_TAGS`, `MAX_TAG_BYTES`, kernel/sdk.py |
| one message between a box and the kernel | 16 MB | `MAX_MESSAGE`, kernel/wire.py |
| a script run | 60 s and 4096 MB by default; the script's own `timeout` (at most 3600 s) and `memory_mb` (64 to 16384) | `read_script`, kernel/manifest.py |
| a plugin's approval mode judging one question | 30 s, then the person is asked | `JUDGE_TIMEOUT`, kernel/dispatch.py |
| a wildcard in a command, followed to see whether it names one of Second Brain's own files | the first 2,000 files it matches | `MAX_GLOB`, kernel/rules.py |
| a plugin's @policy judging one request | 10 s; one that overruns in a process box stops its plugin and the call fails (`unavailable`); in the app's own box the person is asked instead | `POLICY_TIMEOUT`, kernel/dispatch.py |
| items a stream sends per read | 1: a read runs the provider's generator to its next `yield` | `Owned.next`, kernel/sandbox.py |
| one read of a stream | no limit: it waits as long as the stream is quiet (closing one has the provider's call limit; `net.http` keeps its own) | `Handles.next`, kernel/handles.py |

## Dialogs

| limit | value | where |
|---|---|---|
| waiting for an answer | no limit: a dialog waits until it is answered, or the kernel stops (then "no answer"); a front end that wants a limit imposes it itself | kernel/dialogs.py |
| a text answer | 100,000 characters | `MAX_TEXT`, kernel/dialogs.py |
| a waiting dialog noticing that the kernel is stopping, or that a dialog plugin went away | within 0.5 s | `POLL`, kernel/dialogs.py |
| a dialog plugin hearing a cancel | 10 s | `CANCEL_TIMEOUT`, kernel/dialogs.py |
| `sdk.dialog.ask`: title / body / options | 200 characters / 10,000 characters / 50 | kernel/syscalls/dialog.py |
| a plugin with a "repl" member to be running after start, before the app runs headless | 5 s | `REPL_WAIT`, main.py |

## Files (`sdk.fs`)

| limit | value | where |
|---|---|---|
| one text read | 10 MB | `MAX_READ`, kernel/syscalls/fs.py |
| one binary read | about 11 MB (must fit one message) | `MAX_READ_BYTES`, kernel/syscalls/fs.py |
| a file `search` looks inside | 2 MB; bigger files are skipped | `MAX_SEARCH_FILE`, kernel/syscalls/fs.py |
| entries one walk may visit | 20,000 | `MAX_SCAN`, kernel/syscalls/fs.py |
| search hits | 500 | `MAX_HITS`, kernel/syscalls/fs.py |
| `list` / `search` default `limit` | 1000 / 100 | kernel/syscalls/fs.py |

## Network (`sdk.net`)

| limit | value | where |
|---|---|---|
| connecting, and each read | 30 s, unless the call says `timeout=` (at most 600 s) | `TIMEOUT`, `MAX_TIMEOUT`, kernel/syscalls/net.py |
| a text body | 10 MB, then cut; a streamed body (`stream=True`) ends with `too_large` there | `MAX_BODY`, kernel/syscalls/net.py |
| one line of a streamed reply | 1 MB | `MAX_LINE`, kernel/syscalls/net.py |
| redirects a download follows (same host) | 5 | `MAX_HOPS`, kernel/syscalls/net.py |
| a download (`to_file`) | 200 MB — the one limit that is a setting, `kernel.max_download_mb` | kernel/syscalls/config.py |

## Timers (`sdk.timers`)

| limit | value | where |
|---|---|---|
| a timer's period | 1 s to 86400 s (a day) | `MIN_SECONDS`, `MAX_SECONDS`, kernel/syscalls/timers.py |
| timers one plugin may have at once | 32 | `MAX_TIMERS`, kernel/syscalls/timers.py |
| one tick | the plugin's call limit (300 s, or its `timeout`) | `call_limit`, kernel/handles.py |

## Threads (`sdk.threading`)

| limit | value | where |
|---|---|---|
| threads one plugin may have running at once | 32; then `too_many` | `MAX_THREADS`, kernel/syscalls/threads.py |
| finished threads kept until joined | 256 per plugin; then the oldest is forgotten | `MAX_KEPT`, kernel/syscalls/threads.py |
| one thread | no limit of its own: a joined thread is inside its joiner's call | kernel/syscalls/threads.py |

## Commands (`sdk.proc`)

| limit | value | where |
|---|---|---|
| `proc.run` | 120 s by default, at most 600 s | `MAX_TIMEOUT`, kernel/syscalls/proc.py |
| output kept from `proc.run` | the last 1 MB of each stream | `OUTPUT_CAP`, kernel/syscalls/proc.py |
| finished processes remembered | 64 | `KEEP`, kernel/syscalls/proc.py |
| between stop and kill | 3 s | `GRACE`, kernel/syscalls/proc.py |

On Windows, `proc.stop` and shutdown end a command's tree only while the command itself is still running: the grandchildren of one that has already finished may outlive it.

## The kernel itself

| limit | value | where |
|---|---|---|
| the watcher looks at the plugin folders | every 1 s; compares file hashes every 30th look | `INTERVAL`, `RESYNC`, kernel/watcher.py |
| the log file | 5 MB, 3 old copies kept | `MAX_BYTES`, `BACKUPS`, kernel/log.py |

## The settings, for comparison

Five, all the kernel's own, kept in settings.json: `kernel.workspace`,
`kernel.approval_mode` (and `kernel.approval_mode_from`, the kernel's note of
the plugin it was chosen from), `kernel.max_download_mb`, and the standing
answers `kernel.standing` — one table keyed by capability method
(`proc.run`, `fs.write`, `notes.delete`; `code` for libraries), each with an
allow and a deny list of grants or `"*"` for the whole method. The standing
answers are written only by the person's "always" answers; the approval
mode changes only through `approvals.set_mode`.
