# Fixed limits

Every fixed number in Second Brain that a person might wonder about, and where
it lives. None of these is a setting: change one by editing the constant named
here. (Settings are only for what a person is likely to change; see the list
at the end.)

## Plugins and calls

| limit | value | where |
|---|---|---|
| one call into a plugin | 300 s, unless the plugin sets `timeout` (up to 3600 s) | `CALL_TIMEOUT`, floor/dispatch.py; `MAX_TIMEOUT`, secondbrain/plugin.py |
| a plugin's `on_load` | 60 s, or the plugin's own `timeout` when that is longer, up to 10 minutes | `LOAD_TIMEOUT`, `LOAD_TIMEOUT_MAX`, floor/boxes.py |
| a box starting up (import and answer "ready") | 60 s | `START_TIMEOUT`, floor/boxes.py |
| stopping: calls in flight, then `on_unload`, then exit | 5 s each | `STOP_GRACE`, floor/boxes.py |
| memory for a plugin in its own process | 4096 MB, unless it sets `memory_mb` (64 to 16384); applied on Linux only (macOS and Windows ignore it) | `MEMORY_MB`, floor/boxes.py; `MAX_MEMORY_MB`, secondbrain/plugin.py |
| requests one process may have waiting at once | 64 | `MAX_REQUESTS`, floor/boxes.py |
| calls one plugin may be running at once | 128; more get `busy` | `MAX_CALLS`, floor/boxes.py |
| stack reserved per call thread in a process box | 2 MB | `THREAD_STACK`, secondbrain/box.py |
| what a script printed, handed back with its value | the last 1 MB (characters) | `PRINTED_CAP`, secondbrain/box.py |
| what a script had printed when it failed, added to the error | the last 2,000 characters | `PRINTED_TAIL`, secondbrain/box.py |
| plugins calling plugins, deepest | 8 | `MAX_DEPTH`, floor/policy.py |
| tags on a chain (`sdk.scope`) | 16 tags, 1024 bytes as JSON | `MAX_TAGS`, `MAX_TAG_BYTES`, secondbrain/sdk.py |
| one message between a box and the floor | 16 MB | `MAX_MESSAGE`, secondbrain/wire.py |
| a script run | 60 s and 4096 MB by default; the script's own `timeout` (at most 3600 s) and `memory_mb` (64 to 16384) | `read_script`, secondbrain/manifest.py |
| a plugin's approval mode judging one question | 30 s, then the person is asked | `JUDGE_TIMEOUT`, floor/dispatch.py |
| a wildcard in a command, followed to see whether it names one of Second Brain's own files | the first 2,000 files it matches | `MAX_GLOB`, floor/rules.py |
| a plugin's @policy judging one request | 10 s; one that overruns in a process box stops its plugin and the call fails (`unavailable`); in the app's own box the person is asked instead | `POLICY_TIMEOUT`, floor/dispatch.py |
| items a stream sends per read | 1: a read runs the provider's generator to its next `yield` | `Owned.next`, secondbrain/box.py |
| one read of a stream | no limit: it waits as long as the stream is quiet (closing one has the provider's call limit; `net.http` keeps its own) | `Handles.next`, floor/handles.py |

## Dialogs

| limit | value | where |
|---|---|---|
| waiting for an answer | no limit: a dialog waits until it is answered, or the floor stops (then "no answer"); a front end that wants a limit imposes it itself | floor/dialogs.py |
| a text answer | 100,000 characters | `MAX_TEXT`, floor/dialogs.py |
| a waiting dialog noticing that the floor is stopping, or that a dialog plugin went away | within 0.5 s | `POLL`, floor/dialogs.py |
| a dialog plugin hearing a cancel | 10 s | `CANCEL_TIMEOUT`, floor/dialogs.py |
| `sdk.dialog.ask`: title / body / options | 200 characters / 10,000 characters / 50 | floor/syscalls/dialog.py |
| a plugin with a "repl" member to be running after start, before the app runs headless | 5 s | `REPL_WAIT`, main.py |

## Files (`sdk.fs`)

| limit | value | where |
|---|---|---|
| one text read | 10 MB | `MAX_READ`, floor/syscalls/fs.py |
| one binary read | about 11 MB (must fit one message) | `MAX_READ_BYTES`, floor/syscalls/fs.py |
| a file `search` looks inside | 2 MB; bigger files are skipped | `MAX_SEARCH_FILE`, floor/syscalls/fs.py |
| entries one walk may visit | 20,000 | `MAX_SCAN`, floor/syscalls/fs.py |
| search hits | 500 | `MAX_HITS`, floor/syscalls/fs.py |
| `list` / `search` default `limit` | 1000 / 100 | floor/syscalls/fs.py |

## Network (`sdk.net`)

| limit | value | where |
|---|---|---|
| connecting, and each read | 30 s, unless the call says `timeout=` (at most 600 s) | `TIMEOUT`, `MAX_TIMEOUT`, floor/syscalls/net.py |
| a text body | 10 MB, then cut; a streamed body (`stream=True`) ends with `too_large` there | `MAX_BODY`, floor/syscalls/net.py |
| one line of a streamed reply | 1 MB | `MAX_LINE`, floor/syscalls/net.py |
| redirects a download follows (same host) | 5 | `MAX_HOPS`, floor/syscalls/net.py |
| a download (`to_file`) | 200 MB — the one limit that is a setting, `floor.max_download_mb` | floor/syscalls/config.py |

## Timers (`sdk.timers`)

| limit | value | where |
|---|---|---|
| a timer's period | 1 s to 86400 s (a day) | `MIN_SECONDS`, `MAX_SECONDS`, floor/syscalls/timers.py |
| timers one plugin may have at once | 32 | `MAX_TIMERS`, floor/syscalls/timers.py |
| one tick | the plugin's call limit (300 s, or its `timeout`) | `call_limit`, floor/handles.py |

## Threads (`sdk.threading`)

| limit | value | where |
|---|---|---|
| threads one plugin may have running at once | 32; then `too_many` | `MAX_THREADS`, floor/syscalls/threads.py |
| finished threads kept until joined | 256 per plugin; then the oldest is forgotten | `MAX_KEPT`, floor/syscalls/threads.py |
| one thread | no limit of its own: a joined thread is inside its joiner's call | floor/syscalls/threads.py |

## Commands (`sdk.proc`)

| limit | value | where |
|---|---|---|
| `proc.run` | 120 s by default, at most 600 s | `MAX_TIMEOUT`, floor/syscalls/proc.py |
| output kept from `proc.run` | the last 1 MB of each stream | `OUTPUT_CAP`, floor/syscalls/proc.py |
| finished processes remembered | 64 | `KEEP`, floor/syscalls/proc.py |
| between stop and kill | 3 s | `GRACE`, floor/syscalls/proc.py |

On Windows, `proc.stop` and shutdown end a command's tree only while the command itself is still running: the grandchildren of one that has already finished may outlive it.

## The floor itself

| limit | value | where |
|---|---|---|
| the watcher looks at the plugin folders | every 1 s; compares file hashes every 30th look | `INTERVAL`, `RESYNC`, floor/watcher.py |
| the log file | 5 MB, 3 old copies kept | `MAX_BYTES`, `BACKUPS`, floor/log.py |

## The settings, for comparison

Five, all the floor's own, kept in settings.json: `floor.workspace`,
`floor.approval_mode` (and `floor.approval_mode_from`, the floor's note of
the plugin it was chosen from), `floor.max_download_mb`, and the standing
answers `floor.standing` — one table keyed by capability method
(`proc.run`, `fs.write`, `notes.delete`; `code` for libraries), each with an
allow and a deny list of grants or `"*"` for the whole method. The standing
answers are written only by the person's "always" answers; the approval
mode changes only through `approvals.set_mode`.
