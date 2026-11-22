# Fixed limits

Every fixed number in Second Brain that a person might wonder about, and where
it lives. None of these is a setting: change one by editing the constant named
here. (Settings are only for what a person is likely to change; see the list
at the end.)

## Plugins and calls

| limit | value | where |
|---|---|---|
| one call into a plugin | 300 s, unless the plugin sets `timeout` (up to 3600 s) | `CALL_TIMEOUT`, floor/dispatch.py; `MAX_TIMEOUT`, secondbrain/plugin.py |
| a plugin's `on_load` | 60 s | `LOAD_TIMEOUT`, floor/boxes.py |
| a box starting up (import and answer "ready") | 60 s | `START_TIMEOUT`, floor/boxes.py |
| stopping: calls in flight, then `on_unload`, then exit | 5 s each | `STOP_GRACE`, floor/boxes.py |
| memory for a plugin in its own process | 4096 MB, unless it sets `memory_mb` (64 to 16384) | `MEMORY_MB`, floor/boxes.py; `MAX_MEMORY_MB`, secondbrain/plugin.py |
| requests one process may have waiting at once | 64 | `MAX_REQUESTS`, floor/boxes.py |
| calls one plugin may be running at once | 128; more get `busy` | `MAX_CALLS`, floor/boxes.py |
| stack reserved per call thread in a process box | 2 MB | `THREAD_STACK`, secondbrain/box.py |
| plugins calling plugins, deepest | 8 | `MAX_DEPTH`, floor/policy.py |
| one message between a box and the floor | 16 MB | `MAX_MESSAGE`, secondbrain/wire.py |
| a script run | 60 s and 4096 MB by default; the script's own `timeout` (at most 3600 s) and `memory_mb` (64 to 16384) | `read_script`, secondbrain/manifest.py |
| background scripts | 16 running per caller (more: `busy`); 64 finished results kept until collected | `MAX_RUNNING`, `KEEP`, floor/syscalls/scripts.py |
| a plugin's approval mode judging one question | 30 s, then the person is asked | `JUDGE_TIMEOUT`, floor/dispatch.py |
| a plugin's @policy judging one request | 10 s; one that overruns in a process box stops its plugin and the call fails (`unavailable`); in the app's own box the person is asked instead | `POLICY_TIMEOUT`, floor/dispatch.py |
| items a stream sends per read | 64 | `Handles.next`, floor/handles.py |

## Dialogs

| limit | value | where |
|---|---|---|
| waiting for an answer | 300 s, then "no answer" | `DIALOG_TIMEOUT`, floor/dialogs.py |
| a text answer | 100,000 characters | `MAX_TEXT`, floor/dialogs.py |
| a @dialog plugin still inside its dialog method | 300 s + 10 s, then a process box is stopped (an inline one is abandoned) | `DIALOG_GRACE`, floor/dialogs.py |
| a @dialog plugin hearing a cancel | 10 s | `CANCEL_TIMEOUT`, floor/dialogs.py |
| `sdk.dialog.ask`: title / body / options | 200 characters / 10,000 characters / 50 | floor/syscalls/dialog.py |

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
| connecting, and each read | 30 s | `TIMEOUT`, floor/syscalls/net.py |
| a text body | 10 MB, then cut | `MAX_BODY`, floor/syscalls/net.py |
| redirects a download follows (same host) | 5 | `MAX_HOPS`, floor/syscalls/net.py |
| a download (`to_file`) | 200 MB — the one limit that is a setting, `floor.max_download_mb` | floor/syscalls/config.py |

## Commands (`sdk.proc`)

| limit | value | where |
|---|---|---|
| `proc.run` | 120 s by default, at most 600 s | `MAX_TIMEOUT`, floor/syscalls/proc.py |
| output kept from `proc.run` | the last 1 MB of each stream | `OUTPUT_CAP`, floor/syscalls/proc.py |
| finished processes remembered | 64 | `KEEP`, floor/syscalls/proc.py |
| between stop and kill | 3 s | `GRACE`, floor/syscalls/proc.py |

## The floor itself

| limit | value | where |
|---|---|---|
| the watcher looks at the plugin folders | every 1 s; compares file hashes every 30th look | `INTERVAL`, `RESYNC`, floor/watcher.py |
| the log file | 5 MB, 3 old copies kept | `MAX_BYTES`, `BACKUPS`, floor/log.py |

## The settings, for comparison

Seven, all the floor's own, kept in settings.json: `floor.workspace`,
`floor.approval_mode` (and `floor.approval_mode_from`, the floor's note of
the plugin it was chosen from), `floor.max_download_mb`, the standing
grants `floor.standing` (one table: folders for fs, sites for net,
commands for proc, libraries for code, and whatever a plugin's own policy
offered), and the two per-plugin tables `floor.always_allow` and
`floor.always_deny`. The grants and tables are written only by the
person's "always" answers; the approval mode changes only through
`approvals.set_mode`.
