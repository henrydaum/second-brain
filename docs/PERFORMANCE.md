*Status, 2026-11-21 (after this report): the bug in §3 is fixed. The floor
refuses a box's 129th simultaneous call as `busy` (MAX_CALLS, floor/boxes.py).
The child answers `busy` when it can't start a thread, instead of dying. Each
call thread reserves 2 MB of stack, and the child runs with
MALLOC_ARENA_MAX=2. A 256 MB plugin went from 4 simultaneous calls to 82. The
other suggestions in §6 are not done. The measuring scripts are kept in
~/research/perf-2026-11-21/; the /tmp paths below point to where they ran.
Since 2026-11-22: streams no longer wait for a batch of 64. The provider's
generator runs on a thread of its own into a queue of 256, and each read
takes what is ready once one item is (secondbrain/box.py, `Owned`). The
dialog timeout is gone (a dialog waits until answered), `on_load` gets the
plugin's own `timeout` when that is over 60 s, and `net.http` takes
`timeout=` (at most 600 s). The numbers below predate these.*

# Second Brain kernel: speed and concurrency (measured 2026-11-21)

Machine: 4 CPUs, Python 3.12.3 (repo venv), repo at d1b6764 plus the uncommitted working tree as it stood at 17:05.
Everything ran against a scratch data folder (paths.relocate to /tmp/perf/sbperf-*). Scripts: /tmp/perf/*.py, raw output: /tmp/perf/*.out, *.jsonl.
The VM is noisy: repeat runs differ by up to ~30%, so read numbers as orders of magnitude. A first run overlapped the full test suite; it was thrown away and everything was run again.

## 1. Short answers to Henry's questions

* **"Plugins can only handle one request at a time?"** No. Both sides start **one new thread per call**: the box runs each incoming call on its own thread (secondbrain/box.py:232), and the floor handles each of the box's own SDK requests on its own thread (floor/boxes.py:270). Calls carry ids (secondbrain/wire.py), so answers can come back in any order.
* **Is there a queue?** Not on the call path. Two calls to the same plugin at once run **in parallel**, each on its own thread in the plugin's process. No lock is held across a call, and the dispatcher's lock (floor/dispatch.py:58) is not taken on the dispatch path. The only waits are:
  - the per-box write lock around writing one message to the pipe (floor/boxes.py:248, secondbrain/box.py:183)
  - Python's GIL: one per box process, plus one for the floor and all inline plugins together
  - the dialog lock: one question to the person at a time, for the whole floor (floor/dialogs.py:110,136). This is on purpose.
  - the lifecycle worker: loads, unloads and reloads run one after another on one thread (floor/lifecycle.py:50,117-144). Calls do not go through it.
* **Measured:** 64 callers each calling sleep(50 ms) on ONE process plugin gave 1,106 calls/s. That is 57× one caller (19.5/s); each call still took 51 ms.
* **Where it does NOT run in parallel:** CPU-bound Python in one plugin. One process = one GIL, so one plugin uses at most about 1 core. Inline plugins all share the floor's single GIL.
* **Bounds:**
  - MAX_REQUESTS = 64 (floor/boxes.py:55,192,269-273) caps requests a box has *waiting on the floor* (SDK calls going out). Request 65 is refused at once with `busy`, not queued. Measured: 100 concurrent nested calls gave 64 OK and 36 `busy`.
  - **Nothing bounds calls INTO a box.** See the bug in §3.
  - Other limits: MAX_DEPTH 8 plugins deep; MAX_MESSAGE 16 MiB per message; Handles.LIMIT 1000 per owner; timeouts CALL_TIMEOUT 300 s, LOAD 60 s (since: or the plugin's own timeout), JUDGE 30 s, DIALOG 300 s (since: none).

## 2. The path of one call (file:line)

**floor → process box → back**
1. `Dispatcher.dispatch` (floor/dispatch.py:161): checks MAX_DEPTH and looks up the provider (`providers.get`, no lock). If a plugin is in the chain, a policy check runs (:182-184). Then `box.call` (:185).
2. `Box.call` (floor/boxes.py:90):
   - `handles.localize` walks the args (:100)
   - `_idle` Condition: busy += 1 (:101)
   - `ProcessBox._call` (:221): new id, a `_Call` in `self.calls`, `_send` = `wire.pack` (encode + json.dumps) under `write_lock` (:246-254)
   - then the caller's thread waits in `while not state.done.wait(0.05)` (:227). This is a 50 ms poll that only checks the timeout; `Event.wait` returns as soon as the answer is set, so it adds **no latency**.
3. Child reader thread (secondbrain/box.py:226-239): `wire.read` → **starts a new Thread per call** (:232) → `serve` (:247) → `invoke` (:117): resolve handles, `inspect.signature().bind`, call the method, export handles.
4. The child answers: `wire.pack(answer)` as a check (:252), then `send` packs **again** (:181-186). The same double pack happens on the floor side for request results (floor/boxes.py:296 and :307→247).
5. Floor reader thread (floor/boxes.py:256): one per box. `wire.read` → `state.done.set()` (:263-267). The caller wakes, and `handles.export` walks the result (:109).

**Plugin → syscall (e.g. sdk.log.info, sdk.fs.read)**
1. Child `transport` (secondbrain/box.py:191): a `request` message, then the plugin's thread blocks on an Event (:200).
2. Floor reader: `requests.acquire(blocking=False)` (MAX_REQUESTS), then **a new thread** running `_serve` (floor/boxes.py:269-270).
3. `_serve` → `dispatch` → `_named` (inspect.signature) → rule → `policy.check` → the syscall → double `wire.pack` → `_send`.

**Nested plugin → plugin:** the same as the syscall path until `dispatch` finds a provider box, then the whole floor→box path above. Chains and clocks are carried along.

**Inline box:** `InlineBox._call` (floor/boxes.py:389-406) calls the method directly in the caller's thread. args and result go through `wire.roundtrip` (json dumps+loads) so values look the same as across a pipe (:395).

## 3. Bug found: too many concurrent calls kill a process box

- The child applies RLIMIT_AS = MEMORY_MB = 4096 MB (floor/boxes.py:54, secondbrain/box.py:265-277).
- Each call thread reserves about 8 MB of virtual memory (stack). With glibc's malloc arenas the process starts near 2.1 GB.
- Measured peak VmSize: 32 calls → 2,265 MB; 128 → 3,035 MB; 240 → 3,935 MB; 260 → 4,095 MB (all OK).
- **300 concurrent calls (sleep 1 s) into one box:** the child's *main read loop* raises `RuntimeError: can't start new thread` (secondbrain/box.py:232, not caught). The box exits, and **all 300 calls fail with box_exited, including the ones already running.** (script: /tmp/perf/threadcap.py)
- A plugin whose manifest sets a smaller memory_mb would hit this sooner. We infer this from the arithmetic and did not measure it.

Reaching this needs hundreds of simultaneous callers, e.g. a front end or agent fanning out, or a plugin with a thread pool calling another plugin. But the result, losing the whole box and every call in flight, is worse than refusing the extra calls.

## 4. Measurements

### Latency, one caller (median / p95, 2000 runs) — /tmp/perf/latency.py, lat.out
| what | median | p95 |
|---|---|---|
| trivial method, process box | 0.43–0.46 ms | 0.69–0.78 ms |
| trivial method, inline box | 0.048 ms | 0.09 ms |
| process method making 1 syscall (log.info) | 1.20 ms | 2.04 ms |
| process method making 1 syscall (fs.read, small file) | 1.85 ms | 3.6 ms |
| inline method + log.info / fs.read | 0.19 / 0.37 ms | 0.33 / 0.60 ms |
| nested process → process | 1.57 ms | 2.42 ms |
| nested process → inline | 1.05 ms | 1.57 ms |
| nested inline → inline | 0.16 ms | 0.24 ms |
| syscall from the floor itself (log.info) | 0.09 ms | 0.16 ms |

**CPU per trivial process call** (/tmp/perf/profile.py): 282 µs in the child and 138 µs in the floor, 429 µs wall. For a call making one log.info: 475 µs child and 583 µs floor.
**Micro costs:**
- starting and joining a thread: **143 µs**, which happens once per call on each side that handles it
- inspect.signature().bind: 14 µs
- wire.pack of a small message: 7 µs

**Start / stop:**
- open_plugin, process: median 72–87 ms, p95 94–117 ms. Of that, bare `python -I` is 17 ms and `import secondbrain.box` about 50–75 ms (mostly stdlib: typing, inspect, dataclasses, importlib.resources). Hash + validator: 1.9 ms.
- open_plugin, inline: 3.5–4.4 ms.
- Stop, process box: 56 ms, of which 50 ms is a fixed `time.sleep(0.05)` (floor/boxes.py:330).
- Lifecycle.start with 10 workspace plugins (process boxes, loaded one after another on the worker): 0.92 s. Reload of one: 0.13 s. Stop of all 10: 0.57 s.

### Throughput vs concurrent callers (calls/s) — /tmp/perf/concurrency.py, conc_*.jsonl
| work | callers | 1 process plugin | spread over 4 process plugins | 1 inline | 4 inline |
|---|---|---|---|---|---|
| trivial | 1 | 2,075 | 1,426 | 20,300 | 11,900 |
| trivial | 4 | 2,466 | 3,575 | 7,000 | 8,500 |
| trivial | 16 | 2,312 | 3,678 | 5,150 | 17,500 |
| trivial | 64 | 2,350 | 3,111 | 5,420 | 14,500 |
| sleep 50 ms | 1 | 19.5 | 19.5 | 19.8 | 19.8 |
| sleep 50 ms | 4 | 78 | 78 | 79 | 79 |
| sleep 50 ms | 16 | 304 | 308 | 314 | 313 |
| sleep 50 ms | 64 | 1,106 | 1,126 | 1,194 | 1,187 |
| CPU ~12–20 ms | 1 | 53 | 47 | 56 | 51 |
| CPU | 4 | 78 | **160** | 34 | 44 |
| CPU | 16 | 68 | 150 | 38 | 34 |
| CPU | 64 | 54 | 143 | 40 | 36 |

How to read it:
- **I/O-like waits scale almost perfectly** in every kind of box: 64 callers ≈ 57× one caller.
- **Trivial calls:** one process box tops out at about 2.3k calls/s. That is the child's CPU: 282 µs/call, about half of it starting the per-call thread. Four boxes reach about 3.6k/s; after that the floor's own GIL is the limit (138 µs of floor CPU per call).
- **CPU-bound work, one plugin: no parallelism.** Calls/s stays flat at about 1 core. Each call just waits longer: median 19.6 ms with 1 caller, 1.17 s with 64.
- **CPU-bound work over 4 process plugins: about 3× on 4 CPUs** (160/s vs 53/s). Separate processes, separate GILs.
- **Inline CPU-bound work: never parallel, even over 4 plugins** (34–56/s). It shares the floor's GIL.

### Interference through the GIL — /tmp/perf/interfere.py (trivial call to process plugin X, median / p95)
| while… | median | p95 |
|---|---|---|
| nothing else runs | 0.61 ms | 2.3 ms |
| 1 thread runs a CPU-bound **inline** plugin | **6.9 ms** | 19.5 ms |
| 1 thread runs a CPU-bound method in **the same** process plugin X | **10.7 ms** | 19.7 ms |
| 1 thread runs a CPU-bound method in **another** process plugin | 0.46 ms | 2.0 ms |

So one CPU-heavy inline plugin slows **every** call in the app about 10×. A CPU-heavy process plugin slows only itself.

### Payloads (median, one caller) — /tmp/perf/payload.py, pay.out
| payload | process echo (there and back) | process send-only (returns int) | inline echo |
|---|---|---|---|
| str 1 KB | 0.59 ms | 0.45 ms | 0.05 ms |
| str 100 KB | 4.2 ms | 1.9 ms | 0.8 ms |
| str 5 MB | 179 ms | 48 ms | 54 ms |
| bytes 1 KB | 0.60 ms | – | 0.07 ms |
| bytes 100 KB | 10.9 ms | – | 4.5 ms |
| bytes 5 MB | **531 ms** | – | 272 ms |
| 20k small dicts (1.1 MB JSON) | **902 ms** | – | – |

- `wire.pack` of 5 MB bytes takes 124 ms: base64 plus the JSON string, 6.7 MB on the wire. Of 5 MB str: 25 ms.
- For the 20k rows (/tmp/perf/rows.py, rows2.py):
  - json.dumps 28 ms and json.loads 21 ms
  - but wire.encode 68 ms, wire.read 82 ms, wire.walk 69 ms, Owned.export 57 ms, Owned.resolve 31 ms
  - one echo makes about 9 pure-Python passes over the value: localize, pack, read, resolve, export, pack (check), pack (send), read, handles.export
  - plain JSON is only about 100 ms of the 900 ms.

### Files read per call — /tmp/perf/reads.py (store.read of settings.json, 4 KB file: 36 µs each)
- Free calls read nothing: user→plugin, plugin→log.info, plugin→fs.read, plugin→plugin (workspace, trusted code): **0 reads per call**.
- rules.write_verdict for fs.write reads once (rules.py:55), even inside the workspace.
- `policy.check` of an Ask reads twice (mode + silenced list, policy.py:241,255): 87 µs for the whole check.
- The validator and hashing run only when a plugin is opened (1.9 ms), not per call.
- **Conclusion: settings reads are not a cost worth fixing.**

### Floor CPU while calls wait
The 50 ms poll in `_call` costs 0.24 CPU-s over 3 s with 64 calls waiting, about 8% of one core; with 1 call waiting, 0.008 s. It does not add latency.

## 5. Other things that serialize
- **Dialog lock:** one question to the person at a time, app-wide. That is correct for one person. Call clocks are paused while a call waits for it (dialogs.py:132-140), so queued questions don't time calls out.
- **Lifecycle worker:** one order at a time. A plugin whose on_load is slow (up to 60 s, or its own timeout since 2026-11-22) holds up every other load, reload and sync behind it. Calls to running plugins are unaffected.
- **Per-box write lock:** sending a 5 MB message holds it while the pipe drains, so other answers from that box wait behind it. One reader thread per box also decodes every message in turn: a large answer delays small ones from the same box by tens of ms.
- **`Box._idle` Condition** (floor/boxes.py:101-108) is taken twice per call. Probably why inline trivial calls drop from 20k/s (1 caller) to 5–7k/s with several callers on ONE plugin but not over 4; this is inferred, not proven.
- **Handles.export** counts the owner's handles with a scan of all entries under the lock for each new handle (handles.py:60). O(handles), fine at today's LIMIT.
- **Not documented for plugin authors:** SDK.md does not say that a plugin's methods may run at the same time on several threads, so shared `self` state needs a lock. Inferred, not tested: two concurrent stream.next calls on one stream would hit Python's "generator already executing".

## 6. Suggestions, ranked (none implemented)

1. **Stop a call flood from killing a box.** The most important, because it is a failure rather than a slowdown.
   - (a) In the child, wrap the per-call `Thread.start()` (secondbrain/box.py:232) and answer `busy` on RuntimeError instead of dying.
   - (b) Cap calls into one box in the floor, e.g. MAX_CALLS = 128 with a non-blocking semaphore in `ProcessBox._call`, refusing with `busy` the way MAX_REQUESTS does.
   - Refuse rather than queue: a queue can deadlock on A→B→A when every slot waits on a nested call.
   - Cost: about 10–15 lines. Risk: low. Gain: a flood of 300 calls costs the extra calls, not the whole plugin.
2. **Keep CPU-heavy code out of inline boxes.** One busy inline plugin made every call 10× slower (0.6 → 6.9 ms).
   - Bundled plugins that compute (parsing, indexing, embeddings) should set `subprocess = True`, which already exists.
   - Cost: one line per plugin. Gain: they get their own core, about 3× with 4 such plugins on 4 CPUs.
3. **Pack each answer once.** Do `data = wire.pack(answer)`, fall back to an error message if that fails, then write `data`, instead of packing to check and packing again (secondbrain/box.py:252 + :182; floor/boxes.py:296 + :247).
   - Gain: one of about 9 passes, e.g. about 124 ms of the 531 ms for a 5 MB bytes echo, about 15% for big results, ~7 µs for small ones.
   - Cost: a few lines. Risk: low.
4. **Fewer passes over big structured values.** Skip the handle walks (localize / export / resolve) when the value holds no handles; wire.decode/encode already visit every node and could report that. Also decode with json's object_hook.
   - Gain, estimated: 30–50% off large list/dict payloads (902 ms for 20k rows).
   - Cost: moderate, in one small module (wire.py + handles). Risk: medium, because handle rules are security-relevant; the tests cover them.
   - Pragmatic alternative: tell plugin authors to pass big data by file path. The docs already say so for more than 16 MB.
5. **Remove the fixed 50 ms sleep when stopping a box** (floor/boxes.py:330). `_died` sleeps 50 ms "to let stderr's last lines arrive". When a box stops, the reader thread runs `_died` at end of stream and `_end` waits for it (join). Joining the stderr-drain thread with a short timeout does the same job without a fixed wait.
   - Gain: stop and reload about 50 ms faster each; stopping 10 plugins 0.57 s → about 0.07 s.
   - Cost: a couple of lines. Risk: low.
6. **Reuse threads instead of one new thread per call** (child :232, floor :270): about 140 µs saved per call on each side, so a trivial process call goes from about 0.43 to about 0.3 ms and one box from about 2.3k to about 3.5k calls/s.
   - Worth it only if many tiny calls per second matter; today's latencies are already under a millisecond.
   - Risk: a bounded pool that *queues* can deadlock on nested A→B→A calls, so it needs care. **Low priority.**
7. **Parallel plugin loading at startup.** Load plugins whose requirements are met together, e.g. one thread per dependency level.
   - Gain: 10 process plugins 0.92 s → about 0.3 s on 4 CPUs (spawn + import is mostly CPU).
   - Cost: the lifecycle's one-worker design is what keeps it simple and race-free. **Only if startup time becomes a complaint.**
8. **Document concurrency for plugin authors** (SDK.md): methods may run at the same time on several threads; guard shared state; don't read one stream from two threads. Cost: a paragraph.
9. **Not worth changing:**
   - settings.json reads: 0 on free calls, at most 2 × 36 µs on asks
   - the 50 ms poll in `_call`: no added latency, about 8% of a core at 64 waiting calls
   - the dialog lock and the lifecycle worker: correct on purpose
   - validator and hashing: at load only
   - Parallel CPU inside one plugin (several processes per plugin, free-threaded Python) is possible but not a pragmatic step now. A plugin that really needs it can use its own worker process (e.g. via sdk.proc), subject to the validator.
