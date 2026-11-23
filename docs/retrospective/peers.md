# Retrospective: the new kernel vs. Cordis and the DeepSeek Harness

Researcher: a sub-agent. Repo read at HEAD a956797 (nothing changed). **[code]** = read in source or verified by running;
**[inferred]** = my conclusion. Cordis paths are under `cordis-main/packages/`, Harness paths under
`deepseek-harness-master/packages/` unless noted. Earlier notes: ~/research/cordis.md, paper.md, dsh-*.md.

## 1. Cordis

### Adopted (and where it came from)
- **Capability ≠ plugin name; require/provide split.** Cordis `inject` / `ctx.provide` (core/src/registry.ts:43-100, reflect.ts:213-249) → our `requires` + `@capability` (FLOOR.md §1-2). Ours is better in one way: `provides` is *read from the code*, Cordis never reads its static `provide` (registry.ts:63-100).
- **Lifecycle states and the one settling rule.** PENDING→LOADING→ACTIVE/FAILED→UNLOADING→DISPOSED, "runs only while every requirement is provided by an ACTIVE plugin", providers load first, dependents unload first, "no longer the one it loaded against" ⇒ restart (LIFECYCLE.md §3) = Cordis fiber.ts:439-539 (epoch string, dependents-first wait).
- **Optional use = try the call.** Our `except sdk.Failed` (unavailable) is Cordis `ctx.get()` (reflect.ts:188-198) — same trade-off the paper names: no reactivity for optional deps (paper.md §5).
- **Edit = unload+load of that one plugin** (LIFECYCLE.md §4) instead of Cordis HMR's 824-line module-graph reconcile (hmr/src/index.ts:512-740). Right call for process boxes.
- **Undo at runtime only** (FLOOR.md §6) — same line Cordis draws (effects undo runtime state, never data).

### Not adopted — should consider
1. **Effects charged to the *caller* (traceable contexts).** Cordis rebinds a service's `ctx` to the consumer (utils.ts:126-230, service.ts:24-33), so `ctx.llm.registerAdapter()` made by plugin B is an effect of **B** and is undone when B unloads (DSH llm/llm/src/index.ts:383-399 uses exactly this). We have **no general mechanism**: a provider is never told a caller stopped. The only thing that exists is handles/streams: when a holder stops, handles it alone held are released and the owner's object gets `.close()` (floor/handles.py:105-124, secondbrain/box.py:88-93) **[code]**. That is enough to build "registration = a handle the registrant holds" — but it is undocumented as an idiom, and `close()` gets no `sdk`. Also: FLOOR.md §6 says "listeners, timers" are undone on unload — there is no listener or timer API in floor/ or secondbrain/ (grep) **[code]**; the doc overstates.
2. **Config schema + live update.** Cordis validates config with a Standard Schema (`Component.Config`, fiber.ts:46-58) and lets a plugin absorb a change without restart via the `internal/update` chain (events.ts:53-77, fiber.ts:557-577). Ours: a setting is `{default, description}` only (manifest.py:195-198); `config.write` type-checks only the **floor's** settings, not plugins' (floor/syscalls/config.py:66-80) **[code]**; and the running plugin's `self.settings` is fixed when the box is created (box.py:120) — no hook, no restart on change **[code]**, so a written setting silently takes effect only at the next load **[inferred]**.
3. **Events with dispatch modes.** Cordis events: emit / parallel / serial / bail / **waterfall** (events.ts:108-161), every listener an effect. We have none ("no async, no callbacks", SDK.md:14). See §3.
4. **Several instances of one component** with different config (one Fiber per `use()`, fiber.ts:124-151; loader entries). We have one instance per plugin name. Low priority: a plugin can hold several clients itself.
5. **Same name, several tenants (`isolate`)** (context.ts:63-67). Relevant to §3 item 2 only.

### Avoid
- Proxy magic for access checks and attribution (reflect.ts:106-135, utils.ts:174-179): clever, hard to read — against Henry's "plain code". Get the same effect from the floor knowing the chain.
- Disposers run **concurrently** (fiber.ts:513) — ordering bugs; keep ours sequential, reverse order.
- `notify` scans all fibers per change (reflect.ts:251-270) — fine at our scale, don't copy blindly.
- No security at all; HMR via Node internals. Already avoided.
- **No versioning of services** (paper §6.6; key names only). Cordis leans on npm peer ranges. Don't inherit the gap.

## 2. DeepSeek Harness

### Adopted
- **Everything is a plugin; the floor keeps plain files, no DB** (dsh-persistence.md §4) → our settings.json/plugins.json (FLOOR.md §7).
- **allow / deny / ask verdicts, fail-closed without an answerer** (core/tools/src/contracts.ts:379, pipeline.ts:453-495) → free/ask/never + lockdown. We went further: standing "always" answers (DSH has one-shot only, user-approval/src/types.ts:32).
- **Call provenance** (`callId/rootCallId/agent/parent`, contracts.ts:~190-200) → our Chain. **Dialogs broadcast to every answerer, first wins** ≈ DSH `approval/request` waterfall of answerers.
- **Stricter modes only tighten** ≈ DSH `tools.guard` "monotonic, no later listener can turn a denial into permission" (core/tools/README).

### Not adopted — should consider
1. **The "seam" pattern: a definition + many registered providers.** DSH classifies every service as core / service / **seam** (docs/capability-seams.md); `ctx.llm` (adapters per provider route), `ctx.subagents` (6 providers), `ctx.tools`, `ctx.sessionPersistence`, `ctx.compaction`, `ctx.spillStore` are all "registry + providers register into it". Our kernel allows **one provider per capability; the second is FAILED** (LIFECYCLE.md §3; "choosing between two" is §7 not done). We already special-cased two seams in the kernel — `@approval_mode` and `@dialog` are many-provider by construction (plugin.py:35-39). See §3.
2. **Tool definitions built for a model.** `defineTool` (core/tools/README "Register a tool"): name, description, parameter schema **with per-parameter descriptions**, output schema + separate `render` for the model, `timeoutMs`, parallel-safety, conditional `when` per step, per-agent `restrict` masks. Ours gives parameters as *annotation source text* + the docstring (manifest.py:548-566, syscalls/info.py:26-36) — no per-parameter text, no JSON Schema, timeout is per plugin not per method.
3. **Cooperative cancellation everywhere** (`exec.signal`, contracts.ts:32-37,112; `agent.cancel()` keeps streamed text). Ours: breaking out of a stream closes it (good, BOXES.md §5); a running call can't be cancelled, inline calls are only abandoned (BOXES.md §4).
4. **Versioned persistent formats with frozen migrations** (session/session-format-v0-to-v1 … v3-to-v4). They needed four on-disk format migrations already.
5. **Per-agent scope** (core/scope): registrations, tool masks and approvals per *agent*, not per plugin. Our `min_approval_mode` is per plugin class (SDK.md "Asking for a stricter mode"), so a sub-agent run inside the agent plugin can't be stricter than its parent **[inferred]**.

### Avoid
- Fragmentation: ~60 package groups, capability-seams.md is 78 KB; READMEs read like legal text. One plugin per *real* seam, not per concern.
- In-memory-only rollback for installs (dsh-persistence.md "Crash mid-install"), no fsync in atomic-write.
- Hooks everywhere as the extension model: waterfalls on every phase make the loop hard to follow (agent-loop README "Turn and step flow"). Keep a few named hook points.

## 3. What bears on the plugin contract NOW (ranked)

1. **A sanctioned way to call a capability chosen at run time.** The validator refuses `sdk.call(name)` unless `name` is a literal — verified: a plugin with `return sdk.call(tool, **args)` gives `ManifestError … sdk.call needs a literal name` (ran manifest.read on /tmp/retro/retro-peers/dyn/loop.py) **[code]**. An agent loop, tool router or REPL must dispatch names the LLM chose. Decide now: e.g. allow computed `sdk.call` but mark the plugin's grants "dynamic" so every such call is judged at run time (never silently covered by load-time consent), or route through a floor syscall. Otherwise the first bundled plugin needs a kernel change.
2. **Many providers for one capability (seams).** LLM backends, tools, sub-agent runners, storage backends all want it. Pick one rule before plugins exist: (a) kernel support — providers named, callers pick or get "all" (the way `@dialog` already works), or (b) a convention: a registry plugin + registration-by-handle (needs item 3). Not (c): a new kernel decorator per extension point — `@approval_mode` and `@dialog` are already two; tools, commands, context sources would be the next three.
3. **Cleanup of what plugin B set up inside plugin A.** Whatever B registers with A (a tool, a listener, a subscription) must vanish when B stops. Either bless "registration returns a handle; the provider's object's `close()` runs when the holder stops" (already works, handles.py:105-124) and give `close` the sdk, or add a floor notice to providers. Fix the FLOOR.md §6 "listeners, timers" claim either way.
4. **Contract and capability versions.** Nothing is versioned: not the plugin contract, not a capability's shape. Henry's 50-plugin rewrite is exactly what a declared contract version prevents (floor can keep loading "contract 1" while "contract 2" exists). Cheap now: one class attribute defaulting to 1; optionally `requires=["db>=1"]` / a version on `@capability`. Cordis/paper: none (paper §6.6); DSH: per-format migrations, compatibility.json.
5. **Method metadata for models.** Fix the per-parameter description convention (e.g. a docstring `Args:` section the manifest parses, or `Annotated[str, "desc"]`), whether a method is model-visible, and per-method timeout — every tool plugin will be written against it.
6. **Events/hooks.** Decide whether the floor offers publish/subscribe (and waterfall-style "may change or veto") or whether it lives in plugins on top of items 2-3. Note: a subscription via a stream blocks on `next` and each batch is held to the provider's per-call timeout (BOXES.md §4) — an idle subscriber would time out unless the provider yields heartbeats **[inferred]**.
7. **Settings schema + change rule.** Add `type`/`choices`/`min`/`max` keys and say what happens on change (restart, or an `on_settings` hook) — today neither type-check nor refresh happens for plugin settings (§1 item 2).
8. **Stream batching.** `next` collects up to 64 items by pulling the generator 64 times before returning (box.py:68-86, sdk.py:95-105) **[code]**: a token stream reaches the caller 64 tokens at a time **[inferred; not timed]**. Return whatever is ready (or after a short wait) before an LLM plugin is built on it.
9. Cancellation into a running call (additive later); several instances per plugin (low).

## 4. For the next stage — what to borrow

- **Conversation = append-only event log + projections** (session-persistence-jsonl: fsync per batch, torn tail truncated, committed events never rewritten; session-projection folds events into current values; fork = copy prefix to seq N). A state machine then becomes a fold over events. **Version the event format from day one** (DSH shipped v0→v4 migrations).
- **Checkpoint barriers, not undo**: write the log before each model request and before a tool body runs; an interrupted tool resumes as "outcome unknown", never auto-retried (session-checkpoint-policy; dsh-undo-and-approvals.md §3).
- **Turn/step loop**: claim inbox → assemble prompt + visible tools → stream → run the whole tool batch (default 10 parallel, "exclusive" tools as barriers; `maxParallelToolCalls`) → append results → repeat (core/agent-loop README). Cancellation keeps text already shown.
- **Tools**: borrow `defineTool`'s fields (above); invalid arguments become an ordinary error result, not a crash; oversized results **spill** to a file with a preview + locator (spill/, `maxInlineTokens`).
- **REPL = DSH "PTC"**: `run_code` executes model-written programs against a generated SDK of the allowed tools, with a total sub-call allowance per program and optional retained state per owner (ptc-runtime, tool-executor-ptc). Second Brain already has the better half (scripts judged call by call); add the per-program allowance and a persistent-REPL owner.
- **Context management**: token meter from the log; compaction as a seam (auto at pressure, `/compact`, tool-result pruner first).
- **Sub-agents**: fresh vs forked-from-history children, continuable, lineage recorded, interrupt/list tools (subagent/). Needs per-agent tool masks and stricter modes (§2 item 5).
- **Database**: DSH keeps SQLite in plugins (storage-domain: declared name, version and record schemas per owner) — keep data keyed by owning plugin so a future "purge data" is possible.
