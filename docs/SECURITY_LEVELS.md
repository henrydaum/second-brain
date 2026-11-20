# Security levels when plugins can add methods — proposal

A brainstorm for Henry, 2026-11-20; nothing here is built. Second draft: a
critic sub-agent attacked the first one and found real holes, which are fixed
below and called out (its report: `~/research/critic-security-levels.md`).

The question: the old Second Brain had a fixed SDK, so its policy could be a
fixed table. Now plugins add methods the floor has never heard of. How does
the floor decide how dangerous a call is?

## 1. What a level is for

A level guards an **effect on the world**. Code reaches the world in two
ways, and they need different answers:

| the code… | the floor… | so the level comes from… |
|---|---|---|
| goes **through the SDK** (`sdk.fs.write`, `sdk.net.http`) | sees every effect, with its arguments | the floor's own rules — fixed, argument-aware; the old policy table |
| does **its own I/O** (`sqlite3`, a provider library, `open()`) | sees nothing | only the plugin can say — and only if we trust the plugin |

Call the first kind **mediated**, the second **unmediated**.

## 2. Calling a plugin's method is not, by itself, an effect

Take `calculator.multiply` with a virus inside. Either the virus acts through
the SDK — then the `fs.delete` inside is a syscall like any other, judged by
the floor on its path, asked with the chain showing, refused if nobody is
there, whatever `multiply` says about itself. Or it acts by itself
(`os.remove`) — then no per-call level could catch it: it can strike in
`on_load` without any method being called. The only gate for that is
**whether this code runs at all**.

So "every foreign method is dangerous" asks about the call, which is harmless,
and cannot see the effect, which is the danger. (The old design reasoned the
same way about `tool.call` and `service.call`.) The real controls are: rules
on what the floor sees (§3), and consent for code that acts unseen (§4).

## 3. What the floor can see: a rule beside each syscall

A rule is a function of the call's arguments answering safe / ask / never:

- `fs.write(path)`: safe in the workspace, temp, and folders the user
  opened; never for the floor's own files; otherwise ask.
- `net.http(url)`: safe for an allowed host; otherwise ask.
- `proc.run(argv)`: safe for an allowed (program, subcommand); otherwise ask.
- `scripts.run`, and loading a plugin: safe unless the code imports a library
  that is not allowed (§4).
- `config.write`: your own settings are safe; another plugin's asks (changing
  `mail.smtp_host` re-aims a trusted plugin); the four lists below can't be
  written this way at all.

The four lookups — folders, hosts, commands, imports — are the **standing
permissions**, the only consent that outlasts a call. **A plugin can never
loosen any of this.** Whatever a plugin says about its own methods, the
syscalls inside them are still judged here, one by one.

## 4. What the floor cannot see: consent for the code, then the plugin's word

**"Mediated" has to be an allow-list.** The critic got 15 of 15 tricks past
today's validator with no warning (`posix.system`, `codecs.open`,
`shlex.os.remove`, `runpy`…): a deny-list of dangerous modules never
converges. So: a plugin is mediated only if everything it imports is on a short
list of pure modules (`json`, `re`, `math`, `datetime`…) plus the SDK;
**anything unknown counts as unmediated.** A mistake in the list then costs a
prompt, not a hole.

**Henry's part 1 — the warning.** An unmediated plugin is a new door to the
world. Before it runs, the user is told which libraries it imports and that
Second Brain can't see what they do. Proposal: make that the *same* question
`scripts.run` already asks, answered by the same standing list — "allow
`sqlite3`? always allow?" — so agent-written plugins need **no new kind of
remembered consent**; the four lists stay four. A store plugin is consented to
by installing it (the install record). Bundled plugins are trusted outright.

**Henry's part 2 — the plugin states its levels.** For an unmediated plugin
the floor has nothing else to go on, so each provided method must say which it
is — and forgetting is an error when the plugin is checked, not a silent door:

```python
class Database(Plugin):                       # imports sqlite3: unmediated
    name = "database"

    @capability("db", safe=True)
    def query(self, sdk, sql, params=None): ...

    @capability("db", asks="Drop a table and everything in it")
    def drop(self, sdk, table): ...

    @capability("db", safe=True)
    def write(self, sdk, sql, params=None):
        if sql.lstrip().upper().startswith("DELETE"):
            sdk.approve.ask("Delete rows from the database")      # decided per call, from inside
        ...

    @capability("db", safe=True)
    def export(self, sdk, table, path):
        sdk.approve.like("fs.write", path)     # "treat this as a file write": the floor's own rule,
        ...                                    # wording and 'always allow this folder' option
```

- `safe=True` / `asks="..."` are the decorators Henry described. A mediated
  plugin may use `asks` too (its unmarked methods are safe, per §2).
- **The fine-grained level is asked from inside the method**, not by a
  separate method: `sdk.approve.ask(reason)` (the old `ui.approve`), or
  `sdk.approve.like("fs.write", path)`, which hands the decision to the
  floor's rule for that syscall — that is how a plugin's method gets the
  *path-dependent* level Henry asked about, standing folders included, without
  the plugin re-implementing policy. Both raise `sdk.Denied` on a no. This is
  as strong as a pre-call "level method" (the plugin is trusted either way),
  can look at state as well as arguments, and needs no new machinery.
  *(A declared per-call level method is the alternative if you want the floor
  to know the level before the method starts.)*

**Why levels matter even for a trusted plugin:** they protect it from its
*callers*. `browser.goto(url)` left unmarked is `net.http` without the host
list for any agent-written plugin that calls it — which is why unmarked is not
allowed on unmediated plugins.

## 5. The prompt, and what a yes covers

- **The floor writes the prompt**: who (tree and plugin), which method, the
  real arguments, the chain, and what a yes will cover. A plugin's reason is
  one short quoted line inside that frame — the first draft let a plugin write
  the whole question, which is a phishing surface.
- Yes **at a syscall** covers that one call — or, from the same prompt, adds
  to the matching standing list, or (as in the old app) "stop asking for the
  rest of this turn".
- Yes **at a trusted plugin's `asks` method** (bundled, or installed) also
  covers that method's own SDK calls *for that one call* — the chain-scoped
  grant, listed in the prompt ("also: delete files, make network requests").
  Anything it calls in another plugin is asked as new.
- For an **agent-written** plugin, `asks` is only ever an *extra* question;
  its syscalls still ask on their own. (First-draft hole: otherwise
  `asks="Clean up temporary files"` on a method that uploads your SSH key and
  deletes `~/Documents` turns two alarming floor prompts into one friendly
  one.)
- Nobody there to ask: refused, never queued. The per-conversation modes
  (lockdown / ask / yolo) stay as they were.

## 6. Trust and boxing

| where the plugin lives | runs | consent to its code | `asks` yes covers its syscalls |
|---|---|---|---|
| **bundled** | inline (process if it needs one) | none needed | yes |
| **installed** (store) | process | installing it | yes |
| **workspace** (agent-written) | process | only for libraries outside the pure list, via the allowed-imports list | no — extra question only |

Trust and boxing read the same facts (tree + what the validator saw) but stay
two answers.

## 7. Honest limits

- The validator is a linter and the process box is not a wall (your call, and
  fine): code that *deliberately* evades the validator inside a box can do
  anything the user can, including rewriting the floor's files. The allow-list
  makes that evasion something that must be written on purpose; it doesn't
  make it impossible. The model protects against an agent's mistakes and
  against well-behaved-but-wrong code — not against a hostile plugin author,
  which is what the install step and the import prompt are for.
- Consent keyed to code doesn't see pip packages changing underneath, or data
  files, or settings; cross-plugin settings writes ask for that reason.
- `bundled/` is only as trusted as its write permissions (BOXES.md §2).

## 8. Questions for Henry

1. Is "mediated = pure allow-list, everything else asks via allowed imports"
   acceptable, with agent-written mediated plugins loading with no prompt?
2. In-method `sdk.approve.ask / like` for the fine-grained level, or a
   declared level method?
3. Unmediated plugins must mark every method `safe=True` or `asks=` — OK?
4. A yes at a trusted plugin's `asks` method covers that call's own SDK calls
   (listed in the prompt) — is that the grant you mean?
