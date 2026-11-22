# @policy — a capability's own rule, and standing grants for everyone

*Built 2026-11-22. One change since this plan: standing answers are keyed by
capability **method** ("proc.run", "notes.delete"), with allow and deny lists,
and hold for every plugin — no "cap@plugin" keys and no per-plugin tables
(Henry, 08:38). docs/POLICY.md §4–5 describes what runs.*

2026-11-22, for Henry. Not built. Replaces docs/CHECKS_PLAN.md: the idea is
the same, renamed `@policy` at your suggestion, and mapped out in full,
including the part you asked about last — making argument-level standing
permissions (sites, folders, commands) an ordinary feature of any policy
rather than three special cases.

## Decided with Henry (2026-11-22)

- Calls the person makes directly are not judged, for plugins as for built-ins.
- Standing grants are per capability, per grant, for every plugin (tighten to
  per-plugin later if ever needed).
- A policy gets 10 seconds.
- Two words, one idea, two lifetimes: a plugin's **grants** (in its manifest)
  are the calls its code shows, which the person's approval of that plugin
  covers — they last as long as the code does. **Standing grants** are the
  person's "Always allow …" answers, kept in the settings for ever. In code
  and settings the permanent ones are called `standing` (`floor.standing`,
  `request["standing"]`), never "grants", so the two can't be confused.
- The code question ("may this plugin's code run, with these libraries?") is
  the floor's own policy, judged before a plugin loads and on every call into
  it; it cannot be an `@policy` in the plugin, since the plugin is what is
  being judged. It uses the same standing store under the key `code`.
- No `whole=` attribute. `sdk.ask(title, detail)` offers "Always allow
  '<caller>' using <capability>"; `sdk.ask(..., grant=[...])` offers those
  grants instead; `sdk.ask(..., always=False)` offers no "always" at all
  (what fs, net, proc and dialog do when nothing can stand for the request).
- A policy runs read-only: only the reading built-ins answer it; any write —
  even inside the workspace — any command, request, dialog or call into
  another plugin is refused. What it changes in its own process (its own
  attributes) Python cannot prevent; the docstring asks it not to.

## 0. What "now" is, exactly (one correction first)

Today a call to a **plugin's** method is *not* asked about. The floor only
judges whether the plugin's *code* may run: free if the validator trusts
it, it ships with the app, or its libraries are on your list, and asked
otherwise. Only the **built-ins** (fs, net, proc, config, app, ...) have rules
that ask about individual calls, with the four answers.

So if "no @policy" meant "ask", every call an agent makes to a tool plugin
would put a dialog in front of you. What keeps today's default safe
is this: a plugin's method can touch the world *only* through built-ins,
and each of those is judged. A policy adds judgement on *meaning*
("delete a note", "send an email") on top; leaving it out loses nothing
that is judged today.

Proposed defaults:

| the capability has... | the call is judged by |
|---|---|
| no `@policy` | today's rule: free if the code is trusted (or allowed), otherwise asked — unchanged |
| a `@policy` that works | the policy's answer, then the approval modes and your standing answers, as for a built-in |
| a `@policy` that fails (raises, times out, returns nonsense, its plugin crashed) | **asked**, with the four answers, the dialog saying the policy failed and why — as you asked. Never a silent allow, never a silent refusal |

## 1. The contract

```python
from secondbrain import Plugin, capability, policy

class Notes(Plugin):
    name = "notes"

    @capability("notes")
    def delete(self, sdk, path: str) -> bool:
        """Delete a note."""
        ...

    @policy("notes.delete")
    def delete_policy(self, sdk, request):
        """Drafts go freely; other notes ask, and can be always-allowed folder by
        folder; notes ending in .keep are never deleted."""
        path = request["args"]["path"]
        if path.endswith(".keep"):
            return sdk.never("notes ending in .keep are never deleted")
        folder = path.rsplit("/", 1)[0] if "/" in path else "."
        if folder == "drafts" or folder in request["standing"]:
            return None                                         # free
        return sdk.ask("Delete a note", f"{path} is not a draft", grant=[folder])
```

- **Named by the full method** (`"notes.delete"`), so two capabilities of one
  plugin can't clash (`notes.delete` / `db.delete`). It must name a
  `@capability` method of the same class. One policy per method. Written
  `def name(self, sdk, request)`, not async, no other decorator. It is read
  from the code without running it, like every other declaration.
- **One argument, `request`**, a plain dict, so fields can be added later
  without breaking anyone's policy:
  - `args`: the call's arguments by parameter name (defaults filled in);
  - `caller`: who is asking — `{name, tree, trusted, description, chain}`,
    the same facts an approval mode gets, where `chain` is
    `"user → agent → notes"`;
  - `standing`: what you have already "always allowed" for this capability, as
    the policy itself phrased it (`["drafts", "archive"]`; §3).
- **Three answers**, as plain data: `None` = free; `sdk.ask(title,
  detail="", grant=None)` = needs approval, with `grant` naming what an
  "Always allow" would cover; `sdk.never(reason)` = refused whatever
  anyone says.

## 2. When and how the floor runs it

For a call from plugin X into `notes.delete`, in order:

1. chain depth (as today);
2. may notes' code run? (as today: the code verdict);
3. **the policy**, if there is one: run in notes' own box as
   `policy:notes.delete`, with a 10-second limit, X's clock paused;
4. its answer goes through `Policy.check` exactly like a built-in's rule:
   always-deny for (X, notes), lockdown, always-allow, the approval modes'
   answers, then the dialog with the four answers;
5. the method runs.

**A policy must not change anything**, like `is_legal`. Python can't
enforce that inside the plugin's own process, but the floor enforces it
for everything outside: a policy runs on a read-only chain, on which
only the reading built-ins answer (`fs.read / read_bytes / list / search /
stat / exists`, `config.read`, `paths.get`, `info.*`, `plugins.list /
describe`, `approvals.mode / in_force`, `log.*`). Anything else — a write,
a command, a web request, a dialog, a call into another plugin — is refused
("a policy may only read"). The last also makes recursion impossible.

**Which calls are judged.** Calls made by plugins and scripts, as for
built-ins today. A call *you* make directly from the front end is your own
act and is not judged — the same rule the built-ins follow.

**Seen.** `sdk.info.describe("notes.delete")` shows that a policy exists
and its docstring; `plugins.describe` lists a plugin's policies.

## 3. Standing grants for every capability — the modular part

Today there are four special standing lists — `allowed_hosts`,
`writable_folders`, `allowed_commands`, `allowed_imports` — and each
built-in rule knows its list by name, reads it, decides whether the
request is covered, and otherwise asks, offering the entries an "Always
allow" would add. That is already exactly the shape of a policy. The only
special thing is that the floor knows the four list names. So:

**One store of standing grants, keyed by what they are about.** `floor.standing`:

```json
{
  "fs":           ["/home/me/notes", "/home/me/exports"],
  "net":          ["example.com", "api.github.com"],
  "proc":         ["git push", "make"],
  "code":         ["packaging", "PIL"],
  "notes@notes":  ["archive"]
}
```

- The floor treats entries as opaque strings. **Each policy alone decides
  what its strings mean and whether a request is covered**: fs's policy knows
  a folder covers its subfolders, net's that a site covers its subdomains,
  proc's — the command parser — that every command on a line must be covered.
  Built-ins and plugins use the same contract: `request["standing"]` in,
  `ask(..., grant=[...])` out.
- An "Always allow …" answer adds the offered strings to that key; the
  dialog's label lists them ("Always allow git push, make").
- Keys for a plugin's standing grants include the **plugin that gave their meaning**
  (`notes@notes`): if another plugin later provides "notes", it doesn't
  inherit standing grants phrased by the first — the same lesson as the approval
  mode chosen from one plugin. Built-ins' keys are plain (`fs`, `net`,
  `proc`, `code`).
- Grants are for **everyone**, like today's lists: "Always allow example.com"
  lets any plugin reach it. Per-plugin decisions stay where they are:
  `always_allow` / `always_deny` for (plugin, capability).
- The two kinds of "Always allow" in one dialog stay simple: if the policy
  offered a `grant`, the button offers that ("Always allow deleting in
  archive"); if it didn't, the button offers the whole capability for that
  plugin ("Always allow 'agent' using notes"); `always=False` offers none.
- Moving the built-ins over is mostly renaming. The four rule functions in
  floor/rules.py become policies of the same shape (they keep the command
  parser, the folder and host logic — all of it stays in the floor, because
  they are the floor's capabilities). The four old list settings are read
  once and moved into `floor.standing` on the first start. `config.write`
  refuses `floor.standing` as it refuses the lists today.

This is the modularity you asked for: after it, the floor has **no** special
cases for sites, folders or commands. It has one contract that the
built-ins and any plugin implement the same way. The complex parts (command
parsing) don't move; they just stop being special.

## 4. The dialog, unchanged for you

Still four answers — Allow once, Deny once, Always allow …, Always deny
'<plugin>' using <capability> — for every capability, built-in or plugin.
Questions only you may answer (switching modes, shutting down, moving the
workspace) still offer just once / no.

## 5. What changes where

| file | change |
|---|---|
| secondbrain/plugin.py | `policy("cap.method", whole=True)` decorator; `Plugin.policies()` |
| secondbrain/sdk.py | `sdk.ask(title, detail="", grant=None)`, `sdk.never(reason)` → plain dicts |
| secondbrain/manifest.py | read `@policy`: names a capability method of the class, one per method, signature, not async; `Manifest.policies` |
| secondbrain/box.py | run `policy:cap.method` with the request; check the answer's shape |
| floor/dispatch.py | step 3 above; the read-only chain; the fallback to ask |
| floor/policy.py | `Chain.read_only`; `standing(key)` / `remember(key, entries)` over the one store; `Ask.grant` / `Ask.always` (False = no offer); the dialog labels |
| floor/rules.py | the four list rules read `request["standing"]` for their key instead of a named list |
| floor/syscalls/config.py | one-time move of the four lists into `floor.standing`; protect it |
| floor/syscalls/info.py, plugins.py | show policies |
| docs | SDK.md "Judging your own methods"; POLICY.md §2–5; AGENT_GUIDE; LIMITS (policy time limit) |
| tests | a plugin with a policy: free / ask / never / failing / slow / trying to write; standing grants round trip; not inherited by a new provider; the four old lists migrated; every built-in's behaviour unchanged (the tour's security part is the check) |

About a day of work, the tour included. Built-ins first (pure refactor,
the tour must stay green), then `@policy` for plugins on top.

## 6. Questions for you

Answered (see the top). The remaining open point is only whether to start.
