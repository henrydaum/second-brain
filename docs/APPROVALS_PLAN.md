*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# Custom modes as minimums, and the new approval choices — the plan

2026-11-21, for Henry. **Parts 1 and 2 are built** (docs/POLICY.md §4–6
describes what runs; "silence" is gone). Two differences from the text
below: lockdown is checked before "always allow", and `dialog` is never
allowed whole. Part 3 is not built. Two parts: (1) how custom modes fit the
"only tighten" rule, (2) the four answers on an approval dialog.

## 1. Custom modes can be minimums, with no ranking and no extra dialogs

Today the mode in force is the strictest by rank: lockdown > ask >
everything else. A custom mode like "auto" has no rank, so
`min_approval_mode = "auto"` is refused.

The fix is to stop ranking modes and compare their answers instead. Every
mode answers each question the same three ways:

| mode | its answer to every question |
|---|---|
| lockdown | no |
| ask | ask the person |
| yolo | yes |
| a plugin's mode ("auto") | yes, no or ask — its own choice, question by question |

When several modes apply — your setting, and every plugin in the chain that
declares a minimum — ask each one, and take the strictest *answer*: no beats
ask, and ask beats yes. A request is allowed without asking only if every
mode in force says yes.

What this gives:

- `min_approval_mode` may name any mode, "auto" included, and needs no
  permission. Declaring it can never loosen anything: if you chose ask, "auto"
  can only turn some asks into refusals, never into yeses.
- Leave it blank and the plugin runs under whatever you chose. You chose
  "auto", so the whole chain runs under "auto".
- You chose "auto" and a plugin declares "careful": both are consulted; the
  request goes ahead alone only if both say yes.
- lockdown, ask and yolo behave exactly as today. Ranking is gone.

Cost: each custom mode in force is called once per question (each already
has a 30-second limit), and a "no" stops the round early. The code change is
about 40 lines in floor/policy.py, plus tests.

## 2. The four answers on an approval dialog

The answers you asked for:

| answer | what it does |
|---|---|
| Allow once | this call only |
| Deny once | this call only |
| Always allow … | from now on, this kind of request goes ahead without asking |
| Always deny … | from now on, this kind of request is refused without asking |

"Silence" goes away. What "this kind of request" means is the one real
choice. I suggest the middle ground you described, per capability, with
arguments for the capabilities that reach the outside world:

| the request | "Always allow" covers | "Always deny" covers |
|---|---|---|
| fs (writing outside the workspace) | this folder, for every plugin (today's list) | this plugin's fs requests that need approval |
| net | this site, for every plugin (today's list) | this plugin's net requests that need approval |
| proc | this command, for every plugin (today's list) | this plugin's proc requests that need approval |
| running code the validator can't see into | these libraries (today's list) | — (Deny once only) |
| anything else: config, app, a plugin's capability | this plugin using this capability | this plugin using this capability |

Both "always" answers only touch requests that need approval; anything free
stays free. "This plugin" means the plugin making the request.

Kept in the settings as two new entries beside the four existing lists:

    "floor.always_allow": {"cleaner": ["config"]},
    "floor.always_deny":  {"backup": ["net", "fs"]}

As with today's lists, only your answers write them, and no plugin may.
Where the lists sit: a list entry decides before the modes do, so your
explicit "always" holds in every mode. This is how today's lists already
work.

Why this is enough:

- The number of questions stays small. Only four built-in capabilities ask
  in the normal run of things (fs, net, proc, config), plus running code the
  validator can't see into and a plugin's own `dialog.approve`. Switching
  the mode and shutting down ask only you, every time, with no "always".
  Calling another plugin asks only when its code is untrusted. So a plugin
  faces a handful of questions, once.
- The three capabilities you named are judged by their arguments, so
  allowing one site never allows them all.
- The dialog always shows four buttons. The two "always" labels name exactly
  what they cover, e.g. "Always allow example.com" and "Always deny 'backup'
  using net".

## 3. Choosing a mode for one plugin (later, optional)

"Choose a security level for a plugin, including custom modes" falls out of
part 1. A setting `floor.plugin_modes = {"backup": "lockdown", "agent":
"auto"}` joins the modes in force for that plugin's work, exactly as if the
plugin had declared it, so it can only tighten. It needs a screen to edit it
(a /permissions command); the dialog itself stays at four buttons. The
silenced list becomes `plugin_modes[name] = "lockdown"`.

## Order of work, if agreed

1. Compare answers instead of ranks (part 1); `min_approval_mode` accepts
   any mode name.
2. The four answers (part 2); remove "silence", and fold the silenced list
   into `always_deny`.
3. Later, with /permissions: `floor.plugin_modes`.
