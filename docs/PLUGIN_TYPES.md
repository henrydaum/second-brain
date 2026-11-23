# Plugin types — a proposal

**Built 2026-11-22 as "kinds"; SDK.md is the reference.** What follows is the design record, in its original words ("role" below is "kind" in the code).

*Proposal, 2026-11-22, written before the build. Two sub-agents checked a first draft: one built a throwaway version in a scratch copy of the kernel, the other wrote every plugin family of the old app in it. Their findings are folded in. "Ran" means it was run; the rest is design.*

The design below predates the build and is left as written. It uses the word **role** where the code says **kind**; the decision went to "kind".

## The answer to your question

Yes: dialogs and approval modes fit under the same umbrella as tools, LLM backends, parsers and the rest. The throwaway version removed `@dialog` and `@approval_mode` and every special path behind them, and, once the test plugins were rewritten in the new spelling, all the behaviour tests for dialogs and modes still passed (ran). It fits on three conditions, listed under "The floor's two roles".

## The idea

A plugin type is not a new thing beside capabilities. It is a **label on a capability method** that says what the method is for.

    class Weather(Plugin):
        name = "weather"

        @capability("weather", role="tool", label="look up the weather")
        def forecast(self, sdk, city: str, days: int = 3) -> dict:
            """The weather forecast for a city.

            Args:
                city: the city's name, e.g. "Paris"
                days: how many days ahead, 1 to 7
            """

Whoever cares about tools asks the floor for every running method with that role, and calls the one picked at run time:

    tools = sdk.roles.list("tool")
    result = sdk.roles.call("tool", "weather.forecast", {"city": "Paris"})

That is the whole mechanism: **mark, list, call**. Because a member is an ordinary capability method, everything already built applies unchanged: its address, its `@policy`, its label in approval questions, standing answers, the chain, timeouts. A script can still call it directly as `sdk.weather.forecast("Paris")`.

`sdk.roles.call` is the run-time call you said is necessary, with one guard: it reaches only members of the role named, and the role is a literal in the source. The agent loop can call any *tool* by a computed name; it cannot be talked into `approvals.set_mode`. A role is the allow-list of what a model, a typed command or a stored job can reach.

## Defining a role

Any plugin may define roles, in a class attribute read the way `settings` is. This is the "base class that others hook onto": the definition is the contract, and the defining plugin holds the shared behaviour.

    class Agent(Plugin):
        name = "agent"
        roles = {
            "tool": {"description": "A function the model may call. Any parameters; describe each under Args:."},
        }

    class Parsers(Plugin):
        name = "parsers"
        roles = {
            "parser": {"description": "Turns one file into text.",
                       "params": ["path"],                    # every parser is written def x(self, sdk, path)
                       "meta": {"extensions": []}},           # the keywords a member may give, with defaults
        }

    # a member
    @capability("pdf", role="parser", extensions=[".pdf"])
    def parse(self, sdk, path: str) -> dict: ...

A definition gives four things.

1. **A list an agent can read** to learn what it may write (`sdk.roles.defined()`). This matters for self-evolution: the model finds out from the running system that "tool" exists and how to write one.
2. **A shape check** for fixed-shape roles, at load and in `plugins.validate`: "pdf.parse is a parser, and a parser is written def parse(self, sdk, path)".
3. **A typo guard.** A keyword the role does not declare (`extension=`) fails at load and names the allowed ones. A role nobody defines still loads, with a note in `plugins.list`.
4. **Closed roles.** `"closed": True` means only the definer may call members. Front ends need this; so does the floor.

Definitions are read from the plugin files on disk, not from whoever is running. Otherwise a member that loads before its definer escapes the check, and a closed role opens when its definer unloads (both ran).

A role may also name several methods that belong together — `"methods": {"chat": ["request"], "models": []}, "required": ["chat"]`. An LLM backend is then one member with several methods, and the router supplies defaults for the ones it leaves out. Without this, LLM backends fit only awkwardly.

`sdk.roles.list` returns, per member: its address, plugin, label, docstring, each parameter with its type, default and `Args:` line, a JSON Schema built from those, whether it streams, which folder the plugin came from, and the declared keywords with defaults filled in. The order is stable, and a change number lets an owner cache.

## The floor's two roles

The floor's built-ins are already written like plugins. They would define two closed roles, and the two special decorators go away.

    today                                    proposed
    @dialog                                  @capability("terminal", role="dialog")
    def ask(self, sdk, dialog): ...          def ask(self, sdk, dialog): ...

    @approval_mode("careful")                @capability("guard", role="approval_mode")
    def careful(self, sdk, question): ...    def careful(self, sdk, question): ...

The three conditions:

1. **The two roles must be closed.** On today's kernel, a dialog method written as a plain capability was called by another plugin with a made-up approval; it ran, and a question it then asked of its own reached the person (ran). Closed members are also hidden from `info.list`.
2. **The floor shares the mark, the list and the closed rule, but not the call.** It keeps calling these members itself, with its own chain and time limits, outside the policy. Everything that makes dialogs and modes what they are stays the floor's own logic: every dialog plugin is asked and the first answer wins; the cancel message; switching to a plugin's mode needs your yes; a mode never judges its own work.
3. **Two small losses in writing.** The author must give a capability name for a method nobody else may call, and a mode's name becomes the method's name (every existing mode already does this). `plugins.list` would say "offers approval mode 'careful'" so a wrong name shows at once.

`@policy` stays as it is. It is a hook on one method of the same plugin, not a family with many members.

## How the old families map

All were written out as plugin files. With the new keywords stripped, today's manifest reader and validator accept the member files, and accept the owner files once listing and calling are spelled as ordinary built-in calls, as above (ran).

| family | role | defined by | notes |
|---|---|---|---|
| tools | tool | agent | any parameters; twelve tools are twelve methods in one file |
| commands | command | REPL or chat | the person types the method's name |
| LLM backends | llm_backend | llm (the router everyone calls) | needs the several-methods form; retries, budgets and profiles live in the router; each backend keeps its own API key, because a secret works only for the plugin that declared it |
| parsers | parser | parsers | `extensions`; the person's parser should beat a bundled one |
| front ends | frontend | chat | closed; needs a clock to poll (see below) |
| tasks (work on files) | task | the pipeline that runs them | what it reads and writes, in the keywords |
| cron jobs | job | timekeeper | a schedule in the keywords is only a default; the timekeeper keeps the person's changes |
| hooks, events | one role per event | whoever emits | "emit" is "call every member" |
| services | none | — | an ordinary capability |
| approval modes, dialogs | approval_mode, dialog | the floor | closed |

Shared *behaviour* that a base class used to give moves to the owner, around the call: defaults, retries, error codes, checking the result. Result objects (`ToolResult`, `LLMResponse`) become plain dicts.

## What it settles, and what it does not

From the retrospective's list this settles calls chosen at run time (3), many providers (4: no capability needs two providers; each backend has its own name and a role), tool descriptions for models (6), and events (7, in part).

It does not give: a clock (a front end that polls, the Timekeeper's tick — a bundled plugin with a thread can do this); who is calling (an owner cannot see which member called it back); streams that arrive a token at a time. The floor's own methods cannot be members without the floor learning what a "tool" is, so a tools plugin wraps `fs.read` and friends, as in the old app. The JSON Schema is built from the source text of annotations, so `str`, `int`, `list[str]`, `X | None` and inline `Literal[...]` work, and a type the plugin defines itself does not; a tool may give its own `schema` keyword.

## Cost

The kernel does not shrink. The throwaway version was +257/−188 lines (measured); the sub-agent's estimate for the real thing is about +400/−190, because schemas, notes and the checks are new. The throwaway version used a slightly different spelling (`sdk.kind("tool").call(...)`, `meta={...}`); the spelling proposed here was not itself run. It needs one new rule in the manifest reader (the role is a literal) and one relaxed check in dispatch (a call made through a role need not be declared by name). Twenty-two tests need rewriting (most pin old messages or the old syntax), the tour needs three new scenes, and five documents change. I would build it before the first bundled plugin.

## Decisions I need

1. **The word:** role, type or kind.
2. **Fold dialogs and approval modes in now** (my recommendation: one umbrella, and the check says nothing is lost), or add roles beside the two decorators and leave them alone (cheaper, two special cases remain).
3. **Several-methods roles** in the first version (my recommendation: yes, the LLM plugin is among the first).

## Your other two points

**A blank object on the call (your 4).** I agree it can wait. Everything in it would be an addition, and additions do not break plugins as long as the names are free — so I would reserve `context`, `scope`, `cancelled` and `caller` as SDK names now and build nothing. The one piece I expect to need soon is the smallest: `sdk.caller`, the name of the plugin that called this method. The database plugin needs it to know whose table it is creating, and a chat plugin needs it to know which front end is calling back. Passing your own name as an argument works but invites copy-paste mistakes.

**Simplifying the security system.** What a plugin author must write is already close to nothing: no lines at all, or one `@policy` method. The weight is in the kernel (about 1,600 lines across policy, rules, the command parser and dialogs), so simplifying buys maintenance, not a safer contract. Three cuts are possible:

- *Fold the two decorators into roles* (above). Two fewer things in the contract.
- *Drop `min_approval_mode`.* Then one mode is in force at a time, and "several modes, strictest wins" and `approvals.in_force` go. You wanted it so a subagent could insist on lockdown; if the call object of point 4 is ever built, that is a better home for it. No real plugin uses it yet.
- *Drop "always deny".* Standing answers become allow-only, as in the old app, and the dialog has three answers. The person loses the way to silence a nagging plugin short of unloading it.

I would do the first, do the second only if you have no near use for it, and leave the third. The rest — `@policy`, the command parser, labels, the chain — earns its keep.
