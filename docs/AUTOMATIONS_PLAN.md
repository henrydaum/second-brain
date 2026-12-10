# Automations: a plan

*Status, 2026-12-09: a plan. The groundwork is in: the `turn_starting` hook point, `sdk.decision.noul / choice /
score`, `sdk.llm.ask` and the skill `use-decision-models`. Nothing below it is built yet. The Doer experiment that
led here has been removed.*

## The idea

An automation is a small script the agent writes for itself: a reflex. It runs at the start of a turn, before
the model is called, when its condition holds for what the person just said. "Check my email" then gets its answer
in about a second, instead of waiting for the model to decide to call three tools.

Two kinds come out of the same format:

- **Self-contained.** The automation answers the message, and the turn ends with no model call.
- **Setup.** The automation does part of the work (fetches the inbox, looks something up), and the model answers
  with that in front of it.

Which kind it is depends on the message. "Check my email" is answered by the automation alone. "Check my email
and draft a reply to Sam" needs the model as well. A decision model (Jev) judges that, in about a third of a second.

Prior art: Claude Code's `UserPromptSubmit` hooks (run before the prompt, add context or block it, hand-written),
intent routers (Rasa, Dialogflow, Semantic Router: hand-built), Home Assistant automations (trigger, condition,
action) and Voyager (an agent that writes and reuses code skills, found by similarity search). As far as we know,
nothing combines three things: the agent writes its own automations, a fast typed judgment decides when they apply,
and the same judgment decides whether the reflex ends the turn.

## What an automation is

An ordinary script in the workspace's scripts folder, `scripts/<name>.py` (or a folder script), with two
declarations at the top:

```python
"""Says what is new in the inbox."""

WHEN = "the person asks what is new in their email, or whether anything came in"
ALONE = "the message asks for nothing beyond checking their email"
timeout = 15                              # optional, as for any script

def when(sdk, message):                   # optional: logic code can check better than a judgment
    return True                           # True / False, or {"run": bool, "end": bool}

def main(sdk, message):                   # the action: what it returns is shown to the person and the model
    ...
```

- `WHEN` is the condition, in words. Each one becomes a noul in a single decision-model call (below).
- `ALONE` is optional. When it is there and the decision model is sure of it, the turn ends after the automation.
  Leave it out for a setup automation, which never ends the turn.
- `when()` is optional, and it runs only for automations whose `WHEN` passed. Use it for what code checks better
  than a judgment: the hour, a file's age, a count. Returning `{"end": False}` overrides `ALONE`.
- `main()` has the whole SDK: the decision model, `sdk.llm.ask` for words, `sdk.dialog.ask` for the person
  (secrets such as card numbers go only this way, straight into the code that uses them), and `sdk.scripts.run`
  for other scripts.

Because an automation is a plain script, it can be run by hand, called from other scripts and tested with
`run_python`. The `WHEN` declaration is what makes it an automation. The plugin reads the declarations with `ast`
and never imports the file.

**Why declarations, not only a function.** If every automation's condition were a function, every turn would start
one Python process per automation (a few hundred milliseconds each on Windows), plus a decision-model call each.
Ten automations would cost seconds before every reply. Declared in words, all the conditions go to the decision
model in one call, which costs about the same however many automations there are. Only the automations that pass
start a process.

## How a turn runs (the `automations` plugin)

The plugin is a member of the hook kind at the point `turn_starting`, which the agent now fires once per turn,
before the first model call. The event is `{conversation, turn, words}`, where `words` are the nodes the turn
answers. The agent reads two things from each reply: `{"note": text}` is appended for the model to read, and
`{"end": true}` ends the turn with no model call.

1. **Skip the turns that aren't the person's.** Fire only when `words` holds the person's own words (a UserSaid
   with no `from`) in the main chat or a side chat. Skip tasks, schedules' runs and a report coming back.
2. **Judge, in one call.** The state is `{"message": the person's words, "recent": the last exchange, cut short}`.
   The questions are one noul per automation for `WHEN` ("Does `message` ask for this: <WHEN>?") and one for each
   `ALONE`. Fire at or above the setting `fire_at` (0.7); end the turn only at or above `end_at` (0.9) for every
   automation that fired.
3. **Check the code conditions.** For those that passed, run `when()` where there is one (`sdk.scripts.run(name,
   entry="when", message=...)`), in parallel with `sdk.threading`.
4. **Run.** Run `main()` for each one still in, in parallel, on the turn's own chain. A question a script asks
   reaches the person, and their approval mode applies, as for anything else they started.
5. **Insert the outputs**, one node each, after the person's words and before the model's answer. The prefix is
   untouched, so the provider's cache still hits.
6. **End or go on.** Reply `{"end": true}` if every automation that fired said so; otherwise the model answers,
   reading the outputs.

If the decision model is not set up or fails, or an automation raises or times out, the turn goes on as if that
automation were not there. The failure is shown on its card (below) and logged. An automation never blocks the
model.

## What the person sees

A hook's note (`{"note": ...}`) is read by the model but left out of the chat page, which is right for setup
nobody needs to see and wrong for an answer. So automations get their own node kind:

- **`AutomationRan`** `{name, output, printed, error, ms, fired: p, ended: bool}`, a new action kind in the
  conversations plugin. compose renders it for the model as a user-role note ("[The automation check-email ran
  and returned: ...]"); its place in the transcript keeps the cache. The chat page draws it as a quiet Blocky card:
  the automation's name, how sure the decision model was, the output in Markdown, and the error if there was one.
- On a card whose automation ended the turn: **"Ask the agent instead"**. It wakes the turn again with a hook note
  saying the person wants the model's answer. This is the escape hatch for a false positive, which is the main
  risk: an automation that ends the turn wrongly swallows what the person asked.

To check while building: whether a plugin may append a node inside the open turn from a `turn_starting` hook. The
agent appends notes there itself; a plugin's own `act` there is likely fine, but the state machine (`actions.py`)
decides.

## The page: /automations

The automations plugin's own page, not the chat's Tasks panel. Each automation shows:

- its name, its docstring's first line, `WHEN` and `ALONE`;
- whether it is on (a switch: off keeps the file and skips it);
- how often it fired, and when it last did, with the decision model's numbers;
- **who made it**: a link to the conversation that wrote the file, a side chat, the main chat or a task
  (`/chat?c=<id>`, `/chat?t=<id>`), and "you" when the person wrote it themselves;
- Delete (the script too, after asking).

Under it, the latest firings: when, in which chat, the message, the numbers, ran or not, ended or not. This is how
the person tunes a `WHEN` that fires too often or too seldom.

**Who made it.** An observer (`@observe("fs.write", "fs.move", "proc.run")`) hears a write to the scripts folder,
reads the file's declarations, and records the conversation in the write's tags as the author, the first time it
sees that file declare `WHEN`. No save step is needed: writing the file is enough.

## Writing one: a skill

`automations/skills/write-an-automation/SKILL.md` covers the format, choosing `WHEN` and `ALONE` (precise,
one thing each, phrased so yes is the case to act on), setup versus self-contained, testing, and the rules:

- try `main` with `run_python` only if it only reads;
- try the conditions with `sdk.automations.check(message)`, which returns each automation's numbers for a sample
  message without running anything;
- keep secrets out of what is returned.

It points to the decision skill (`use-decision-models`) for writing good questions. The agent offers an automation
when it notices the person asking for the same thing again.

## Out of scope for the first version

- **Schedules.** A schedule has no message to judge, so it is a different trigger. The cheap merge, later: a
  Timekeeper job that runs a script's `main` in place of an LLM brief. Same files, two triggers, and the scheduled
  run costs no model call.
- **Owners and cascades** from the Doer: when a script an automation calls changes, nobody is told. The author link
  is enough for now: open that conversation and ask.
- **Automations in tasks**, and automations that fire on each other's output.

## Build order

1. The `AutomationRan` action kind (conversations), its compose rendering (agent), and its card (chat page).
2. The automations plugin: read the declarations, the `turn_starting` hook, the one decision-model call, `when()`
   and `main()` in parallel, the nodes, the end. Settings `fire_at` and `end_at`.
3. `check(message)`, the observer that records authors, and a small table of firings.
4. The page `/automations`.
5. The skill, and a line in `docs/AGENT_GUIDE.md`.
6. Tests, only where a promise in `tests/README.md` would break.
7. Try it on the Mac Mini with a real model and a real Jev key: check-email, a setup automation, a false positive
   and "Ask the agent instead".

No kernel changes are expected.

## Open questions

- Should a setup automation's output be visible to the person, or only to the model? The proposal is visible,
  since being visible is what makes automations trustworthy.
- One decision-model call per turn costs about $0.0002, and nothing when there are no automations. Is every turn
  fine, or only messages under some length?
- Is the person's own "check my email" typed in a task also worth catching?
