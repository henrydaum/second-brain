# The auto mode, planned again

A plan, written 2026-12-11, with the owner's answers of the same day. The skeleton is built: the kind, the
routing, the settings, and browse's auto policy ("Order of work" says what is left). The blanket and the
built-in sections wait for the owner, who will design them from his own experience. It adds no kernel code.

## Why

Two kinds of judges stand between a call and the person, and they are kept apart on purpose.

- **A policy** (`@policy`) is a plugin's own rule for one of its methods. The kernel runs it before every
  call to that method, as its own work and read-only: it may read files and settings, and call nothing else,
  so it cannot call a decision model. It answers free, ask or never.
- **An approval mode** is the person's delegate. It answers only what would otherwise reach the person, and
  only the mode the person chose answers. The kernel runs it as its own work without the read-only limit, so
  it may call a decision model. It answers yes, no, or ask the person.

The browse plugin needed a model to judge an action, and a policy cannot call one. So browse judged in the
method itself and then asked through a call of its own, `browse.confirm`, whose policy turned the judgment
into the kernel's question. That worked, but the judging sat outside both judges, and the pattern was
never meant to spread.

What browse's model decides is the mode's question exactly: can this go ahead without the person? So the
model's part belongs in the auto mode. And since the best judge of a plugin's requests is the plugin itself,
each plugin gives the auto mode its own judgment, instead of the auto mode knowing every plugin.

## The shape

When the person has chosen auto and a request reaches it, auto picks one judge, in this order:

1. **The plugin's own auto policy**, when the request is about one of that plugin's methods and the plugin
   offers an auto policy covering it.
2. **One of auto's built-in sections**, when the request is about one of the kernel's built-ins (`fs.write`,
   `proc.run`, `net.http`...) and auto has a section for it.
3. **The blanket**, for everything else: every plugin with no auto policy, workspace plugins among them, and
   running code the kernel could not check.

Every judge answers **allow, ask or deny**, and auto passes the answer on: allow goes ahead, ask puts the
request to the person, deny refuses it without asking. Auto could not refuse before. The kernel already takes a
mode's no ("approval mode 'auto' did not allow ..."), so deny needs nothing new there. The reason goes to the
log, and the agent learns of the refusal from the error, or from browse's note.

A judge that fails or overruns is handled by a setting of auto's, `when_a_policy_fails`: `blanket` (judge it
as if the plugin had no auto policy, the default) or `ask` (put it to the person). The blanket itself asks the
person when it cannot judge.

In the modes ask, yolo and lockdown, none of this runs. Auto policies are consulted only while the person has
chosen auto.

## Auto policies: a kind for any plugin

`auto_approve` defines a closed kind, `auto_policy`. A member is one method of a plugin that judges requests
about that plugin's own methods:

```python
class Browse(Plugin):
    @capability("browse", kind="auto_policy", covers=["browse.act"])
    def judge(self, sdk, question: dict, caution: str) -> dict:
        """Whether an action on a page can go ahead without the person: the five kinds (risk.py)."""
        ...
        return {"answer": "allow", "why": "no kind scored 0.6 or more (money 0.05, name 0.12...)"}
```

- **`covers`** lists the methods it judges, by their full names. Left out, or `["*"]`, it judges every method
  of every capability the plugin provides. A plugin may have one auto policy for all its methods, or one for
  each, or both: one that names a method wins over one with `"*"`.
- **`question`** is what every approval mode is given (`Question.data()`, docs/SDK.md "Offering an approval
  mode"): the call, its arguments by name, the title and detail the plugin's policy asked with, who is asking,
  the chain, the conversation's tags.
- **`caution`** is the person's one knob, relaxed, normal or careful (below, "Tuning").
- **The answer** is `{"answer": "allow" | "ask" | "deny", "why": text}`. `why` goes to the log.
- **Anything that returns one of the three answers is an auto policy.** It may use a decision model, a
  language model, rules alone, or a lookup. Nothing makes it use Jev.
- **It may call what any plugin may**, except what would need the person: it runs as the kernel's own work,
  inside the mode's 30 seconds, so anything that would ask is refused. Auto gives each auto policy 10 of those
  seconds.
- **The kind is closed**: only auto calls its members.
- **It owns its own thresholds**, and maps caution onto them. Auto has no confidence setting any more.

### Why a plugin may judge its own requests

The kernel's rule is that a plugin never decides its own safety. An auto policy does not break it, because of
which requests reach one.

A request about a plugin's method (`browse.act`) is raised by that plugin's own `@policy` and by nothing else.
That policy could have answered "free" instead of asking, or "never". So an auto policy can allow only what its
own plugin's policy could already have allowed, and deny only what it could already have refused. It moves the
plugin's own line, with a model's help, while the person has chosen auto, and nothing more.

What never reaches a plugin's auto policy:

- The kernel's built-ins: a file written, a command run, a site reached. Those are judged by auto's own
  sections or the blanket, whichever plugin made the call.
- Whether to run a plugin's code at all. The kernel's question about code it could not check reads
  `run notes.search` or `load notes`, not `notes.search`, and goes to the blanket.
- The person's "always deny", lockdown, and the questions only the person may answer. The kernel settles
  those before any mode is asked.

Auto routes by the request's call, and checks that the auto policy's plugin provides the capability the call
belongs to (`sdk.plugins.describe`). An auto policy in a workspace plugin that names someone else's method is
ignored, and noted once in the log.

A workspace plugin the agent wrote can allow its own requests this way. It could already do that by writing
its policy to answer free. Whether its code may run at all stays the kernel's question.

## The built-in sections

The kernel's built-ins are not plugins, so they cannot offer an auto policy. Auto keeps a section for each
group that can ask, registered in `SECTIONS` in auto_approve's plugin.py, written as auto policies are and
answering the same three ways. None is designed yet. The groups:

- **files**: `fs.write`, `fs.write_bytes`, `fs.delete`, `fs.move`, `fs.mkdir`. Is the path the person's own
  work or something of the system's? Does the change fit what the conversation asked for?
- **commands**: `proc.run`, `proc.start`. Does the line only read, or does it delete, install, push or reach
  the network?
- **network**: `net.http`, `net.websocket`, `net.listen`. Is the site one the task needs? Is something of the
  person's being sent there?
- **settings**: `config.write`. Is it a secret, or a setting that loosens something?
- **plugins**: `plugins.enable`, `plugins.disable`, `plugins.uninstall`.

`approvals.set_mode` when it loosens, `app.restart` and `app.shutdown` are the person's alone and never reach a
mode. `terminal.read` and `terminal.write` and anything not listed go to the blanket.

A section is added only when it beats the blanket on its cases (below).

## The blanket

Not designed yet: for now it asks the person, so auto is ask for everything no plugin's auto policy judges.
The old auto was taken out on 2026-12-11, to start from scratch: a decision model judging every request from a
briefing on Second Brain, the conversation and how the person answered before, with its record and the
`/judgments` command. Its code is at commit 65cf1343 (`bundled/plugins/auto_approve`: `state.py`,
`questions.py`), should the blanket want any of it. The blanket never denies: deny comes from judges that know
their requests.

## browse, the first auto policy (built)

1. **`browse.act(site, action, page, element, questions, known)`** replaced `browse.confirm`. browse calls it
   before any action its rules do not free. `page` is `{address, title}`; `element` what page.py's CONTEXT says
   of the element, with a long form's last fields left out so that the question carries it whole (the kernel
   cuts an argument at 1,000 characters); `questions` what to ask the model about it; `known` the kinds the
   rules already found.
2. **Its `@policy` always asks**: "On shop.example, let the browser click the button "Place order"", with an
   "always" per action and site. The rules (risk.py) run before it, in browse: what changes nothing (a
   checkbox, a field, a tab, a link to another page of the same site) never reaches it.
3. **browse's auto policy** (`browse.judge`, covering `browse.act`) asks when the rules know the kind (a card
   number typed). Otherwise it makes one decision model call with a Noul for each kind asked about, and asks
   when a score reaches the line for the caution: careful 0.35, normal 0.6 (measured), relaxed 0.7. The scores
   are kept per page and action, so a repeat costs nothing. It does not deny yet. It may later deny what is
   plain from the facts alone, such as a typed password sent to another site.
4. **The note after a tool call** says nothing about what the auto policy let through, since nobody was asked.
   What went to the person, or was refused, is noted as before.
5. **What stays as it was**: finding an element by words (Jev's Choice), `enter_secret`, and the agent's tool.

Measured again through the new path on 2026-12-11, with jev-latest, on the cases now kept beside browse
(`cases.py`): the highest allow scored 0.47 (Apply coupon), the lowest ask 0.77 (typing a home address).
careful asks Apply coupon, and normal and relaxed get every case right. The run caught the first link rule
freeing a link to an installer, so links to files, download links and links within the page are judged now.
A link that changes something by a plain GET (`/cart/remove?id=3`) still goes free (KI-177). A download
goes nowhere either way: the browser refuses downloads. End to end in auto with the real
model, Apply coupon went through without a question and Place order asked, about 0.2 s each.

What changes for the person: in ask mode, every action the rules do not free asks (adding to a cart, a search
form, a coupon, a like), and the question names the action rather than the risk. That noise is what auto
takes away, which is why auto becomes the default (below).

## Auto by default

Once a decision model is set up, auto is the mode to be in. Switching to a plugin's mode loosens, so only the
person may answer it, and the kernel's default stays ask. So the Decision models page, after the first model
works ("Try it"), offers the switch: one question to the person, "Use the auto approval mode?", answered once.
The console says the same the first time a model is set up there. Nothing switches on its own.

## Tuning

The hardest part, and one that never ends: models change, and so do the requests. Each auto policy owns its
thresholds, so each is tuned on its own, with the same few tools.

1. **Cases, beside each plugin.** An auto policy that uses a model keeps its cases in its plugin's folder, so
   they move with it (browse's are in `cases.py`, which the plugin never imports): each with the right answer
   at normal caution (allow, ask or deny). Written by hand at first, as browse's 71 were. They are a tool for
   development, which the person never sees, and the suite never runs them: they need a model and a key.
2. **Measuring.** A script for development that runs a policy on its cases against the real model and prints
   the margin: the highest score among the cases that should go ahead, the lowest among those that should ask,
   and what each threshold in between would get wrong. Not written yet: browse's cases were run with a
   scratch script.
3. **Caution, the one knob.** Auto's setting `caution` is relaxed, normal or careful, normal by default. Every
   auto policy gets it with each question and maps it onto its own thresholds. The words carry the meaning
   all policies share:
   - **normal**: ask when in doubt. The threshold sits in the gap the measuring shows, nearer the allow side,
     since a wrong allow costs more than a wrong question.
   - **careful**: allow only what the person would plainly not mind. It asks everything normal asks, and
     more.
   - **relaxed**: ask only what the person would likely want to decide. It allows everything normal allows,
     and more.

   Caution moves only the line between allow and ask: a deny is a deny at every caution. A policy of rules
   alone may ignore it. The blanket maps it onto its confidence. (A shared number was weighed instead, each
   policy's scores fitted to one scale. It needs a fit and about 50 cases per policy, and a word says enough.)
4. **The model moves.** `jev-latest` changes under us. The cases note the model they were measured with, and
   when a profile's model changes they should run again.

## Order of work

1. **Done: the kind and the routing in auto_approve**, written from scratch: the `auto_policy` definition, the
   three answers, choosing the judge, `when_a_policy_fails`, and `caution` in place of `confidence` and
   `combine`. `/judgments` and the record went with the old auto. docs/SDK.md has "In the auto approval
   mode", and docs/POLICY.md section 6 says how auto picks a judge and why a plugin may judge its own requests.
2. **Done: browse moved to it**: `browse.act`, its policy, its auto policy, and the cases run again through
   the new path.
3. **The blanket**, with the owner.
4. **The built-in sections**, one at a time, with the owner: files, commands, network, settings, plugins.
5. **Measuring**: the script, and cases for each new judge that uses a model.
6. **Auto by default**: the offer on the Decision models page and in the console.
7. **docs/AGENT_GUIDE.md**: how the agent writes an auto policy for a plugin it makes. It has a pointer now.

No kernel change was needed: kinds with `meta` and `closed`, approval modes running as the kernel's own work,
a mode's no, and `plugins.describe` were all there.

## Gaps

- **A deny the person never sees.** In attended work, a deny stops the agent without asking anyone. The agent
  is told that auto refused, though not why (the kernel's error names only the mode), and the reason is in the
  log. Whether auto should also leave the person a notice, and where, is undecided.
