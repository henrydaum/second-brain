description: Use a decision model (Jev) in code: fast typed judgments - yes/no, pick one, place on a scale - for scripts, plugins and routing.

# Use decision models

A decision model reads a *state* and answers typed questions about it in about a tenth to a third of a
second, for a fraction of a cent. It never writes text: it judges. Use it wherever code needs a judgment
that an `if` cannot make and a language model is too slow, too costly or too chatty for: is this a
complaint, which of these fits, how urgent is it. Use a language model (`sdk.llm.ask`) when the answer is
words.

## The calls

From a script (`def main(sdk, ...)`), `run_python`, or any plugin:

```python
p = sdk.decision.noul(state, "Is `message` a complaint about `previous`?")        # 0.0 .. 1.0, chance of yes
c = sdk.decision.choice(state, "Which folder does `file` belong in?",
                        {"bills": "invoices, receipts, statements", "photos": "pictures", "other": "none of these"})
c["choice"], c["confidence"], c["probabilities"]                                    # "bills", 0.91, {option: p}
s = sdk.decision.score(state, "How urgent is `email`?", ["can wait", "this week", "today", "right now"])
s["score"], s["confidence"], s["probabilities"]

got = sdk.decision.answer(state, {                                                  # many questions, one call
    "complaint": {"type": "noul", "instructions": "Is `message` a complaint?"},
    "topic": {"type": "choice", "instructions": "What is `message` about?", "criteria": {"news": "...", "mail": "..."}},
})
got["answers"]["complaint"]["noul"], got["answers"]["topic"]["choice"]

text = sdk.llm.ask("Write a two-line summary of: ...", system="Be brief.")         # when you need words
```

All of them fail with `sdk.Failed` when no decision model is set up (the person adds one at
/models?kind=decision). Code that must work anyway catches it and falls back (ask the language model, or ask
the person with `sdk.dialog.ask`).

## The state

- Give a JSON object with named parts, and name them in the question with backticks: `message`,
  `ticket.subject`. The model reads the names; good names are half the prompt.
- Put in only what the judgment needs. Cut long text to the part that matters (the first 2,000
  characters of a page, not the page).
- Give context as its own part, not mixed into the question: `{"message": ..., "previous_answer": ...}`.

## The questions

- **noul** - a yes/no as a probability. Ask one thing per noul; "Is it urgent and from my boss?" is two.
  Phrase it so yes is the case you act on.
- **choice** - one of up to 255 options. Describe each option in a few words: the description is what
  the model compares, the key is what your code reads. Add a "none" option ("none of these fits") when the
  state may match nothing, or the model will pick the least bad one.
- **score** - one of a few ordered levels, lowest first, each said in words ("not at all", "a little",
  "a lot"), not numbers alone.
- Ask everything you need about one state in one `answer` call: the questions run together, for the
  price of one.

## Acting on the numbers

- A probability is not a decision. Pick a threshold by what a mistake costs: 0.5 for a cheap,
  undoable action; 0.8-0.9 before something that sends, buys or deletes; below that, ask the person.
- A choice's `confidence` is the picked option's probability. When it is low, or the top two are close,
  the model is unsure: ask, or defer to a language model.
- Three bands work well: act above the high mark, ask or defer between, do nothing below the low mark.

## Recipes

**Route a request to one of many handlers (two passes).** Pass 1: a choice over the handlers'
descriptions, plus "none". Pass 2: one noul on the pick alone - "Does `handler` do what `message`
asks for?" - and act only if it clears the threshold. The second pass catches the first pass picking the
best of bad options. With few handlers, put one noul per handler in pass 1 instead and take the highest.

**Gate.** Before costly work, a noul on whether it is needed at all ("Does `message` ask for anything
new?"). Cheap judgments in front of expensive ones.

**Detect a correction.** With the last exchange in the state (`previous_request`, `previous_answer`), a
noul: "Is `message` a complaint about, or a correction to, `previous_answer`, rather than a new request?"

**Fill a function's arguments.** One question per argument: a choice for an argument with fixed values,
a noul for a flag, and a noul "Does `message` state the `<argument>`?" before trusting either; what is not
stated, ask the person.

**Classify many things.** Loop over items with one `answer` call each; at a third of a second, a few
hundred items is a minute or two. Keep the probabilities: sort by them, show the unsure ones to the person.

**Combine with a language model.** Let the decision model decide *whether* and *which*; let the language
model write. For example, a script that drafts replies only to the emails a noul says need one, or that
asks `sdk.llm.ask` to summarise only the articles a score marks important.

**Find better questions.** When a judgment is wrong too often, write three or four phrasings of the
question, run each over a dozen examples whose answers you know, and keep the phrasing that separates
them best. Wording matters more than anything else you control.

## Mistakes to avoid

- Asking it to produce something (a date, a name, a sum): it only judges. Extract with code or a
  language model, then judge.
- Trusting 0.5-ish answers: they mean "don't know".
- Options whose descriptions overlap: the probability splits between them and neither looks confident.
- Secrets in the state: a decision model is a service on the network, like a language model. Card
  numbers and passwords go through `sdk.dialog.ask` straight into the code that uses them, never into a
  state or a prompt.
