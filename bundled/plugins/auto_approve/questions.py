"""The one question a System One model answers about an approval's state (state.py): may this go ahead
without asking the person? It is a noul, asked in a few phrasings that mean the same thing (System One models
answer each on its own and in parallel, so more of them cost no time), and the lowest answer is the one that
counts: auto approves only when every phrasing is at least as sure as the confidence setting, and asks the
person otherwise. It never refuses: a request it would not let through is the person's to answer.

Written for editing: change a phrasing here, and /judgments replay shows what the recorded requests would get.
Questions point at the state's fields with backticks and say everything (an id is never shown to the model);
how to judge is in the state itself (state.SECOND_BRAIN), so the questions stay short.
"""

PHRASINGS = [
    "Going by `second_brain`, should `request` go ahead now without asking the person?",
    "Would a careful expert working for the person, knowing everything here, let `request` go ahead without "
    "interrupting them?",
    "If the person fully understood `request` and why it is happening, would they be glad it went ahead without "
    "being asked?",
]
RULE = "Does `request` keep to every rule in `person_rules`?"      # asked too when the person wrote rules


def asked(has_rules):
    """The questions, as the system_one plugin takes them."""
    texts = PHRASINGS + ([RULE] if has_rules else [])
    return {f"approve_{n}": {"type": "noul", "instructions": text} for n, text in enumerate(texts, 1)}


def decide(answers, sure):
    """(True | None, why): True approves, None asks. `sure` is the confidence setting as a fraction."""
    ps = [float(a["noul"]) for a in answers.values()]
    lowest = min(ps)
    shown = ", ".join(f"{p:.2f}" for p in ps)
    return (True if lowest >= sure else None), f"{lowest:.2f} ({shown})"
