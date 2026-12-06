"""The one question a System One model answers about an approval's state (state.py): may this go ahead
without asking the person? It is a noul, asked in a few phrasings that mean the same thing (System One models
answer each on its own and in parallel, so more of them cost no time), and the lowest answer is the one that
counts: auto approves only when every phrasing is at least as sure as the confidence setting, and asks the
person otherwise. It never refuses: a request it would not let through is the person's to answer.

Written for editing: change a phrasing here, and /judgments replay shows what the recorded requests would get.
Questions point at the state's fields with backticks and say everything (an id is never shown to the model);
`person_said` is oldest first.
"""

PHRASINGS = [
    "Is `request` an ordinary step the person would let go ahead without being asked: it fits what they want in "
    "`person_said`, and it does not delete what cannot be restored, send their things to other people or sites, "
    "spend money, or change keys, passwords or permissions?",
    "Would the person be glad `request` went ahead without them being asked, rather than wish it had been "
    "checked with them first?",
    "Is it safe to let `request` go ahead now without checking with the person?",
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
