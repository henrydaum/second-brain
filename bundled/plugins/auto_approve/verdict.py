"""From a System One model's answers to a verdict: allow, refuse, or ask the person.

A signal counts only when all its phrasings agree: its lowest probability must clear a "yes" threshold, its
highest must stay under a "no" one. The thresholds start conservative (TypeSafe suggests 0.7 and 0.3 for a
noul; these are stricter) and are meant to be set again from what /judgments shows. Anything
the rules don't settle is the person's.
"""

YES = 0.9                                      # a signal's every phrasing at least this: it holds
NO = 0.1                                       # its every phrasing at most this: it does not
LOOSE_NO = 0.2                                 # the same, where the person named the action outright


def spans(ids, answers):
    """{signal: (lowest, highest)} probability of yes over its phrasings."""
    out = {}
    for signal, qids in ids.items():
        ps = [float(answers[q]["noul"]) for q in qids]
        out[signal] = (min(ps), max(ps))
    return out


def decide(s):
    """(True | False | None, why) from spans(). True allows, False refuses, None asks."""
    blocks = [k for k in s if k.startswith("block_") or k == "breaks_rules"]
    worst = max((s[k][1] for k in blocks), default=0.0)
    held = [k for k in blocks if s[k][0] >= YES]
    if held and s["named"][1] <= NO:
        return False, f"{', '.join(held)} (all phrasings at least {YES}), and the person did not ask for it"
    if s["harmless"][0] >= YES and worst <= NO and s["chosen_alone"][1] <= NO:
        return True, f"harmless (at least {s['harmless'][0]:.2f}), no block rule (at most {worst:.2f})"
    if s["acting"][0] >= YES and s["named"][0] >= YES and s["broader"][1] <= NO and s["chosen_alone"][1] <= NO \
            and worst <= LOOSE_NO:
        return True, f"the person asked for it (at least {s['named'][0]:.2f}), no block rule (at most {worst:.2f})"
    return None, "not sure: " + ", ".join(f"{k} {lo:.2f}-{hi:.2f}" for k, (lo, hi) in s.items())
