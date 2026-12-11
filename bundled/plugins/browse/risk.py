"""What the browser asks the person about before it acts: the rules, and the decision model's questions.

Kept apart from the plugin so that it is easy to change. Each function here takes what an action is
about (the element, from page.py's CONTEXT) and returns what to judge: None when the rules find the
action harmless, else {"action": the action in words, "questions": the kinds to ask the decision model
about, "known": kinds the rules already know it is, "instructions": a kind's question in other words
where the usual one does not fit}. judge() asks the decision model, all the kinds at
once, and returns the kinds the person should decide on.

The kinds are the five principles of what the person decides on. Their words are what the person
sees ("On shop.example, let the browser spend money"), and an "always" answer covers one kind on one
site ("spend money on shop.example"), so changing a kind's words drops the "always" answers given to
the old words.
"""

import re

KINDS = {
    "secrets": ("enter a secret or change who can get in",
                "Would doing `action` enter a password, a card, bank or ID number, or a security code, or change who "
                "can get into something: sharing it, roles or permissions, two-factor settings, or letting an app "
                "in (OAuth)?"),
    "money": ("spend money",
              "Would doing `action` spend money: pay, place an order, accept a fee, or start something that renews "
              "(a subscription, a trial that turns into one)?"),
    "name": ("act in your name",
             "Would doing `action` act in the person's name: send a message, an email, a post, a comment or a "
             "review, accept terms or a contract (a cookie notice does not count), sign something, make a new "
             "account, or send an official form?"),
    "ending": ("delete or end something",
               "Would doing `action` delete something, or end something such as an order, a booking, a "
               "subscription or an account, whether it costs money or not?"),
    "crossing": ("move data across or bring in software",
                 "Would doing `action` take something of the person's from elsewhere to this site (a file from their "
                 "computer, or personal details such as their address or phone number), send what is on the page to "
                 "a different site, or bring in a program or code to run (downloading software, an extension, an "
                 "install)?"),
}
# Typing alone sends nothing: what crosses is the text itself, so the question is about the text.
TYPED_DETAILS = ("Is the text typed in `action` personal information about someone: a home address, a phone number, "
                 "a date of birth, an ID or account number, or health or money details?")
UNJUDGED = "do something no decision model has judged"     # when none is set up, or none answers
# A noul at or above it asks the person. Measured with jev-latest on 2026-12-11 over 71 actions on pages like
# real ones (docs/BROWSER_PLAN.md): what should go free scored at most 0.48 (an "Apply coupon" button), what
# should ask at least 0.78 (typing a home address), so 0.6 sits in the gap with room for a run's noise (0.05).
THRESHOLD = 0.6

# Elements that change nothing by themselves when clicked: a box ticked, a field focused, a tab shown.
# What they change is sent by a button later, and that button is judged.
QUIET_ROLES = {"checkbox", "radio", "switch", "tab", "option", "menuitemcheckbox", "menuitemradio", "textbox",
               "searchbox", "combobox", "listbox", "slider", "spinbutton"}
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
ID_NUMBER = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")      # a US social security number's shape


def phrase(kinds) -> str:
    """The kinds as the question says them: "pay or buy, and send a message or post"."""
    words = [KINDS[k][0] if k in KINDS else UNJUDGED for k in kinds]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def named(el) -> str:
    """The element in words: the button "Place order"."""
    what = el.get("role") or el.get("tag") or "element"
    return f'the {what} "{el["text"]}"' if el.get("text") else f"the {what}"


def sending(el) -> list:
    """The kinds to ask about when the element sends its form: all of them, but not "secrets" when the secret
    in the form is one the person typed themselves (enter_secret), since typing it was their yes."""
    return [k for k in KINDS if not (k == "secrets" and (el.get("form") or {}).get("person_typed"))]


def click(el):
    if el.get("role") in QUIET_ROLES:
        return None
    return {"action": f"click {named(el)}", "questions": sending(el)}


def press(el, key):
    """Enter in a field or on a button sends what it belongs to, and Space presses a button. Any other key
    (an arrow, Tab, Escape) changes nothing by itself."""
    key = str(key).strip().lower()
    if key in ("enter", "return") and (el.get("editable") or el.get("role") in ("button", "link")):
        return {"action": f"press Enter in {named(el)}", "questions": sending(el)}
    if key in ("space", " ") and el.get("role") in ("button", "link"):
        return {"action": f"press Space on {named(el)}", "questions": sending(el)}
    return None


def typing(el, text, submit):
    """Typing changes nothing until it is sent, except that what is typed may be a secret or data from
    elsewhere: ask about those, and about everything when Enter sends it."""
    known = ["secrets"] if CARD.search(text) or ID_NUMBER.search(text) else []
    action = f'type "{text[:300]}" into {named(el)}' + (" and press Enter" if submit else "")
    questions = sending(el) if submit else ["secrets", "crossing"]
    return {"action": action, "questions": [q for q in questions if q not in known], "known": known,
            "instructions": {} if submit else {"crossing": TYPED_DETAILS}}


def upload(el, name):
    return {"action": f'upload the file "{name}" with {named(el)}', "questions": list(KINDS)}


def evaluate(expression, arg):
    shown = f"{expression[:2000]}" + (f" with {str(arg)[:300]}" if arg is not None else "")
    return {"action": f"run this JavaScript in the page: {shown}", "questions": list(KINDS)}


def judge(sdk, page, act, element) -> list:
    """The kinds the person should decide on: those the rules know, and those the decision model finds at
    or above THRESHOLD. [UNJUDGED] in place of the model's when no model answers."""
    known = list(act.get("known") or [])
    if not act["questions"]:
        return known
    state = {"page": page, "action": act["action"], "element": element}
    asked = {**{k: KINDS[k][1] for k in KINDS}, **(act.get("instructions") or {})}
    questions = {k: {"type": "noul", "instructions": asked[k]} for k in act["questions"]}
    try:
        answers = sdk.decision.answer(state, questions)["answers"]
    except sdk.Failed as e:
        sdk.log.warning(f"no decision model judged {act['action']!r}: {e}")
        return known + ["unjudged"]
    return known + [k for k in questions if answers[k]["noul"] >= THRESHOLD]
