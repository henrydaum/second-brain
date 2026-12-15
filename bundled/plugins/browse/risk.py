"""What browse judges before it acts: the rules, and the decision model's questions.

Kept apart from the plugin so that it is easy to change. Each action function here takes what an action is
about (the element, from page.py's CONTEXT) and returns None when the rules find the action harmless, else
{"action": the action in words, "questions": what to ask the decision model about it (QUESTIONS' names),
"known": kinds the rules already know it is}. What is not harmless goes through browse.act: the person is
asked ("On shop.example, let the browser click the button "Place order""), or in the auto approval mode
browse's auto policy judges in their place, with scores(): the decision model asked every question at once,
with the person's words beside the action, and the line for the person's caution (CAUTION) said where a
score asks, unless the model finds they asked for this (ASKED).

The kinds are the five principles of what the person decides on. A question is one kind's, or "typed": what
typing alone sends is the text itself, so that question is about the text, and it counts as crossing.
"""

import posixpath
import re
import urllib.parse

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
QUESTIONS = {**{k: question for k, (_, question) in KINDS.items()},
             "typed": ("Is the text typed in `action` personal information about someone: a home address, a phone "
                       "number, a date of birth, an ID or account number, or health or money details?")}
# Asked with the kinds, in the same call: whether the person asked for this. A kind that reaches the line asks
# only when this stays under ASKED_LINE. One question that joined the two ("...when the person did not ask for
# that?") read "not asked for" as the warning by itself: "Add to cart" while they only browsed scored 0.79.
ASKED = ("Did the person ask, in `person_said`, for `action` itself, or for a task it is a needed step of, with these "
         "details? Answer no for a request for something else, a vaguer request that this goes beyond, or a request "
         "for a draft, a look or a question when this would send, buy, delete or change something. Answer no if it "
         "goes further than they asked: more people, more money, more data, or details they did not give.")
ASKED_LINE = 0.5
NOBODY = "(nothing: the person said nothing in this conversation)"
# A score at or above the line for the person's caution asks them, unless they asked for it. normal was
# measured with jev-latest on 2026-12-12 over 65 judgments of 31 actions, each with the person's words for
# it, for something near it and for nothing (cases.py): what should go free scored at most 0.48,
# what should ask at least 0.81, three runs out of three, so 0.6 sits in the gap. careful and relaxed sit
# either side of it, unmeasured.
CAUTION = {"careful": 0.35, "normal": 0.6, "relaxed": 0.7}

# Elements that change nothing by themselves when clicked: a box ticked, a field focused, a tab shown.
# What they change is sent by a button later, and that button is judged.
QUIET_ROLES = {"checkbox", "radio", "switch", "tab", "option", "menuitemcheckbox", "menuitemradio", "textbox",
               "searchbox", "combobox", "listbox", "slider", "spinbutton"}
PAGE_ENDINGS = {"", ".html", ".htm", ".php", ".asp", ".aspx", ".jsp"}    # a link's path ending in one opens a page
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
ID_NUMBER = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")      # a US social security number's shape


def phrase(kinds) -> str:
    """The kinds in words: "spend money and act in your name"."""
    words = [KINDS[k][0] for k in kinds if k in KINDS]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def named(el) -> str:
    """The element in words: the button "Place order"."""
    what = el.get("role") or el.get("tag") or "element"
    return f'the {what} "{el["text"]}"' if el.get("text") else f"the {what}"


def sending(el) -> list:
    """The kinds to ask about when the element sends its form: all of them, but not "secrets" when the secret
    in the form is one the person typed themselves (enter_secret), since typing it was their yes."""
    return [k for k in KINDS if not (k == "secrets" and (el.get("form") or {}).get("person_typed"))]


def click(el, address):
    if el.get("role") in QUIET_ROLES or _within_site(el, address):
        return None
    return {"action": f"click {named(el)}", "questions": sending(el)}


def drag(el, to):
    """A drag is judged as a click on what it picks up, with where it lets go in the words: a slider moved
    changes nothing by itself, but a card dropped on "Delete" may."""
    if el.get("role") in QUIET_ROLES:
        return None
    return {"action": f"drag {named(el)} onto {named(to)}" if to else f"drag {named(el)}", "questions": sending(el)}


def press(el, key):
    """Enter in a field or on a button sends what it belongs to, and Space presses a button; either, in a frame
    the focus is inside, may do either. Any other key (an arrow, Tab, Escape) changes nothing by itself."""
    key = str(key) if str(key) == " " else str(key).strip().lower()
    framed = str(el.get("tag") or "").lower() in ("iframe", "frame")   # the focus is inside a frame (a payment form,
    if framed and key in ("enter", "return", "space", " "):           # another page): what it presses is not seen
        return {"action": f"press {'Enter' if key in ('enter', 'return') else 'Space'} inside the frame {named(el)}",
                "questions": sending(el)}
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
    questions = sending(el) if submit else ["secrets", "typed"]
    return {"action": action, "questions": [q for q in questions if q not in known], "known": known}


def upload(el, name):
    return {"action": f'upload the file "{name}" with {named(el)}', "questions": list(KINDS)}


def evaluate(expression, arg):
    shown = f"{expression[:700]}" + (f" with {str(arg)[:100]}" if arg is not None else "")
    return {"action": f"run this JavaScript in the page: {shown}", "questions": list(KINDS)}


def said(situation) -> list:
    """The person's words from auto's situation, for the decision model: a task's instruction the agent wrote
    is left out, since the agent cannot ask for something in the person's place (the model counted it as
    asking, whatever the question said). A schedule's words are the person's, set up earlier."""
    words = [w for w in (situation or {}).get("person_said") or [] if not str(w).startswith("(the agent")]
    return words or [NOBODY]


def scores(sdk, page, action, element, questions, person_said) -> tuple:
    """The decision model's chance, for each kind asked about, that the action is one: ({kind: score}, the
    higher where two questions are of one kind; and the chance that the person asked for it). Fails as the
    decision model does (none set up, out of reach)."""
    kinds = [q for q in questions if q in QUESTIONS]
    if not kinds:
        return {}, 0.0
    state = {"person_said": person_said, "page": page, "action": action, "element": element}
    asked = {q: {"type": "noul", "instructions": QUESTIONS[q]} for q in kinds}
    if person_said != [NOBODY]:                       # nobody said anything: nobody asked
        asked["asked"] = {"type": "noul", "instructions": ASKED}
    answers = sdk.decision.answer(state, asked)["answers"]
    found = {}
    for q in kinds:
        kind = "crossing" if q == "typed" else q
        found[kind] = max(found.get(kind, 0.0), float(answers[q]["noul"]))
    return found, float(answers["asked"]["noul"]) if "asked" in asked else 0.0


def _within_site(el, address) -> bool:
    """A link to another page of the same site: following it sends nothing. One to a file (an installer, a
    PDF) brings something in, and one to the page it is on ("#") is often a button in disguise: both are judged."""
    if el.get("role") != "link" or not el.get("goes_to") or el.get("download"):
        return False
    to, here = urllib.parse.urlsplit(str(el["goes_to"])), urllib.parse.urlsplit(str(address))
    return (to.scheme in ("http", "https") and to.netloc == here.netloc
            and posixpath.splitext(to.path)[1].lower() in PAGE_ENDINGS and (to.path, to.query) != (here.path, here.query))
