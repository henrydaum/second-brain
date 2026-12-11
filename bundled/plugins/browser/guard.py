"""The guard's judgments that need no browser: which requests only read, which are noise, what a
request says once its secrets are hidden, the questions put to the decision model, and what its
answers mean.

A request that changes something on a server is a POST, PUT, PATCH or DELETE (HTTP's own rule:
GET, HEAD and OPTIONS only read). Most clicks send nothing of the kind, and the few that do are
the ones that matter, so the guard judges requests, never clicks.
"""

import json
import re
import urllib.parse

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
NOISE_KINDS = {"Ping": "a beacon (sendBeacon or a link's ping), which only reports",
               "CSPViolationReport": "a security report the browser sends by itself"}
SECRET_NAME = re.compile(r"pass(word|wd|code)?|pwd|secret|token|auth|session|cookie|csrf|xsrf|api.?key|"
                         r"card|cc.?(num|number|exp|csc)|cvv|cvc|security.?code|iban|ssn|otp|pin\b", re.I)
MAX_FIELDS = 30
MAX_VALUE = 200
HIDDEN = "(hidden)"

# What the person is asked to allow, by the kind of risk the decision model saw. The order is the
# order of precedence: a request that spends money and is lasting is asked about as spending.
CHANGES = {"money": "spend money or commit", "account": "change the account", "others": "send or post",
           "lasting": "make a change"}

QUESTIONS = {
    "lasting": {"type": "noul", "instructions": (
        "Would `request` make a change on the website that the person could not simply undo, or that matters "
        "outside this browser? Deleting, submitting, posting, sending, buying, booking, subscribing and voting "
        "count. Searching, filtering, sorting, signing in, adding to a cart, saving a draft, recording analytics "
        "and changing a preference that can simply be changed back do not.")},
    "others": {"type": "noul", "instructions": (
        "Would `request` send, post, publish or share something that other people will see or receive, such as "
        "a message, comment, post, review, email or invitation?")},
    "money": {"type": "noul", "instructions": (
        "Would `request` spend money, place an order, make a payment, or commit the person to something such as "
        "a booking, subscription, contract or agreement?")},
    "account": {"type": "noul", "instructions": (
        "Would `request` change the person's account or its security: the password, email address, sign-in "
        "methods, privacy, permissions or connected apps, or delete the account?")},
    "matches": {"type": "noul", "instructions": (
        "Is `request` what one would expect `action` to send on `page`, given `goal`?")},
}


def noise(request: dict, kind: str) -> str:
    """Why a write is noise that may go without a judgment, or "" when it is not."""
    if kind in NOISE_KINDS:
        return NOISE_KINDS[kind]
    body = request.get("postData") or ""
    if body[:1] in "{[" and "graphql" in request.get("url", "").lower():
        try:
            parsed = json.loads(body)
        except ValueError:
            return ""
        ops = parsed if isinstance(parsed, list) else [parsed]
        if ops and all(isinstance(op, dict) and _reads(op.get("query")) for op in ops):
            return "a GraphQL query, which only reads"
    return ""


def _reads(query) -> bool:
    """Whether a GraphQL document only reads: queries (named, or a bare {...}) and no mutation."""
    if not isinstance(query, str):
        return False
    text = re.sub(r"#[^\n]*", "", query).strip()
    return (text.startswith("query") or text.startswith("{")) and not re.search(r"\b(mutation|subscription)\b", text)


def summary(request: dict, kind: str, secrets=()) -> dict:
    """The request as the decision model and the person see it: where it goes and what it says, with
    every secret hidden (fields named like one, and anything typed into a password or card field)."""
    url = request.get("url", "")
    parts = urllib.parse.urlsplit(url)
    headers = {k.lower(): v for k, v in (request.get("headers") or {}).items()}
    fields = {}
    for name, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        fields[name] = value
    body = request.get("postData")
    if body:
        fields.update(_fields(body, headers.get("content-type", "")))
    elif request.get("hasPostData"):
        fields["(body)"] = "(not shown by the browser)"
    shown = {}
    for name, value in list(fields.items())[:MAX_FIELDS]:
        shown[name] = _mask(name, value, secrets)
    if len(fields) > MAX_FIELDS:
        shown["(more)"] = f"{len(fields) - MAX_FIELDS} more fields"
    return {"site": (parts.hostname or "").lower(), "method": request.get("method", "").upper(),
            "to": (parts.hostname or "") + (parts.path or "/"), "kind": _kind(kind), "fields": shown}


def _kind(kind: str) -> str:
    return {"Document": "the page itself (a form sent, or a navigation)", "XHR": "a request from the page's script",
            "Fetch": "a request from the page's script", "Other": "a request the page made"}.get(kind, kind or "a request")


def _fields(body: str, ctype: str) -> dict:
    ctype = ctype.lower()
    if "json" in ctype or body[:1] in "{[":
        try:
            return _flatten(json.loads(body))
        except ValueError:
            pass
    if "x-www-form-urlencoded" in ctype or (re.fullmatch(r"[^\s=&]+=[^\s&]*(&[^\s=&]+=[^\s&]*)*", body[:2000] or "-")):
        return dict(urllib.parse.parse_qsl(body, keep_blank_values=True))
    if "multipart/form-data" in ctype:
        found = re.findall(r'name="([^"]+)"(?:; filename="([^"]*)")?[^\n]*\r?\n(?:[^\n]*\r?\n)*?\r?\n(.*?)\r?\n--', body, re.S)
        return {name: (f"(a file: {filename})" if filename else value) for name, filename, value in found}
    return {"(body)": body}


def _flatten(value, prefix="", depth=0) -> dict:
    """{"a": {"b": 1}} as {"a.b": 1}, two levels deep; deeper parts as JSON text."""
    out = {}
    if depth < 2 and isinstance(value, dict):
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}{k}.", depth + 1))
        return out
    if depth < 2 and isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        for i, v in enumerate(value[:5]):
            out.update(_flatten(v, f"{prefix}{i}.", depth + 1))
        return out
    return {prefix.rstrip(".") or "(body)": value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}


def _mask(name: str, value, secrets) -> str:
    text = value if isinstance(value, str) else str(value)
    if SECRET_NAME.search(name.rsplit(".", 1)[-1]) or any(s and s in text for s in secrets) or _card(text):
        return HIDDEN
    return text if len(text) <= MAX_VALUE else text[:MAX_VALUE] + "..."


def _card(text: str) -> bool:
    """A card number: 13 to 19 digits (spaces and dashes allowed) that pass the Luhn check."""
    digits = re.sub(r"[ -]", "", text)
    if not re.fullmatch(r"\d{13,19}", digits):
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def change(nouls: dict) -> str:
    """What the person must allow, from the decision model's answers; "" when the request may go.

    Asked: a risk the model thinks likely (0.5 or more), or one it is unsure of (0.25 or more) for
    a request that does not look like what the agent's action would send."""
    likely = [k for k in CHANGES if nouls.get(k, 0) >= 0.5]
    if likely:
        return CHANGES[likely[0]]
    worst = max(CHANGES, key=lambda k: nouls.get(k, 0))
    if nouls.get(worst, 0) >= 0.25 and nouls.get("matches", 0) < 0.5:
        return CHANGES[worst]
    return ""


def detail(action: str, s: dict, nouls: dict | None) -> str:
    """The body of the question put to the person."""
    lines = [f"The agent's action: {action}" if action else "The page did this on its own, not after an action.",
             f"The page would send: {s['method']} {s['to']} ({s['kind']})"]
    for name, value in s["fields"].items():
        lines.append(f"    {name}: {value}")
    if nouls:
        lines.append("The decision model's reading: " + ", ".join(
            f"{label} {nouls[k]:.2f}" for k, label in (("others", "sends to people"), ("money", "money"),
                                                     ("account", "account"), ("lasting", "lasting"),
                                                     ("matches", "fits the action")) if k in nouls))
    return "\n".join(lines)
