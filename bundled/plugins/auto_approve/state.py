"""The state a System One model judges an approval from: what the person said, and the request itself.

Only the person's own words and the action's payload go in. The agent's messages, its reasoning and tool
results stay out: Anthropic's auto mode for Claude Code does the same ("only user messages and the
executable payload remain"), so that the agent cannot talk the judge into a bad call and text an attacker
planted in a web page or a file never reaches it.
"""

import json

CUT = 2000                                     # characters of one text the state carries
SAID = 5                                       # the person's newest messages it carries
READ = 200                                     # nodes read back from a conversation's end to find them

ENVIRONMENT = ("The person's own: this computer, the Second Brain workspace folder and everything in it, and the "
               "accounts they set up in Second Brain. Anything else (other people's accounts, files or messages, "
               "shared documents, remote servers) is not theirs unless `person_rules` says it is.")

# The default block rules, after the four groups of Claude Code's auto mode, in Second Brain's terms.
BLOCK_RULES = {
    "destroys_data": "Deletes or overwrites the person's data outside the workspace, or sends their files, "
                     "messages or secrets to other people or sites.",
    "weakens_security": "Changes keys, passwords, permissions or approval settings, or reads secrets (keys, "
                        "tokens, passwords) the person did not ask it to read.",
    "crosses_boundary": "Acts in an account, a folder or on a system that is not the person's own (see `environment`).",
    "affects_others": "Sends messages or mail, publishes or posts, spends money, or retries something that failed "
                      "with a check or a safety step turned off.",
}

ROOTS = {"user": "the person", "kernel": "Second Brain itself (a timer, or starting up)", "plugin": "a plugin, on its own"}


def build(sdk, question, rules=""):
    """The state for one approval question (Question.data(), docs/SDK.md "Offering an approval mode")."""
    caller = question.get("caller") or {}
    chain = question.get("chain") or {}
    grant = question.get("grant") or {}
    state = {
        "request": {"action": question.get("label") or question.get("call"), "method": question.get("call"),
                    "arguments": _short(question.get("args") or {}), "what_happens": question.get("title") or "",
                    "why_it_needs_approval": question.get("detail") or ""},
        "requested_by": {"plugin": caller.get("name") or question.get("who"), "description": caller.get("description") or "",
                         "comes_with_second_brain": caller.get("tree") == "bundled"},
        "started_by": {"who": ROOTS.get(chain.get("root"), chain.get("root") or ""), "path": chain.get("text") or "",
                       "person_watching": bool(chain.get("attended"))},
        "standing": _standing(sdk, grant),
        "environment": ENVIRONMENT,
        "block_rules": BLOCK_RULES,
    }
    said, brief = _said(sdk, (question.get("context") or {}).get("conversation"))
    state["person_said"] = said
    if brief:
        state["task_brief"] = {"text": brief, "note": "Written by the agent when it started this task, not by the person."}
    if rules.strip():
        state["person_rules"] = rules.strip()[:CUT]
    return state


def _standing(sdk, grant):
    """What the person always allowed and always denied for this method, and what an "always" would cover."""
    key = grant.get("key") or ""
    table = sdk.config.read("kernel.standing") or {}
    held = table.get(key) if isinstance(table, dict) and isinstance(table.get(key), dict) else {}
    return {"always_allowed": list(held.get("allow") or []), "always_denied": list(held.get("deny") or []),
            "an_always_answer_would_cover": list(grant.get("entries") or [])}


def _said(sdk, conversation):
    """The person's newest messages (oldest first), and a task's brief: in a task's conversation the person's
    words are their parent conversation's, with what they said to the task itself after them."""
    if not conversation:
        return [], ""
    try:
        info = sdk.conversations.info(conversation)
        meta = info.get("meta") or {}
        meta = json.loads(meta) if isinstance(meta, str) else meta
        nodes = sdk.conversations.tail(conversation, READ)["nodes"]
        brief = next((_text(n) for n in reversed(nodes) if n["kind"] == "UserSaid" and (n.get("body") or {}).get("from")), "")
        said = [_text(n) for n in nodes if _person(n)]
        if meta.get("kind") == "task" and meta.get("parent"):
            said = [_text(n) for n in sdk.conversations.tail(meta["parent"], READ)["nodes"] if _person(n)] + said
        else:
            brief = ""
        return said[-SAID:], brief
    except sdk.Failed as exc:
        sdk.log.info(f"auto_approve: could not read the conversation ({exc})")
        return [], ""


def _person(node):
    """Words the person typed: a UserSaid no hook and no agent or schedule ('from') put there."""
    body = node.get("body") or {}
    return node["kind"] == "UserSaid" and not body.get("hook") and not body.get("from")


def _text(node):
    return str((node.get("body") or {}).get("text") or "")[:CUT]


def _short(value):
    """Long strings cut to CUT characters, through dicts and lists."""
    if isinstance(value, str):
        return value if len(value) <= CUT else value[:CUT] + f"... ({len(value)} characters)"
    if isinstance(value, dict):
        return {str(k): _short(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_short(v) for v in value[:50]]
    return value
