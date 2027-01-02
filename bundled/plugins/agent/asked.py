"""What the person asked for in a chat, for the auto approval mode (the agent's auto intent, docs/SDK.md):

  [{"when": "2 hours ago", "agent_asked": the question it answers, if any, "said": the words}], the newest last

In a scheduled job's chat the same is under the job's name. A task's chat has its parent's words too. What an agent said
itself, a task's brief, is given apart ("part_of"): it says what the work is a step of, never that it was asked for. So is
the tool call that led to the request (step).
"""

import json
import time

from .compose import model_name

MOST = 30                   # how many messages back
IN_ALL = 12000              # characters of them together, the newest kept
ONE = 2000                  # characters of one message: its start and its end
NEAR = 100                  # nodes back a running tool call is looked for
CODE = 8000                 # characters of a tool call's arguments, which may be code
QUESTION = 500              # characters of what the agent asked, from its end
AGES = ((86400, "day"), (3600, "hour"), (60, "minute"))


def asked_for(sdk, conversation) -> dict:
    """{"asked_for": ..., "part_of": ..., when an agent gave the work}. Fails when the chat cannot be read."""
    info = sdk.conversations.info(conversation)
    meta, heard = info["meta"], sdk.conversations.said(conversation, MOST)
    if meta.get("kind") == "task" and meta.get("parent") and not info["forked_at"] \
            and not any(m["from"] == "schedule" for m in heard):
        try:                                                  # (a fork holds them already)
            heard = sorted(sdk.conversations.said(meta["parent"], MOST) + heard, key=lambda m: m["at"])
        except sdk.Failed as exc:
            if exc.code != "not_found":                       # (deleted since: what was said here is left)
                raise
    agents = [m for m in heard if m["from"] == "agent" and not m["node"]]   # an agent's own words: a task's brief
    theirs = [m for m in heard if m["from"] != "agent" or m["node"] and meta.get("node")]     # (another computer's agent
    out, size = [], 0                                         # speaks in the chat kept for it. Elsewhere it only answers)
    for m in reversed(theirs[-MOST:]):
        said = m["text"] if len(m["text"]) <= ONE else f"{m['text'][:ONE * 2 // 3]} (...) {m['text'][-ONE // 3:]}"
        size += len(said)
        if out and size > IN_ALL:
            break
        asks = m["after"][-QUESTION:] if "?" in m["after"][-QUESTION:] else ""
        out.append({"when": _ago(time.time() - m["at"]), **({"from": f"the agent on {m['node']}, another computer of the person's"}
                                                            if m["node"] else {}),
                    **({"agent_asked": asks} if asks else {}), "said": said})
    out.reverse()
    if any(m["from"] == "schedule" for m in theirs):
        return {"asked_for": {"scheduled_job": f"{info['title']}. The person set it up, and nobody is at the computer.",
                              "its_instruction": out}}
    return {"asked_for": out or "The person said nothing in this chat: an agent started it by itself.",
            **({"part_of": f"a task an agent gave itself: {agents[-1]['text'][:ONE]}"} if agents else {})}


def step(sdk, conversation, call, request) -> dict:
    """{"step": the agent's tool call that led to a request}: the tool, what it says it does, and its arguments. It tells why a
    request that says little by itself is made. {} when the request is that call, or it is not found."""
    called = next((n["body"] for n in reversed(sdk.conversations.tail(conversation, NEAR)["nodes"]) if n["id"] == call), None)
    if not called:
        return {}
    # By the name the model used: mostly the method alone ("read_file"), which a tool that ships with the app has first.
    found = [m for m in sdk.kinds.list("tool") if called["tool"] in (m["method"], model_name(m["name"]))]
    tool = next((m for m in found if m["tree"] == "bundled"), found[0] if found else {})     # {}: it stopped since
    name, doc = tool.get("name") or called["tool"], tool.get("doc") or ""
    if name == request:
        return {}
    told = json.dumps(sdk.config.hide(called.get("args") or {}), ensure_ascii=False, default=str)
    return {"step": {"step": name, "does": " ".join(doc.split("\n\n")[0].split())[:400],
                     "arguments": told if len(told) <= CODE else f"{told[:CODE]}... (cut)"}}


def _ago(seconds) -> str:
    for size, word in AGES:
        if seconds >= size:
            n = int(seconds // size)
            return "yesterday" if word == "day" and n == 1 else f"{n} {word}{'s' if n > 1 else ''} ago"
    return "just now"
