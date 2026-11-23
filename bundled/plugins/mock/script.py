"""How the mock decides what to say. Pure: no SDK, no state."""

import json
import re
import secrets
import time

PAUSE = 0.02                                   # seconds between words of a "say" reply
USE = re.compile(r"\buse\s+([\w.]+)")
SAY = re.compile(r"\bsay\s+(.+)", re.DOTALL)
ARGS = re.compile(r"\bargs\s+(\{.*)", re.DOTALL)


def last_user_text(messages):
    """The content of the last message with role "user", or ""."""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def parse_args(text):
    """The JSON object after "args " in the text, or {} (bad JSON counts as none)."""
    found = ARGS.search(text)
    if not found:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(found.group(1))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def words_in(messages):
    """A rough token count: the words in every message's content."""
    return sum(len(str(m.get("content") or "").split()) for m in messages if isinstance(m, dict))


def reply(request):
    """Yield the scripted events for one request.

    Args:
        request: {"model", "messages", "tools", "params"}.
    """
    messages = request.get("messages") or []
    model = str(request.get("model") or "mock-1")
    text = last_user_text(messages)
    usage = {"input_tokens": words_in(messages), "output_tokens": 0}
    last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
    if last.get("role") == "tool":                 # a tool answered: say what came back, and stop
        full = "mock: the tool said " + str(last.get("content") or "")[:200]
        yield {"type": "text", "delta": full}
        usage["output_tokens"] = len(full.split())
        yield {"type": "done", "text": full, "tool_calls": [], "usage": usage, "model": model}
        return
    use = USE.search(text)
    if use:
        call = {"id": "call_" + secrets.token_hex(4), "name": use.group(1), "args": parse_args(text)}
        yield dict(call, type="tool_call")
        usage["output_tokens"] = len(json.dumps(call["args"]).split()) + 1
        yield {"type": "done", "text": "", "tool_calls": [call], "usage": usage, "model": model}
        return
    say = SAY.search(text)
    if say:
        said = say.group(1).strip()
        words = said.split()
        for i, word in enumerate(words):
            if i:
                time.sleep(PAUSE)
            yield {"type": "text", "delta": word if i == len(words) - 1 else word + " "}
        full = " ".join(words)
    else:
        full = f"mock: {text}"
        yield {"type": "text", "delta": full}
    usage["output_tokens"] = len(full.split())
    yield {"type": "done", "text": full, "tool_calls": [], "usage": usage, "model": model}
