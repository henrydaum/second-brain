"""How the mock decides what to say. Pure: no SDK; the only state (earlier requests, errors
already raised) is handed in by plugin.py.

What the mock reads is the person's last message (context notes skipped):

    "say <text>"                 the text, streamed word by word
    "use <tool> [args {json}]"   a call to that tool (it need not be offered)
    a tool named in the text     a call to it: its exact name (tools__list_files), its method name
                                 (list_files) or its verb ("list", "read", "search", ...); args from
                                 "args {json}" or a quoted 'text' (to path, else the first text parameter)
    "A then B"                   a plan: the calls of A; after their results, the calls of B; then an answer
    "A and B"                    two calls in one batch (in parallel)
    "fail rate_limit|auth|context"   that error, once for this request
    anything else                "mock: <the text>"

After the last planned calls have answered, the reply quotes what the tools said. A request
whose system message asks to "summarize" (compaction) gets a short reply, as from a real model.
"""

import json
import re
import secrets
import time

PAUSE = 0.02                                   # seconds between streamed pieces
CHARS_PER_TOKEN = 4
MODELS = [
    {"id": "mock-small", "context": 8000},
    {"id": "mock-large", "context": 200000},
    {"id": "mock-thinker", "context": 32000, "reasons": True},
]
ALIASES = {"mock-1": "mock-small", "": "mock-small"}   # the old model name still works
CONTEXT_NOTE = "<context>"

USE = re.compile(r"\buse\s+([\w.]+)")
SAY = re.compile(r"\bsay\s+(.+)")                  # mid-text (a transcript): to the end of that line
SAY_STEP = re.compile(r"^\W*(?:please\s+|and\s+|finally\s+)?say\s+(.+)$", re.DOTALL | re.IGNORECASE)
ARGS = re.compile(r"\bargs\s+(\{.*)", re.DOTALL)
FAIL = re.compile(r"\bfail\s+(rate_limit|auth|context)\b")
QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")
WORD = re.compile(r"[A-Za-z][\w.]*")
FAILURES = {
    "rate_limit": ("mock: rate limited (asked for in the message); try again", "rate_limited", True),
    "auth": ("mock: the key was refused (asked for in the message)", "auth", False),
    "context": ("mock: the conversation is too long for the model (asked for in the message)", "context_limit", False),
}
PREFERRED = ("path", "pattern", "query", "command", "name", "prompt", "text")
SUMMARY_CHARS = 160                            # how much of each tool result the answer quotes, and of a summary
SUMMARIZE = re.compile(r"\s*summari[sz]e\b", re.IGNORECASE)


class MockFailure(Exception):
    """An error the mock was asked to raise (or a real context overflow); plugin.py turns it into sdk.Failed."""

    def __init__(self, message, code, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


# --- reading the request -----------------------------------------------------------------------

def model_info(model):
    """The model's entry in MODELS (an unknown or old name counts as mock-small)."""
    name = ALIASES.get(model, model)
    for m in MODELS:
        if m["id"] == name:
            return m
    return MODELS[0]


def last_user_index(messages):
    """The index of the person's last message: role "user", not a context note; -1 if none."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "user" and not str(m.get("content") or "").startswith(CONTEXT_NOTE):
            return i
    return -1


def last_user_text(messages):
    """The content of the person's last message (context notes skipped), or ""."""
    i = last_user_index(messages)
    return str(messages[i].get("content") or "") if i >= 0 else ""


def parse_args(text):
    """The JSON object after "args " in the text, or None (bad JSON counts as none)."""
    found = ARGS.search(text)
    if not found:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(found.group(1))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def message_chars(m):
    """The characters a message costs: its content and its tool calls."""
    n = len(str(m.get("content") or ""))
    if m.get("tool_calls"):
        n += len(json.dumps(m["tool_calls"], ensure_ascii=False, default=str))
    return n


def tokens_of(chars):
    """A rough token count: characters over four, rounded up."""
    return -(-chars // CHARS_PER_TOKEN)


def prompt_text(messages):
    """The request's messages as one string, for the prefix-cache stand-in."""
    return json.dumps([m for m in messages if isinstance(m, dict)], ensure_ascii=False, sort_keys=True, default=str)


def common_prefix(a, b):
    """The length of the longest common prefix of two strings."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# --- splitting the text into a plan ------------------------------------------------------------

def split_words(text, word):
    """Split text at a separating word ("then", "and") outside quotes and {json}.

    Args:
        text: The text to split.
        word: The separator, matched as a whole word, any case.

    Returns:
        The pieces, stripped (empty ones dropped).
    """
    pieces, start, depth, quote, i = [], 0, 0, None, 0
    low = text.lower()
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'" and (i == 0 or not text[i - 1].isalnum()):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif (depth == 0 and low.startswith(word, i) and (i == 0 or not text[i - 1].isalnum())
              and (i + len(word) == len(text) or not text[i + len(word)].isalnum())):
            pieces.append(text[start:i])
            start = i = i + len(word)
            continue
        i += 1
    pieces.append(text[start:])
    return [p.strip(" ,;.") for p in pieces if p.strip(" ,;.")]


def plain_words(text):
    """The lowercase words of a piece of text, leaving out quoted strings and "args {...}"."""
    found = ARGS.search(text)
    if found:
        text = text[:found.start()]
    text = QUOTED.sub(" ", text)
    return [w.lower().rstrip(".") for w in WORD.findall(text)]


def method_of(name):
    """A tool's method name: tools__list_files -> list_files, tools.list_files -> list_files."""
    return re.split(r"__|\.", name)[-1]


def find_tool(piece, tools):
    """The offered tool a piece of text names, or None.

    Args:
        piece: One part of the person's text.
        tools: The offered tools, [{"name", "description", "parameters"}].

    Returns:
        The tool dict; exact names beat method names, which beat verbs. Among verbs the tool
        whose other name parts also appear wins, then the first by name.
    """
    words = plain_words(piece)
    wordset = set(words) | {w[:-1] for w in words if w.endswith("s")}
    for t in tools:
        if t["name"].lower() in wordset:
            return t
    for t in tools:
        if method_of(t["name"]).lower() in wordset:
            return t
    best, best_score = None, 0
    for t in sorted(tools, key=lambda t: t["name"]):
        parts = method_of(t["name"]).lower().split("_")
        desc = WORD.findall(str(t.get("description") or ""))
        verbs = {parts[0]} | ({desc[0].lower()} if desc else set())
        if not verbs & wordset:
            continue
        score = 1 + sum(1 for p in parts[1:] if p in wordset)
        if score > best_score:
            best, best_score = t, score
    return best


def infer_args(piece, tool):
    """Arguments for a call: "args {json}" when given, else a quoted text put where it fits:
    the first required text parameter, else path / pattern / query / ..., else the first text one.

    Args:
        piece: The part of the text that names the tool.
        tool: The tool dict, or None for a tool that was not offered.

    Returns:
        A dict of arguments ({} when nothing fits).
    """
    given = parse_args(piece)
    if given is not None:
        return given
    if tool is None:
        return {}
    quoted = QUOTED.search(piece)
    if quoted:
        value = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
    else:                                          # an unquoted file name: "read notes/today.md"
        named = re.search(r"(?<![\w/.])((?:[\w.-]+/)*[\w-]+\.\w+)", piece)
        if not named:
            return {}
        value = named.group(1)
    schema = tool.get("parameters") or {}
    props = schema.get("properties") or {}
    texts = [k for k, v in props.items() if isinstance(v, dict) and v.get("type") in ("string", None)
             or (isinstance(v, dict) and "string" in str(v.get("type", "")))]
    required = [k for k in schema.get("required") or [] if k in texts]
    if required:
        return {required[0]: value}
    for name in PREFERRED:
        if name in texts:
            return {name: value}
    return {texts[0]: value} if texts else {}


def calls_in(step, tools):
    """The tool calls one step of a plan makes: one per "and"-part that names a tool."""
    calls = []
    for part in split_words(step, "and"):
        if SAY_STEP.match(part):
            continue
        use = USE.search(part)
        if use:                                      # "use X ..." - the old way; X need not be offered
            name = use.group(1)
            tool = next((t for t in tools if t["name"] == name), None)
            calls.append(new_call(name, infer_args(part, tool) if tool else (parse_args(part) or {})))
            continue
        tool = find_tool(part, tools)
        if tool:
            calls.append(new_call(tool["name"], infer_args(part, tool)))
    return calls


def new_call(name, args):
    """A tool call dict with a fresh id."""
    return {"id": "call_" + secrets.token_hex(4), "name": name, "args": args}


def plan(text, tools):
    """Read the person's text as a plan.

    Args:
        text: The person's last message.
        tools: The offered tools.

    Returns:
        (batches, closing): batches is a list of tool-call lists, one per step; closing is the
        text of a trailing "say ..." step, or None. ([], None) when the text names no tool.
    """
    if SAY_STEP.match(text):
        return [], None
    batches, closing = [], None
    steps = split_words(text, "then")
    for i, step in enumerate(steps):
        say = SAY_STEP.match(step)
        if say and batches:                          # "... then say X": X closes the turn (the rest too)
            closing = " ".join([say.group(1)] + steps[i + 1:]).strip()
            break
        calls = calls_in(step, tools)
        if not calls:
            if not batches:
                return [], None                      # the first step names no tool: not a plan
            continue
        batches.append(calls)
    return batches, closing


def tool_results(messages, start):
    """The tool answers after the person's message, as (tool name, content) pairs."""
    names = {}
    out = []
    for m in messages[start + 1:]:
        if not isinstance(m, dict):
            continue
        for c in m.get("tool_calls") or []:
            if isinstance(c, dict):
                names[c.get("id")] = c.get("name") or (c.get("function") or {}).get("name") or "a tool"
        if m.get("role") == "tool":
            out.append((names.get(m.get("tool_call_id"), "a tool"), str(m.get("content") or "")))
    return out


def rounds_since(messages, start):
    """How many times the model has called tools since the person's message."""
    return sum(1 for m in messages[start + 1:] if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"))


def summary(results):
    """A short answer that quotes each tool's result."""
    parts = []
    for name, content in results:
        quoted = " ".join(content.split())
        if len(quoted) > SUMMARY_CHARS:
            quoted = quoted[:SUMMARY_CHARS - 3] + "..."
        parts.append(f'{method_of(name)} said "{quoted}"')
    return "mock: " + "; ".join(parts) if parts else "mock: done"


# --- the reply ---------------------------------------------------------------------------------

def pieces(text):
    """Word-sized pieces of a text, each but the last keeping its following space."""
    words = text.split(" ")
    return [w + " " for w in words[:-1]] + [words[-1]] if words else []


def reasoning_for(text, batches, done_rounds):
    """What the thinking model 'thinks' before it answers: a few short lines."""
    head = " ".join(text.split()[:8]) or "(nothing)"
    lines = [f"The person wrote: {head}."]
    if batches and done_rounds < len(batches):
        names = ", ".join(method_of(c["name"]) for c in batches[done_rounds])
        lines.append(f"Step {done_rounds + 1} of {len(batches)}: call {names}.")
    elif batches:
        lines.append("The tools have answered; I will sum up what they said.")
    else:
        lines.append("No tool is needed; I will answer directly.")
    return lines


def reply(request, seen=None, failed=None, sleep=time.sleep):
    """Yield the events for one request.

    Args:
        request: {"model", "messages", "tools", "params"}.
        seen: A list of earlier requests' prompt texts (newest last), for cached_tokens; this
            request's text is appended. None: no cache.
        failed: A set of request keys whose asked-for error was already raised; None: always raise.
        sleep: The pause between streamed pieces.

    Raises:
        MockFailure: an asked-for error ("fail ..."), or a real context overflow.
    """
    messages = [m for m in request.get("messages") or [] if isinstance(m, dict)]
    tools = [t for t in request.get("tools") or [] if isinstance(t, dict) and t.get("name")]
    model = str(request.get("model") or "mock-small")
    info = model_info(model)
    start = last_user_index(messages)
    text = last_user_text(messages)

    chars = sum(message_chars(m) for m in messages)
    input_tokens = tokens_of(chars)
    if input_tokens > info["context"]:
        raise MockFailure(f"mock: {input_tokens} tokens is more than {info['id']}'s context of {info['context']}",
                          "context_limit")
    asked = FAIL.search(text)
    if asked:
        key = (info["id"], len(messages), text)
        if failed is None or key not in failed:
            if failed is not None:
                failed.add(key)
            message, code, retryable = FAILURES[asked.group(1)]
            raise MockFailure(message, code, retryable)
        text = (text[:asked.start()] + text[asked.end():]).strip()

    cached = 0
    if seen is not None:
        now = prompt_text(messages)
        cached = tokens_of(max((common_prefix(now, old) for old in seen), default=0)) if seen else 0
        cached = min(cached, input_tokens)
        seen.append(now)

    batches, closing = plan(text, tools)
    done_rounds = rounds_since(messages, start) if start >= 0 else 0
    reasoning = ""
    if info.get("reasons"):
        lines = reasoning_for(text, batches, done_rounds)
        for i, line in enumerate(lines):
            if i:
                sleep(PAUSE)
            yield {"type": "reasoning", "delta": line + ("\n" if i < len(lines) - 1 else "")}
        reasoning = "\n".join(lines)

    if batches and done_rounds < len(batches):
        calls = batches[done_rounds]
        for c in calls:
            yield dict(c, type="tool_call")
        out = sum(len(c["name"]) + len(json.dumps(c["args"], ensure_ascii=False)) for c in calls) + len(reasoning)
        yield done("", reasoning, calls, input_tokens, tokens_of(out), cached, model, "tool_calls")
        return

    results = tool_results(messages, start)
    if batches or results:                           # the plan is done (or tools answered): sum up
        full = closing if closing is not None else summary(results)
    else:
        say = SAY_STEP.match(text) or SAY.search(text)
        full = " ".join(say.group(1).split()) if say else f"mock: {text}"
        if any(m.get("role") == "system" and SUMMARIZE.match(str(m.get("content") or "")) for m in messages):
            full = full if len(full) <= SUMMARY_CHARS else full[:SUMMARY_CHARS - 3] + "..."   # a summary is short
    for i, piece in enumerate(pieces(full)):
        if i:
            sleep(PAUSE)
        yield {"type": "text", "delta": piece}
    yield done(full, reasoning, [], input_tokens, tokens_of(len(full) + len(reasoning)), cached, model, "end")


def done(text, reasoning, calls, input_tokens, output_tokens, cached, model, stop):
    """The closing event."""
    return {"type": "done", "text": text, "reasoning": reasoning, "tool_calls": calls,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "cached_tokens": cached},
            "model": model, "stop": stop}
