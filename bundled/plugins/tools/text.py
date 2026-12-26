"""Text helpers for the tools: line windows, numbered views, markdown sections and output caps."""

import re

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
PASTED_PREFIX = re.compile(r"^\s*\d+\s*[|:]\s?")


def window(text: str, start: int = 1, end: int | None = None) -> str:
    """Lines start..end (1-based, inclusive) of text; the whole text when they cover it.

    A window that leaves lines out begins with a note saying which lines it holds.

    Args:
        text: The whole text.
        start: The first line, counted from 1.
        end: The last line (inclusive), or None for the rest.
    """
    return view(text, start, end, numbers=False, cap=None)


def view(text: str, start: int = 1, end: int | None = None, numbers: bool = True,
         cap: int | None = 20000) -> str:
    """Lines start..end of text, numbered or raw, cut at a line boundary once cap characters are reached.

    A view that leaves lines out (a window, or a cut) begins with "[lines a-b of N]"; a cut
    ends with a note naming the start= that continues it.

    Args:
        text: The whole text.
        start: The first line, counted from 1.
        end: The last line (inclusive), or None for the rest.
        numbers: Whether to put "  12| " before each line.
        cap: At most this many characters of lines; None for no cap.
    """
    lines = text.splitlines(keepends=True)
    total = len(lines)
    if total == 0:
        return "(empty file)"
    if start > total:
        return f"[the file has {total} line(s); nothing from line {start} on]"
    last = total if end is None else min(end, total)
    width = max(4, len(str(last)))
    out, used, shown = [], 0, start - 1
    long_line = ""
    for n in range(start, last + 1):
        line = lines[n - 1]
        piece = f"{n:>{width}}| {line}" if numbers else line
        if cap is not None and used + len(piece) > cap:
            if not out:                                        # one line longer than the cap: show its head
                piece = piece[:cap] + "\n"
                long_line = f"line {n} is {len(line)} characters long; only its first part is shown"
                out.append(piece)
                shown = n
            break
        out.append(piece)
        used += len(piece)
        shown = n
    body = "".join(out)
    if numbers and body and not body.endswith("\n"):
        body += "\n"
    if start == 1 and shown == total and not long_line:
        return body
    head = f"[lines {start}-{shown} of {total}]\n"
    if shown < last or long_line:
        reason = long_line or f"cut at {cap} characters"
        nxt = shown + 1
        tail = (f"[{reason}; continue with start={nxt}]" if nxt <= total
                else f"[{reason}]")
        if not body.endswith("\n"):
            body += "\n"
        return head + body + tail
    return head + body


def pasted_prefixes(old: str) -> bool:
    """Whether every non-blank line of old starts with a line number like "12| " or "12: "."""
    lines = [ln for ln in old.splitlines() if ln.strip()]
    return bool(lines) and all(PASTED_PREFIX.match(ln) for ln in lines)


def looks_binary(head: bytes) -> bool:
    """Whether the first bytes of a file look like something other than UTF-8 text.

    Args:
        head: Up to a few KB from the start of the file.
    """
    if b"\x00" in head:
        return True
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.start < len(head) - 3                      # a character cut at the end of the sample is fine
    return False


def under(path: str, root: str) -> str:
    """path relative to root (both as the kernel wrote them), or path itself when it is not below root."""
    root = root.rstrip("/\\")
    if path == root:
        return "."
    for sep in ("/", "\\"):
        if path.startswith(root + sep):
            rel = path[len(root) + 1:]
            return rel.replace("\\", "/") if "\\" in root else rel     # a Windows path: show one separator
    return path


def cap_output(text: str, limit: int) -> str:
    """text, or its head and tail with a note in between when it is longer than limit characters."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    cut = len(text) - head - tail
    return (text[:head] + f"\n[... {cut} characters cut: the output was {len(text)} characters, "
            f"{limit} are shown ...]\n" + text[-tail:])


def cap_head(text: str, limit: int, hint: str) -> str:
    """text, or its first lines up to limit characters and a note saying how to narrow it.

    Args:
        text: The whole answer.
        limit: The most characters to return (the note comes on top).
        hint: What to do to see the rest, e.g. 'pass name= for one section'.
    """
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    cut = cut if cut > 0 else limit
    return text[:cut] + f"\n[cut: {len(text)} characters in all, the first {cut} shown; {hint}]"


# --- markdown sections ------------------------------------------------------------------

def sections(text: str) -> list[dict]:
    """The headings of a markdown text, in order, skipping lines inside code fences.

    Args:
        text: The markdown.

    Returns:
        [{"number", "level", "title", "line", "own_end", "end"}]: line is the heading's index in
        text.splitlines(); own_end is where its own text stops (the next heading); end is where
        it stops with its subsections (the next heading at its level or above).
    """
    lines = text.splitlines()
    found, fenced = [], False
    for i, line in enumerate(lines):
        if FENCE.match(line):
            fenced = not fenced
            continue
        m = None if fenced else HEADING.match(line)
        if m:
            found.append({"level": len(m.group(1)), "title": m.group(2).strip(), "line": i})
    for k, s in enumerate(found):
        s["number"] = k + 1
        s["own_end"] = found[k + 1]["line"] if k + 1 < len(found) else len(lines)
        s["end"] = next((t["line"] for t in found[k + 1:] if t["level"] <= s["level"]), len(lines))
    return found


def plain(title: str) -> str:
    """A heading reduced for matching: lowercase, no backticks or marks, single spaces."""
    return " ".join(re.sub(r"[`*_#]", "", title).lower().split())


def find_section(found: list[dict], name: str) -> list[dict]:
    """The sections a name picks: its number, an exact title, or else every title containing it. A number picks the
    heading that carries it too ("10. Limits"): the docs name their sections that way."""
    key = plain(name)
    if key.isdigit():
        return [s for s in found if s["number"] == int(key) or s["title"].startswith(f"{key}. ")]
    exact = [s for s in found if plain(s["title"]) == key]
    if exact:
        return exact[:1]
    return [s for s in found if key and key in plain(s["title"])]


def contents(found: list[dict]) -> str:
    """A table of contents, one numbered line per section, indented by level."""
    top = min((s["level"] for s in found), default=1)
    out = []
    for s in found:
        pad = "  " * (s["level"] - top)
        out.append(f"{pad}{s['number']}. {s['title']}")
    return "\n".join(out)


def section_text(text: str, s: dict, found: list[dict], limit: int) -> str:
    """One section's text: with its subsections when they fit in limit, else its own part
    and the list of its subsections."""
    lines = text.splitlines()
    whole = "\n".join(lines[s["line"]:s["end"]]).strip("\n")
    if len(whole) <= limit or s["own_end"] == s["end"]:
        return whole
    own = "\n".join(lines[s["line"]:s["own_end"]]).strip("\n")
    subs = [t for t in found if s["line"] < t["line"] < s["end"]]
    listing = "\n".join(f"  {t['number']}. {t['title']}" for t in subs)
    return (own + f"\n\n[with its subsections this section is {len(whole)} characters; "
            f"ask for one of them by number or title:]\n" + listing)
