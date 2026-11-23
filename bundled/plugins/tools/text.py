"""Text helpers for the tools: line windows and output caps."""


def window(text: str, start: int = 1, end: int | None = None) -> str:
    """Lines start..end (1-based, inclusive) of text; the whole text when they cover it.
    A window that leaves lines out begins with a note saying which lines it holds."""
    lines = text.splitlines(keepends=True)
    total = len(lines)
    if start == 1 and (end is None or end >= total):
        return text
    if start > total:
        return f"[the file has {total} line(s); nothing from line {start} on]"
    last = total if end is None else min(end, total)
    body = "".join(lines[start - 1:last])
    return f"[lines {start}-{last} of {total}]\n{body}"


def under(path: str, root: str) -> str:
    """path relative to root (both as the floor wrote them), or path itself when it is not below root."""
    root = root.rstrip("/\\")
    if path == root:
        return "."
    for sep in ("/", "\\"):
        if path.startswith(root + sep):
            return path[len(root) + 1:]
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
