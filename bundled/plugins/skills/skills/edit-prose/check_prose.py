"""Check prose for what the edit-prose skill removes: the marks of machine-written text (semicolons, dashes,
arrows, separator dots and pipes, emojis), Strunk's wordy phrases, White's qualifiers, maybe-passive verbs and long
sentences.

Run it from run_python with the skill's folder (the one use_skill names):

    sdk.scripts.run(folder + "/check_prose.py", path="draft.md")["value"]
    sdk.scripts.run(folder + "/check_prose.py", text="Some words to check.")["value"]

It answers a report, one finding per line, grouped by kind. A finding is a place to look, not an order: read the
sentence and decide. Code blocks, inline code, addresses and HTML entities are skipped.
"""

import re

SHOWN = 25                       # findings shown per kind
LONG = 35                        # words in a sentence before it is called long

MARKS = [
    (r";", "semicolon: make two sentences, or use a comma or a colon"),
    (r"\u2014|\u2013| -- |(?<=\S) - (?=\S)", "dash: use a comma, a colon, parentheses or a new sentence"),
    (r"->|=>|<-|[\u2190-\u21ff\u27f5-\u27ff]", "arrow: say it in words (becomes, then, leads to)"),
    (r"[\u00b7\u2022\u2219\u25aa\u25cf]", "dot as a separator or bullet: a comma, or a real list"),
    (r"\|", "pipe as a separator: commas, or a sentence"),
    (r"[\U0001F000-\U0001FAFF\u2600-\u27bf\u2b50\u2b55\u2705\u274c\ufe0f]", "emoji or symbol: say it in words"),
]

WORDY = [
    (r"\bthe question as to whether\b", "whether"),
    (r"\bthere is no doubt but that\b", "doubtless, no doubt"),
    (r"\b(owing|due) to the fact that\b", "because, since"),
    (r"\b(in spite|despite) of the fact that\b|\bdespite the fact that\b", "although, though"),
    (r"\bcall your attention to the fact that\b", "remind you"),
    (r"\bthe fact that\b", "rewrite without it ('his failure', not 'the fact that he failed')"),
    (r"\bfor \w+ purposes\b", "cut 'purposes' ('used for fuel')"),
    (r"\bin an? \w+ (manner|fashion|way)\b", "an adverb ('hastily', not 'in a hasty manner')"),
    (r"\bin order to\b", "to"),
    (r"\bin order for\b", "for"),
    (r"\bat (this|that) point in time\b|\bat the present time\b", "now, then"),
    (r"\bin the event that\b", "if"),
    (r"\bis able to\b|\bhas the ability to\b", "can"),
    (r"\b(with|in) (regard|respect) to\b|\bin regards? to\b", "about, on"),
    (r"\bin terms of\b", "name the relation"),
    (r"\bfor the purpose of\b", "to, for"),
    (r"\bprior to\b", "before"),
    (r"\bsubsequent to\b", "after"),
    (r"\bin the process of\b", "cut it"),
    (r"\beach and every\b", "each, every"),
    (r"\bfirst and foremost\b", "first"),
    (r"\ba (large |great |small )?number of\b", "many, some, several, or the number"),
    (r"\bthe majority of\b", "most"),
    (r"\bwhether or not\b", "whether (usually)"),
    (r"\bwhen it comes to\b", "cut it, or 'in', 'for'"),
    (r"\bthere (is|are|was|were) \w+ (who|that|which)\b", "start with the subject ('Many people think', not 'There are many people who think')"),
    (r"\b(utilize|utilise)s?\b|\butilization\b", "use"),
    (r"\bfacilitates?\b", "help, make easier"),
    (r"\bfinalizes?\b", "finish"),
    (r"\bimpactful\b", "say what the effect is"),
    (r"\bcommence[sd]?\b", "begin, start"),
    (r"\bendeavou?r\b", "try"),
]

QUALIFIERS = ("very rather quite pretty somewhat fairly extremely incredibly truly really basically actually "
              "simply literally totally highly deeply").split()

PASSIVE = re.compile(r"\b(am|is|are|was|were|be|been|being)\s+(\w+ly\s+)?(\w+ed|\w+en|made|done|built|known|"
                     r"seen|given|taken|found|held|told|kept|left|put|set|shown|written|sent|paid|led|said|"
                     r"thought|brought|bought|caught|taught|felt|met|won|chosen|drawn)\b(\s+by\b)?", re.I)


def main(sdk, path: str = "", text: str = "") -> str:
    if path:
        text = sdk.fs.read(path)
    if not text.strip():
        return "Nothing to check: give path= or text=."
    lines = plain_lines(text)
    found = {"Marks": [], "Wordy": [], "Qualifiers": [], "Maybe passive": [], "Long sentences": []}
    for n, line in enumerate(lines, 1):
        for pattern, why in MARKS:
            if pattern == r"\|" and line.lstrip().startswith("|"):
                continue                              # a Markdown table's row
            for m in re.finditer(pattern, line):
                found["Marks"].append(at(n, line, m, why))
        taken = []                                    # "owing to the fact that" once, not also as "the fact that"
        for pattern, fix in WORDY:
            for m in re.finditer(pattern, line, re.I):
                if not any(a < m.end() and m.start() < b for a, b in taken):
                    taken.append(m.span())
                    found["Wordy"].append(at(n, line, m, fix))
        for m in re.finditer(r"[A-Za-z][A-Za-z'-]*", line):
            word = m.group().lower()
            if word in QUALIFIERS and not (word == "rather" and line[m.end():].lstrip().lower().startswith("than")):
                found["Qualifiers"].append(at(n, line, m, "cut it, or find a stronger word"))
        for m in PASSIVE.finditer(line):
            found["Maybe passive"].append(at(n, line, m, "put the doer first, if there is one"))
    for n, sentence in sentences(lines):
        words = len(sentence.split())
        if words > LONG:
            found["Long sentences"].append(f"  line {n}: {words} words: \"{clip(sentence, 70)}\"")
    words = sum(len(line.split()) for line in lines)
    count = len(list(sentences(lines)))
    out = [f"{path or 'The text'}: {words} words, {count} sentences"
           + (f", {round(words / count)} words a sentence on average." if count else ".")]
    total = 0
    for kind, items in found.items():
        if not items:
            continue
        total += len(items)
        out += ["", f"{kind} ({len(items)})"] + items[:SHOWN]
        if len(items) > SHOWN:
            out.append(f"  and {len(items) - SHOWN} more")
    if not total:
        out.append("Nothing found. Still read it aloud: the ear catches what a pattern cannot.")
    return "\n".join(out)


def plain_lines(text: str) -> list:
    """The text's lines with code blocks (fenced, or indented four spaces after a blank line) blanked and inline
    code, addresses and entities taken out, so line numbers stay true."""
    out, fenced, indented = [], False, False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            out.append("")
            continue
        code = line.startswith(("    ", "\t"))
        indented = code and (indented or not out or not out[-1].strip())
        if fenced or indented:
            out.append("")
            continue
        line = re.sub(r"`[^`]*`", " ", line)
        line = re.sub(r"https?://\S+|<[^>]+>|&#?\w+;", " ", line)
        out.append(line)
    return out


def sentences(lines: list):
    """(line where it starts, sentence) for each sentence, across line breaks within a paragraph."""
    buf, start = "", 0
    for n, line in enumerate(lines + [""], 1):
        if not line.strip() or re.match(r"\s*([-*+]|\d+\.|#+|\|)\s", line):
            if buf.strip():
                yield from split(buf, start)
            buf, start = (line if line.strip() else ""), n
            continue
        if not buf:
            start = n
        buf += " " + line
    if buf.strip():
        yield from split(buf, start)


def split(paragraph: str, start: int):
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", " ".join(paragraph.split())):
        if s.strip():
            yield start, s.strip()


def at(n: int, line: str, m, why: str) -> str:
    a, b = max(0, m.start() - 25), min(len(line), m.end() + 25)
    return f"  line {n}: \"{line[a:b].strip()}\": {why}"


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[:width - 3] + "..."
