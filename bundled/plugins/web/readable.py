"""HTML to readable text, with the standard library's html.parser.

What is dropped: scripts, styles, navigation, footers, forms' controls, anything marked hidden.
What is kept, and how: headings as "# Title" ("## ..." for a level 2), list items as "- item"
(numbered in an ordered list, indented when nested), table rows as cells joined by " | ",
preformatted text as it is, and everything else as paragraphs with its whitespace collapsed.
A link is written "text (url)" when it leads to another page over http(s) and its text does not
already say the address; each address is shown once.

When the page has a <main> element (or, failing that, one <article>) with real text in it, only
that part is kept: it leaves out the site's header and sidebars.
"""

import re
import urllib.parse
from html.parser import HTMLParser

DROP = {"script", "style", "noscript", "template", "svg", "nav", "footer", "iframe", "canvas",
        "select", "button", "form", "dialog", "head"}
BLOCK = {"p", "div", "section", "article", "main", "header", "aside", "blockquote", "figure",
         "figcaption", "table", "thead", "tbody", "tfoot", "dl", "dt", "dd", "address", "details",
         "summary", "center", "hr", "body", "html", "caption"}
HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
VOID = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source",
        "track", "wbr", "param"}
MAIN_ENOUGH = 200                      # characters of text a <main> needs before it is preferred


class _Reader(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.title = ""
        self.in_title = False
        self.drop = []                 # the dropped elements we are inside, innermost last
        self.pre = 0
        self.lists = []                # ["ul" | "ol", counter]
        self.link = None               # {"href", "text"} while inside <a>
        self.shown = set()             # addresses already written
        self.parts = {"all": [], "main": [], "article": []}
        self.inside = {"main": 0, "article": 0}
        self.articles = 0
        self.cells = 0
        self.fresh_item = False        # a list item's marker is written and no text has followed yet

    # --- where text goes -------------------------------------------------------------

    def _emit(self, text: str) -> None:
        for key in ("all", "main", "article"):
            if key == "all" or self.inside[key]:
                self.parts[key].append(text)

    def _break(self, blank: bool = True) -> None:
        if self.fresh_item:            # "<li><p>text" keeps the text on the item's line
            return
        self._emit("\n\x03\n" if blank and not self.lists else "\n")      # \x03: a paragraph break, kept as one blank line

    # --- the parser's callbacks -------------------------------------------------------

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "title" and not self.title:
            self.in_title = True
            return
        if self.drop:
            if tag not in VOID:
                self.drop.append(tag)
            return
        hidden = "hidden" in attrs or (attrs.get("aria-hidden") or "").lower() == "true" or \
            re.search(r"display\s*:\s*none", attrs.get("style") or "")
        if (tag in DROP or hidden) and tag not in VOID:
            self.drop.append(tag)
            return
        if tag in ("main", "article"):
            self.inside[tag] += 1
            if tag == "article":
                self.articles += 1
        if tag in HEADINGS:
            self._break()
            self._emit("#" * HEADINGS[tag] + " ")
        elif tag in ("ul", "ol", "menu"):
            self.lists.append(["ol" if tag == "ol" else "ul", 0])
            self._break(blank=False)
        elif tag == "li":
            self._break(blank=False)
            depth = max(len(self.lists) - 1, 0)
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                self._emit("\x01" * depth + f"{self.lists[-1][1]}. ")
            else:
                self._emit("\x01" * depth + "- ")       # \x01: two spaces of indent, after tidying
            self.fresh_item = True
        elif tag == "tr":
            self._break(blank=False)
            self.cells = 0
        elif tag in ("td", "th"):
            if self.cells:
                self._emit(" | ")
            self.cells += 1
        elif tag == "pre":
            self._break()
            self.pre += 1
            self._emit("\x00PRE")
        elif tag == "br":
            self._emit("\n")
        elif tag in BLOCK:
            self._break()
        elif tag == "a":
            self.link = {"href": attrs.get("href") or "", "text": []}

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
            return
        if self.drop:
            if tag in self.drop:       # close up to the matching element, forgiving unclosed ones inside it
                while self.drop and self.drop.pop() != tag:
                    pass
            return
        if tag in ("main", "article") and self.inside[tag]:
            self._break()
            self.inside[tag] -= 1
            return
        if tag in HEADINGS or tag in BLOCK or tag == "pre":
            if tag == "pre" and self.pre:
                self.pre -= 1
                self._emit("\x00/PRE")
            self._break()
        elif tag in ("ul", "ol", "menu"):
            if self.lists:
                self.lists.pop()
            self._break(blank=not self.lists)
        elif tag == "a" and self.link is not None:
            self._end_link()

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.drop:
            return
        if self.link is not None:
            self.link["text"].append(data)
        if data.strip():
            self.fresh_item = False
        self._emit(data if self.pre else re.sub(r"\s+", " ", data))

    def _end_link(self):
        link, self.link = self.link, None
        text = re.sub(r"\s+", " ", "".join(link["text"])).strip()
        url = useful_link(self.base, link["href"], text)
        if url and url not in self.shown:
            self.shown.add(url)
            self._emit(f" ({url})")


def useful_link(base: str, href: str, text: str) -> str:
    """The absolute address worth showing after a link's text, or "" when it adds nothing."""
    href = (href or "").strip()
    if not text or not href or href.startswith("#"):
        return ""
    try:
        url = urllib.parse.urljoin(base, href)
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https"):
        return ""
    url = urllib.parse.urlunsplit(parts._replace(fragment=""))
    page = urllib.parse.urlunsplit(urllib.parse.urlsplit(base)._replace(fragment=""))
    if url == page:
        return ""
    bare = lambda u: re.sub(r"^https?://(www\.)?", "", u).rstrip("/").lower()
    if bare(text) == bare(url):
        return ""                      # the text is the address already
    return url


def _tidy(raw: str) -> str:
    """Collapse what the parser wrote into lines: spaces trimmed, one blank line at most,
    preformatted blocks kept as they are."""
    lines, mode = [], "flow"
    for piece in re.split(r"(\x00/?PRE)", raw):
        if piece in ("\x00PRE", "\x00/PRE"):
            mode = "pre" if piece == "\x00PRE" else "flow"
            continue
        if mode == "pre":
            lines.extend((line.rstrip(), True) for line in piece.strip("\n").split("\n"))
            lines.append(("", False))
        else:
            for line in piece.split("\n"):
                line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
                indent = len(line) - len(line.lstrip("\x01"))
                lines.append(("  " * indent + line.lstrip("\x01").strip(), False))
    out, blank = [], True
    for line, pre in lines:
        if line and line != "\x03":
            out.append(line)
            blank = False
        elif (line == "\x03" or pre) and not blank:     # a paragraph break, or a blank line in <pre>
            out.append("")
            blank = True
    return "\n".join(out).strip()


def readable(html: str, url: str = "") -> dict:
    """A page's title and its text, read as described at the top of this file.

    Args:
        html: The page's HTML.
        url: Its address, to make relative links absolute.

    Returns:
        {"title": str, "text": str}
    """
    reader = _Reader(url)
    try:
        reader.feed(html)
        reader.close()
    except Exception:                  # html.parser is forgiving; whatever it did read is kept
        pass
    if reader.link is not None:
        reader._end_link()
    text = _tidy("".join(reader.parts["all"]))
    for part in ("main", "article"):
        if part == "article" and reader.articles != 1:
            continue
        chosen = _tidy("".join(reader.parts[part]))
        if len(chosen) >= MAIN_ENOUGH:
            text = chosen
            break
    title = re.sub(r"\s+", " ", reader.title).strip()
    return {"title": title, "text": text}
