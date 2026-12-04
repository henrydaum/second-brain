"""Reading each search provider's answer into the same shape: [{"title", "url", "snippet"}].

Pure functions of the reply, so they can be tested on a saved page; the plugin does the asking.
"""

import html as htmllib
import re
import urllib.parse
from html.parser import HTMLParser


def plain(text) -> str:
    """Text with any markup taken out (providers put <b>/<strong> around the matched words)."""
    text = re.sub(r"<[^>]+>", "", str(text or ""))
    return re.sub(r"\s+", " ", htmllib.unescape(text)).strip()


def _result(title, url, snippet) -> dict:
    return {"title": plain(title), "url": str(url or "").strip(), "snippet": plain(snippet)}


# --- DuckDuckGo's HTML page -------------------------------------------------------------

class _Ddg(HTMLParser):
    """Each result is a block with class "result"; its link has class "result__a", its text
    "result__snippet". Ads carry "result--ad" and are skipped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self.field = None              # "title" or "snippet" while inside one
        self.depth = 0                 # open tags inside the current field
        self.ad = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if "result" in classes:
            self.ad = "result--ad" in classes
        if self.field:
            if tag not in ("br", "img", "wbr"):
                self.depth += 1
            return
        if "result__a" in classes and not self.ad:
            self.results.append({"title": "", "url": unwrap(attrs.get("href") or ""), "snippet": ""})
            self.field, self.depth = "title", 0
        elif "result__snippet" in classes and not self.ad and self.results:
            self.field, self.depth = "snippet", 0

    def handle_endtag(self, tag):
        if self.field:
            if self.depth:
                self.depth -= 1
            else:
                self.field = None

    def handle_data(self, data):
        if self.field:
            self.results[-1][self.field] += data


def unwrap(href: str) -> str:
    """DuckDuckGo links go through its redirect (//duckduckgo.com/l/?uddg=<the address>)."""
    parts = urllib.parse.urlsplit(href if "//" not in href[:2] else "https:" + href)
    if parts.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parts.query).get("uddg")
        if target:
            return target[0]
    return urllib.parse.urlunsplit(parts) if parts.scheme else href


def duckduckgo(page: str) -> list:
    reader = _Ddg()
    reader.feed(page)
    reader.close()
    out = [_result(r["title"], r["url"], r["snippet"]) for r in reader.results]
    return [r for r in out if r["url"].startswith(("http://", "https://")) and "duckduckgo.com/y.js" not in r["url"]]


# --- Brave Search API ---------------------------------------------------------------------

def brave(body) -> list:
    """{"web": {"results": [{"title", "url", "description"}]}}"""
    rows = ((body or {}).get("web") or {}).get("results") or [] if isinstance(body, dict) else []
    return [_result(r.get("title"), r.get("url"), r.get("description")) for r in rows if isinstance(r, dict)]


# --- SearXNG ------------------------------------------------------------------------------

def searxng(body) -> list:
    """{"results": [{"title", "url", "content"}]}"""
    rows = (body or {}).get("results") or [] if isinstance(body, dict) else []
    return [_result(r.get("title"), r.get("url"), r.get("content")) for r in rows if isinstance(r, dict)]
