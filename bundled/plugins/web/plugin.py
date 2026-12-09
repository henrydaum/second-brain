"""The web: read a page as text, and search.

fetch_url fetches one address through sdk.net.http and hands the model something it can read:
HTML as readable text (readable.py), JSON pretty-printed, plain text as it is, a picture, PDF or
sound whose address says so (pic.png) attached, so the model is shown it, and for anything else
what it is and how big. web_search asks the provider the "provider"
setting names — DuckDuckGo (no key), Brave (the key is the secret setting secret_brave_key)
or a SearXNG server — and answers a numbered list.

Every request goes through the kernel, so the kernel's rule for sites holds: a site that is not on
the person's allowed sites is put to the person, once per request, until they answer "always".
"""

import json
import re
import urllib.parse

from kernel import Plugin, capability

from . import search as providers
from .readable import readable

MAX_READ = 3 * 1024 * 1024          # bytes of a page read at most; the rest is left unread
MAX_HOPS = 5                        # redirects followed
SHOWN = {"png", "jpg", "jpeg", "gif", "webp", "pdf", "wav", "mp3"}   # an address ending so is fetched to be shown
SHOWN_MOST = 10 * 1024 * 1024       # bytes of such a file kept at most (what llm.chat shows in all)
REDIRECTS = (301, 302, 303, 307, 308)
HEADERS = {
    # Honest and bare: Wikipedia answers 429 to a script dressed as Chrome, and DuckDuckGo puts
    # up its bot check (HTTP 202, every time) for "Mozilla/5.0 (compatible; ...)" or a +https:// link.
    "User-Agent": "SecondBrain/1.0",
    "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en;q=0.9, *;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}
DDG = "https://html.duckduckgo.com"
BRAVE = "https://api.search.brave.com"
NAMES = {"duckduckgo": "DuckDuckGo", "brave": "Brave Search", "searxng": "SearXNG"}


class Web(Plugin):
    name = "web"
    description = "Reads web pages as text and searches the web (DuckDuckGo, Brave or SearXNG)."
    settings = {
        "provider": {"default": "duckduckgo", "type": "string", "enum": ["duckduckgo", "brave", "searxng"],
                     "description": "Which search service web_search asks: duckduckgo (no key needed), "
                                    "brave (needs secret_brave_key) or searxng (needs searxng_url)."},
        "secret_brave_key": {"type": "string", "writeOnly": True, "default": "",
                             "description": "The Brave Search API key (api.search.brave.com), for provider brave."},
        "searxng_url": {"type": "string", "default": "",
                        "description": "The address of a SearXNG server with JSON output on, e.g. "
                                       "http://localhost:8888, for provider searxng."},
        "base_url": {"type": "string", "default": "",
                     "description": "Leave empty. For tests or a proxy: used instead of "
                                    "https://html.duckduckgo.com or https://api.search.brave.com."},
    }

    # --- fetch_url --------------------------------------------------------------------------

    @capability("web", kind="tool", label="read a web page")
    def fetch_url(self, sdk, url: str, max_chars: int = 20000, start: int = 0) -> str | dict:
        """Fetch a web page (or any URL) and return it as readable text.

        Use it to read a page you found with web_search, a link the person gave you, documentation,
        or an API that answers JSON. HTML comes back as text: the page title first, then headings
        as "# ...", list items as "- ...", and useful links as "text (url)"; menus, scripts and
        footers are left out. JSON comes back pretty-printed, plain text as it is. An address
        ending in .png, .jpg, .gif, .webp, .pdf, .wav or .mp3 is attached, so you see the file
        itself (up to 10 MB); for anything else (archives, video) you are told its type and size.
        Redirects are followed.
        Long pages are cut at max_chars with a note saying how to read on. The person may be
        asked to allow each new site the first time it is reached.

        Args:
            url: The full address, e.g. "https://example.com/page"; "https://" is added if missing.
            max_chars: The most characters of text to return (default 20000).
            start: Where to begin in the page's text, for reading on after a cut (default 0).
        """
        url = str(url or "").strip()
        if not url:
            raise sdk.Failed("give the address to fetch, e.g. https://example.com", "invalid_argument")
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
            url = "https://" + url
        suffix = urllib.parse.urlsplit(url).path.rsplit(".", 1)[-1].lower()
        saved = sdk.fs.temp(suffix="." + suffix) if suffix in SHOWN else None   # a picture, a PDF: as bytes, one request
        reply, final = self._get(sdk, url, saved)
        headers = reply.get("headers") or {}
        ctype = (headers.get("content-type") or "").split(";")[0].strip().lower()
        status = reply["status"]
        body = reply.get("body") or ""
        if saved:                                         # a page after all (a login, an error) is read as one
            body = sdk.fs.read_bytes(saved, 0, 4096).decode("utf-8", "replace")
            if _what(ctype, body) == "other":
                if status < 400 and not reply.get("truncated"):
                    size = _size(sdk.fs.stat(saved)["size"])
                    return {"text": f"{final} is {ctype or 'a ' + suffix + ' file'} ({size}). It is attached, so you "
                                    f"are shown it, and saved at {saved}.", "attachments": [saved]}
            else:
                body = sdk.fs.read(saved)
        head = [f"URL: {final}"] if final != url else []
        if status >= 400:
            head.insert(0, f"The server answered HTTP {status}{_reason(status)}; its page follows.")
        what = _what(ctype, body)
        if what == "other":
            size = headers.get("content-length", "")
            size = _size(int(size)) if size.isdigit() else (f"over {_size(SHOWN_MOST if saved else MAX_READ)}" if reply.get("truncated")
                                                             else "size unknown")
            lines = head + [f"{final} is {ctype or 'binary data'} ({size}), not text, so it cannot be shown here.",
                            "To keep it, download it to a file with sdk.net.http(url, to_file=path)."]
            return "\n".join(lines)
        if what == "html":
            page = readable(body, final)
            if page["title"]:
                head.insert(1 if status >= 400 else 0, f"Title: {page['title']}")
            text = page["text"]
        elif what == "json":
            try:
                text = json.dumps(json.loads(body), indent=2, ensure_ascii=False)
            except ValueError:
                text = body
        else:
            text = body
        if reply.get("truncated"):
            head.append(f"(The page is larger than {_size(MAX_READ)}; only its beginning was read.)")
        if not text.strip():
            head.append("(The page has no readable text; it may be built by JavaScript in the browser.)")
        return _window(head, text, max(int(start or 0), 0), max(int(max_chars or 0), 200))

    def _get(self, sdk, url, to_file=None):
        """GET url, following redirects; the reply and the address it finally came from. to_file: saved there."""
        for _ in range(MAX_HOPS + 1):
            try:
                reply = sdk.net.http(url, headers=HEADERS, max_bytes=SHOWN_MOST if to_file else MAX_READ,
                                     timeout=30, to_file=to_file)
            except sdk.Denied:
                raise
            except sdk.Failed as e:
                raise sdk.Failed(f"could not fetch {url}: {e.error}", e.code, e.retryable) from None
            location = (reply.get("headers") or {}).get("location", "")
            if reply["status"] in REDIRECTS and location:
                url = urllib.parse.urljoin(url, location)
                continue
            return reply, url
        raise sdk.Failed(f"{url} redirected more than {MAX_HOPS} times; giving up", "bad_response")

    # --- web_search -------------------------------------------------------------------------

    @capability("web", kind="tool", label="search the web")
    def web_search(self, sdk, query: str, count: int = 5) -> str:
        """Search the web and return a numbered list of results: title, address and a snippet.

        Use it to find pages about something you do not know or that may have changed (news,
        versions, documentation, prices, people, places), then read the best results with
        fetch_url; a snippet alone is rarely enough to answer from. Write the query as you would
        type it into a search engine: a few specific words, names or quoted phrases. The search
        service is the person's choice (the web plugin's "provider" setting); the person may be
        asked to allow it the first time it is reached.

        Args:
            query: What to search for, e.g. "python 3.13 release date".
            count: How many results to return, 1 to 20 (default 5).
        """
        query = str(query or "").strip()
        if not query:
            raise sdk.Failed("give something to search for", "invalid_argument")
        count = min(max(int(count or 5), 1), 20)
        provider = str(sdk.config.read("provider") or "duckduckgo").strip().lower()
        if provider == "duckduckgo":
            results = self._duckduckgo(sdk, query)
        elif provider == "brave":
            results = self._brave(sdk, query, count)
        elif provider == "searxng":
            results = self._searxng(sdk, query)
        else:
            raise sdk.Failed(f"the web plugin's provider setting is {provider!r}; it should be duckduckgo, "
                             "brave or searxng", "invalid_argument")
        seen, kept = set(), []
        for r in results:
            if r["url"] and r["url"] not in seen:
                seen.add(r["url"])
                kept.append(r)
        kept = kept[:count]
        name = NAMES[provider]
        if not kept:
            return f'No results for "{query}" from {name}. Try fewer or different words.'
        lines = [f'Results for "{query}" from {name}:', ""]
        for i, r in enumerate(kept, 1):
            lines.append(f"{i}. {r['title'] or '(no title)'}")
            lines.append(f"   {r['url']}")
            if r["snippet"]:
                lines.append(f"   {r['snippet']}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def _base(self, sdk, default):
        return (str(sdk.config.read("base_url") or "").strip() or default).rstrip("/")

    def _duckduckgo(self, sdk, query):
        url = self._base(sdk, DDG) + "/html/"
        reply = self._search_call(sdk, "DuckDuckGo", url, method="POST",
                                  headers={**HEADERS, "Content-Type": "application/x-www-form-urlencoded"},
                                  body=urllib.parse.urlencode({"q": query, "kl": "wt-wt"}))
        results = providers.duckduckgo(reply["body"] or "")
        if not results and (reply["status"] != 200 or "anomaly" in (reply["body"] or "")):
            raise sdk.Failed(f"DuckDuckGo did not answer the search (HTTP {reply['status']}); it sometimes turns "
                             "away automated searches for a while. Try again later, or the person can set the web "
                             "plugin's provider to brave or searxng.", "unavailable", True)
        return results

    def _brave(self, sdk, query, count):
        url = self._base(sdk, BRAVE) + "/res/v1/web/search"
        key = sdk.config.read("secret_brave_key")
        if not key:
            raise sdk.Failed("no Brave Search key is set: the person can put one in the web plugin's "
                             "setting secret_brave_key, or switch its provider to duckduckgo", "auth")
        headers = {"Accept": "application/json", "Accept-Encoding": "gzip", "X-Subscription-Token": key}
        try:
            reply = sdk.net.http(url, params={"q": query, "count": count}, headers=headers, timeout=30)
        except sdk.Denied:
            raise
        except sdk.Failed as e:
            raise sdk.Failed(f"Brave Search could not be reached: {e.error}", e.code, e.retryable) from None
        if reply["status"] in (401, 403):
            raise sdk.Failed("Brave Search refused the key in the web plugin's secret_brave_key "
                             f"(HTTP {reply['status']}); the person should check it", "auth")
        return providers.brave(self._json(sdk, "Brave Search", reply))

    def _searxng(self, sdk, query):
        base = str(sdk.config.read("searxng_url") or "").strip().rstrip("/")
        if not base:
            raise sdk.Failed("the web plugin's provider is searxng but its searxng_url setting is empty; the "
                             "person can set it to their server, e.g. http://localhost:8888", "invalid_argument")
        reply = self._search_call(sdk, "SearXNG", base + "/search", params={"q": query, "format": "json"},
                                  headers={"Accept": "application/json", "Accept-Encoding": "gzip"})
        if reply["status"] == 403:
            raise sdk.Failed("the SearXNG server refused JSON output (HTTP 403); json has to be listed under "
                             "search.formats in its settings.yml", "unavailable")
        return providers.searxng(self._json(sdk, "SearXNG", reply))

    def _search_call(self, sdk, name, url, **kwargs):
        try:
            return sdk.net.http(url, timeout=30, **kwargs)
        except sdk.Denied:
            raise
        except sdk.Failed as e:
            raise sdk.Failed(f"{name} could not be reached: {e.error}", e.code, e.retryable) from None

    def _json(self, sdk, name, reply):
        status = reply["status"]
        if status == 429:
            raise sdk.Failed(f"{name} says too many searches (HTTP 429); wait a little and try again",
                             "rate_limited", True)
        if status >= 400:
            raise sdk.Failed(f"{name} answered HTTP {status}: {providers.plain(reply['body'])[:300]}", "bad_response")
        try:
            return json.loads(reply["body"] or "null")
        except ValueError:
            raise sdk.Failed(f"{name} answered something that is not JSON: {reply['body'][:200]!r}",
                             "bad_response") from None


# --- helpers --------------------------------------------------------------------------------

def _what(ctype: str, body: str) -> str:
    """html, json, text or other, from the content type; sniffed from the body when there is none."""
    if "html" in ctype:
        return "html"
    if ctype == "application/json" or ctype.endswith("+json"):
        return "json"
    if ctype.startswith("text/") or any(k in ctype for k in ("xml", "javascript", "yaml", "csv", "toml")):
        return "text"
    if ctype and ctype not in ("application/octet-stream", "binary/octet-stream"):
        return "other"
    sample = body[:2000]
    if sample.count("\ufffd") > len(sample) // 20 or "\x00" in sample:
        return "other"
    start = sample.lstrip()[:200].lower()
    if start.startswith(("<!doctype html", "<html")) or "<body" in start:
        return "html"
    if start[:1] in ("{", "["):
        try:
            json.loads(body)
            return "json"
        except ValueError:
            pass
    return "text"


def _window(head: list, text: str, start: int, max_chars: int) -> str:
    """The header lines, then text[start:], cut at max_chars (at a line end when one is near)."""
    total = len(text)
    if start >= total and total:
        return "\n".join(head + [f"(start={start} is past the end: the text is {total} characters.)"])
    end = min(start + max_chars, total)
    if end < total:
        newline = text.rfind("\n", start, end)
        if newline > start + max_chars * 0.8:
            end = newline + 1
    part = text[start:end]
    notes = []
    if start:
        notes.append(f"(Characters {start} to {end} of {total}.)")
    if end < total:
        notes.append(f"[Cut at character {end} of {total}. To read on, call fetch_url again with start={end}.]")
    if start:
        head = head + [notes.pop(0)]
    top = "\n".join(head) + "\n\n" if head else ""
    return top + part.strip("\n").rstrip() + ("\n\n" + notes[0] if notes else "")


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} bytes"


def _reason(status: int) -> str:
    words = {400: "bad request", 401: "not signed in", 403: "forbidden", 404: "not found", 410: "gone",
             429: "too many requests", 500: "server error", 502: "bad gateway", 503: "unavailable"}
    return f" ({words[status]})" if status in words else ""
