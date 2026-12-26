"""List what will break when an HTML file runs as a Second Brain page, line by line, with the fix for each.

Run it from run_python with the write-a-page skill's folder (the one use_skill names):

    sdk.scripts.run(folder + "/check_html.py", path="C:/Users/me/Downloads/orbits.html")["value"]

Give it the file to convert, or the index.html it became (then its scripts and styles beside it are checked
too). A page is boxed: no network, no origin of its own (so no storage or cookies), no modal dialogs, no eval, no
frames, no workers, files of a few types up to 2 MiB each. docs/HTTP.md, "How a page is boxed", has the rules.
"""

import posixpath
import re

MAX_FILE = 2 * 1024 * 1024
SERVED = {".html", ".js", ".mjs", ".css", ".svg", ".png", ".ico", ".json", ".woff2", ".txt",
          ".mp3", ".m4a", ".wav", ".ogg"}
SHOWN = 20

CHECKS = [
    ("Loads from the web",
     r"""\bsrc\s*=\s*["']?(https?:)?//|<link\b[^>]*\bhref\s*=\s*["']?(https?:)?//|@import\s+(url\()?\s*["']?(https?:)?//"""
     r"""|\burl\(\s*["']?(https?:)?//|\bimport\s*(\(\s*)?(.*\bfrom\s*)?["'](https?:)?//""",
     "a page has no network: save the file beside index.html and point to it, or drop it"),
    ("Network calls",
     r"\bfetch\s*\(|\bXMLHttpRequest\b|\$\.(ajax|get|post|getJSON)\s*\(|\baxios\b|\bnew\s+(WebSocket|EventSource)\b"
     r"|\bsendBeacon\s*\(",
     "a page has no network: do it in a page member of the plugin (sdk.net.http) and call it with sb.call"),
    ("Storage",
     r"\b(localStorage|sessionStorage|indexedDB)\b|\bdocument\.cookie\b|\bcaches\.open\b",
     "throws in a page (it has no origin of its own): sb.keep(key, value) for a small value on this device, "
     "a page member that writes a file for anything that must last"),
    ("Dialogs",
     r"(?<![\w.$])(window\.)?(alert|confirm|prompt)\s*\(",
     "does nothing in a page: draw the message or question in the page"),
    ("New windows",
     r"\bwindow\.open\s*\(",
     "opens nothing: sb.open(url) (an outside address asks the person first), or a link to \"/plugin/page\""),
    ("Leaving the page",
     r"\blocation(\.href)?\s*=(?!=)|\blocation\.(assign|replace|reload)\s*\(",
     "use sb.open(url) to go elsewhere, sb.go(\"?x=1\") to change this page's own address"),
    ("Forms that post",
     r"<form\b[^>]*\baction\s*=",
     "a form cannot post anywhere: handle its submit in a script, with event.preventDefault()"),
    ("eval",
     r"(?<![\w.$])eval\s*\(|\bnew\s+Function\s*\(|\bset(Timeout|Interval)\s*\(\s*[\"'`]",
     "refused in a page: write a real function (some old libraries do this: replace them)"),
    ("Frames and objects",
     r"<(iframe|frame|object|embed)\b",
     "not allowed in a page: link to it with sb.open, or draw it another way"),
    ("Workers",
     r"\bnew\s+(Shared)?Worker\s*\(|\bserviceWorker\.register\b",
     "workers do not start in a page: do the work on the page, in slices with requestAnimationFrame"),
    ("<base>",
     r"<base\b",
     "the shell sets the page's <base>: remove this one"),
    ("Paths from the server's root",
     r"""\bsrc\s*=\s*["']/(?!/|kit/|shell/)|<link\b[^>]*\bhref\s*=\s*["']/(?!/|kit/|shell/)""",
     "\"/x.js\" is the server's root, not the page's folder: make it relative (\"x.js\")"),
]

LOCAL = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"'#?]+)|\burl\(\s*["']?([^"')#?]+)|\bimport\s*(?:\(\s*)?(?:.*?\bfrom\s*)?["'](\.[^"']+)""")


def main(sdk, path: str) -> str:
    text = sdk.fs.read(path)
    folder = posixpath.dirname(path.replace("\\", "/"))
    files = [(posixpath.basename(path), text)]
    out, notes = [], []
    if len(text.encode("utf-8")) > MAX_FILE:
        notes.append(f"{posixpath.basename(path)} is {len(text.encode('utf-8')) // 1024} KiB: a page serves files up to "
                     f"2 MiB. Move big inline parts (base64 images, data, libraries) into files of their own.")
    if not re.search(r"<title>\s*\S", text, re.I):
        notes.append("No <title>: it names the page on Home. Add one.")
    if not re.search(r"<meta\s+name\s*=\s*[\"']description[\"']", text, re.I):
        notes.append("No <meta name=\"description\" content=\"...\">: a line in the person's words saying what the "
                     "page is for (Home's search and the info tool show it). Add one.")
    for ref in local_refs(text):                      # the scripts and styles it names beside it, checked too
        target = posixpath.normpath(posixpath.join(folder, ref))
        ext = posixpath.splitext(ref)[1].lower()
        if not sdk.fs.exists(target):
            notes.append(f"{ref}: named, but not beside the file. Copy it into the page's folder, or drop it.")
            continue
        if ext and ext not in SERVED:
            notes.append(f"{ref}: a page serves only {', '.join(sorted(SERVED))}. Convert it (a picture to .png), "
                         f"or put it in as a data: address, or serve it from a page member with sb.url.")
        if ext in (".js", ".mjs", ".css"):
            files.append((ref, sdk.fs.read(target)))
    for name, body in files:
        for kind, pattern, fix in CHECKS:
            hits = [(n, line) for n, line in enumerate(body.splitlines(), 1) if re.search(pattern, line, re.I)]
            if hits:
                out += ["", f"{kind} ({len(hits)}): {fix}"]
                out += [f"  {name}:{n}: {clip(line.strip())}" for n, line in hits[:SHOWN]]
                if len(hits) > SHOWN:
                    out.append(f"  and {len(hits) - SHOWN} more")
    head = [f"{path}: {len(files)} file(s) checked."]
    if not out and not notes:
        return "\n".join(head + ["Nothing found that a page forbids. Still open it and read the log for errors."])
    return "\n".join(head + [f"- {n}" for n in notes] + out)


def local_refs(text: str) -> list:
    """The page's own files it names: relative src, href, url() and import paths (not links to other pages)."""
    found = []
    for m in LOCAL.finditer(text):
        ref = next(g for g in m.groups() if g is not None).strip()
        if not ref or re.match(r"^([a-z][a-z0-9+.-]*:|/|#|\?)", ref, re.I) or "${" in ref:
            continue
        before = text[max(0, m.start() - 200):m.start()]
        if m.group(0).lstrip().lower().startswith("href") and re.search(r"<a\b[^>]*$", before, re.I):
            continue                                  # a link, not a file the page loads
        if posixpath.splitext(ref)[1] and ref not in found:
            found.append(ref)
    return found


def clip(line: str, width: int = 110) -> str:
    return line if len(line) <= width else line[:width - 3] + "..."
