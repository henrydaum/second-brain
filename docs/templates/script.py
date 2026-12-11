"""Template for a script. Copy this file to <workspace>/scripts/<name>.py — or, if it
needs helper files, to <workspace>/scripts/<name>/main.py with the helpers beside it
(import them with 'from .helper import thing'). It may import any script beside it
too: 'from scripts.other import thing'.

Run it with sdk.scripts.run("<name>.py", path="notes.md") (a folder script by its
name: "<name>"): the keyword arguments go to main, and the answer is {"value": what main returns, "printed": what it printed}.
Every run is a fresh process; nothing is kept between runs. Everything the script
does goes through 'sdk', where the kernel judges each call on its own (docs/SDK.md).
"""

timeout = 60          # seconds one run may take (at most 3600); plain numbers only
memory_mb = 512       # its memory ceiling (64 to 16384)


def main(sdk, path: str, top: int = 5) -> dict:
    """Count the lines and words in a file, and its most common words."""
    try:
        text = sdk.fs.read(path)
    except sdk.Failed as exc:          # a missing file, a refusal: say so in the answer
        return {"error": str(exc)}
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    common = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    print(f"read {len(text)} characters from {path}")     # comes back as "printed"
    return {"lines": len(text.splitlines()), "words": len(text.split()), "common": common}


def words(sdk, path: str) -> int:
    """Another entry: sdk.scripts.run("<name>.py", entry="words", path="notes.md")."""
    return len(sdk.fs.read(path).split())
