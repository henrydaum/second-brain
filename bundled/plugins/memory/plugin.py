"""Memory: notes the agent keeps from one conversation to the next.

Each note is a plain Markdown file in <workspace>/memory/, named after its topic
(memory/the-persons-editor.md), so the person can read, edit or delete them as they like. Its first
line says what the note is for; the rest is whatever the agent wrote down.

The model sees an index of the notes in its context note (file name and first line, at most
INDEX_LINES of them). That text changes only when a note is added, removed or renamed, or its
first line changes - appending to a note leaves it as it was - so the provider's prompt cache
keeps hitting. The notes themselves are read on demand with recall.

Tools: remember (append or replace), recall (list, read one, or search), forget (delete one).
"""

import re
from threading import Lock

from kernel import Plugin, capability

FOLDER = "memory"                 # in the workspace
INDEX_LINES = 30                  # notes named in the context note; recall() lists them all
FIRST_LINE_CAP = 100              # characters of a note's first line shown in the index
READ_CAP = 20_000                 # characters of one note that recall answers
SEARCH_HITS = 50                  # matching lines recall answers


class Memory(Plugin):
    name = "memory"
    description = "Durable notes the agent keeps across conversations, as Markdown files in the workspace's memory folder."

    def on_load(self, sdk):
        self.lock = Lock()
        self.firsts = {}          # file name -> ((mtime, size), first line): the index without rereading

    # --- the prompt ------------------------------------------------------------------------

    @capability("memory", kind="prompt", where="context", label="list the agent's notes")
    def index(self, sdk, conversation: str) -> str:
        """The notes the agent has, one line each, for the context note: it is in the conversation, not the system
        prompt, so a note written mid-conversation adds a new context note instead of changing the system
        prompt (and losing every conversation's cached prefix)."""
        notes = self._notes(sdk)
        if not notes:
            return (f"Memory: you have no notes yet. remember(topic, text) keeps one in {FOLDER}/ in the "
                    "workspace, for later conversations.")
        lines = [f"Your notes, in {FOLDER}/ in the workspace (read one with recall(topic=...) before you "
                 "rely on it; add to one with remember):"]
        lines += [f"- {name} - {first}" if first else f"- {name}" for name, first in notes[:INDEX_LINES]]
        if len(notes) > INDEX_LINES:
            lines.append(f"... and {len(notes) - INDEX_LINES} more; recall() lists them all.")
        return "\n".join(lines)

    # --- the tools -------------------------------------------------------------------------

    @capability("memory", kind="tool", label="remember something")
    def remember(self, sdk, topic: str, text: str, replace: bool = False) -> str:
        """Write something down for later conversations, in the note on a topic.

        Use it when you learn something worth knowing next time: who the person is and how
        they like to work, a decision and why it was made, where things are, what is in
        flight. One note per topic; add to it rather than starting a new one when the topic
        exists (your notes are listed in the <context> note). Write plain lines a person can
        read, e.g. "- Reviews diffs themselves before anything is committed."
        A new note starts with the line "# <topic>", which is how it is listed; start text
        with your own "# ..." line to say better what the note is for.

        Args:
            topic: What the note is about, in a few words ("The person's preferences",
                "project atlas"); it names the file, memory/the-persons-preferences.md.
            text: What to write down, one or more lines.
            replace: False (the default) adds text to the end of the note; True replaces the
                whole note with text - read it with recall first, so nothing is lost by accident.
        """
        if not isinstance(text, str) or not text.strip():
            raise sdk.Failed("text must say what to remember", "invalid_argument")
        name = note_name(sdk, topic)
        path = f"{FOLDER}/{name}"
        body = text.strip("\n").rstrip() + "\n"
        with self.lock:
            exists = sdk.fs.exists(path)
            if exists and not replace:
                old = sdk.fs.read(path)
                added = ("" if old.endswith("\n") or not old else "\n") + body
                sdk.fs.write(path, added, mode="append")
                lines = len((old + added).splitlines())
                return f"Added to {path} (now {lines} lines)."
            if not body.lstrip().startswith("#"):
                body = f"# {' '.join(str(topic).split())}\n\n" + body
            sdk.fs.write(path, body)
        return f"{'Replaced' if exists else 'Created'} {path}."

    @capability("memory", kind="tool", label="look in the agent's notes")
    def recall(self, sdk, query: str = "", topic: str = "") -> str:
        """Read your notes: the list of them, one note, or the lines that mention something.

        With no arguments: every note and its first line. With topic: that note in full.
        With query: the lines in your notes that mention it (ignoring case; with several
        words, lines with the most of them first), each with its note's name and line number.
        With both: the matching lines of that one note.

        Args:
            query: Words to look for, e.g. "editor" or "deploy staging".
            topic: A note's topic or file name, as listed ("the-persons-preferences" or
                "the-persons-preferences.md").
        """
        query, topic = (query or "").strip(), (topic or "").strip()
        if not query and not topic:
            notes = self._notes(sdk)
            if not notes:
                return f"No notes yet. remember(topic, text) keeps one in {FOLDER}/."
            return "\n".join([f"{len(notes)} note(s) in {FOLDER}/:"]
                             + [f"- {name} - {first}" if first else f"- {name}" for name, first in notes])
        where = FOLDER
        if topic:
            name = note_name(sdk, topic)
            where = f"{FOLDER}/{name}"
            if not sdk.fs.exists(where):
                known = [n for n, _ in self._notes(sdk)]
                listed = ", ".join(known) if known else "none yet"
                raise sdk.Failed(f"there is no note {where}; the notes are: {listed}", "not_found")
            if not query:
                text = sdk.fs.read(where)
                if len(text) > READ_CAP:
                    text = text[:READ_CAP] + f"\n[cut at {READ_CAP} characters; search it with query=...]"
                return f"{where}:\n{text}"
        elif not sdk.fs.exists(FOLDER):
            return "No notes yet, so nothing matches."
        return self._search(sdk, query, where)

    @capability("memory", kind="tool", label="delete one of the agent's notes")
    def forget(self, sdk, topic: str) -> str:
        """Delete a note you no longer need, or one that is wrong. To drop a single line
        instead, recall the note and remember it again with replace=True.

        Args:
            topic: The note's topic or file name, as listed ("the-persons-preferences").
        """
        name = note_name(sdk, topic)
        path = f"{FOLDER}/{name}"
        if not sdk.fs.exists(path):
            known = [n for n, _ in self._notes(sdk)]
            raise sdk.Failed(f"there is no note {path}; the notes are: {', '.join(known) or 'none yet'}",
                             "not_found")
        sdk.fs.delete(path)
        return f"Deleted {path}."

    # --- helpers ---------------------------------------------------------------------------

    def _notes(self, sdk):
        """[(file name, first line)] for every note, by name; first lines cached by mtime and size."""
        try:
            listed = sdk.fs.list(FOLDER, glob="*.md", files_only=True, details=True)["entries"]
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return []
            raise
        out = []
        for e in listed:
            key = (e.get("mtime"), e.get("size"))
            with self.lock:
                cached = self.firsts.get(e["name"])
            if cached and cached[0] == key:
                first = cached[1]
            else:
                try:
                    first = first_line(sdk.fs.read(f"{FOLDER}/{e['name']}"))
                except sdk.Failed:
                    continue
                with self.lock:
                    self.firsts[e["name"]] = (key, first)
            out.append((e["name"], first))
        return sorted(out)

    def _search(self, sdk, query, where):
        """Lines under 'where' matching the query's words, most words first, as "note.md:line: text"."""
        words = list(dict.fromkeys(w.lower() for w in query.split()))
        pattern = "|".join(re.escape(w) for w in words)
        found = sdk.fs.search(pattern, path=where, glob="*.md", regex=True, case_insensitive=True,
                              limit=500)
        hits = []
        for row in found["results"]:
            m = re.match(r"(.+?):(\d+): (.*)", row)
            if not m:
                continue
            line = m.group(3).lower()
            hits.append((-sum(1 for w in words if w in line), m.group(1), int(m.group(2)), m.group(3).strip()))
        if not hits:
            return f"Nothing in {where} mentions {query!r}."
        hits.sort()
        shown = [f"{note}:{n}: {text}" for _, note, n, text in hits[:SEARCH_HITS]]
        more = f"\n({len(hits) - SEARCH_HITS} more; narrow the query)" if len(hits) > SEARCH_HITS else ""
        return f"{len(hits)} line(s) in {where} mention {query!r}:\n" + "\n".join(shown) + more


def note_name(sdk, topic) -> str:
    """The file name for a topic: lowercase words joined by '-', plus .md ("The person's editor" becomes the-persons-editor.md).

    Args:
        sdk: The sdk of the call, for its Failed.
        topic: The topic in words, or a note's name as listed (with or without .md or memory/).
    """
    text = str(topic or "").strip().lower()
    if text.startswith(FOLDER + "/"):
        text = text[len(FOLDER) + 1:]
    if text.endswith(".md"):
        text = text[:-3]
    text = text.replace("'", "")
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60].strip("-")
    if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", slug):    # a device name on Windows: not a file name
        slug += "-"
    if not slug:
        raise sdk.Failed("topic must name the note in a few words, e.g. \"The person's preferences\"", "invalid_argument")
    return slug + ".md"


def first_line(text: str) -> str:
    """A note's first non-empty line without its '#' marks, cut for the index."""
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line if len(line) <= FIRST_LINE_CAP else line[:FIRST_LINE_CAP - 3] + "..."
    return ""
