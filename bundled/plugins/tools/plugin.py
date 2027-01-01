"""The bundled tools: the model's hands on the workspace, and its way to look things up.

Every member here is a tool (kind `tool`, defined by the agent plugin) that
wraps one of the kernel's built-in calls — sdk.fs, sdk.proc,
sdk.plugins, sdk.dialog, sdk.db — and hands the answer back as text a model
can read. What each one may touch is judged by the built-in call it makes, on
the chain the agent's call started.

One rule is the tools' own: within a conversation, edit_file, and write_file
over a file that exists, are refused until the model has read that file with
read_file, and again when the file changed since that read. Calls with no
conversation (a script, the person at the console) are not held to it.
"""

import json
import re
from threading import Lock

from kernel import Plugin, capability

from . import info as topics
from .text import cap_head, cap_output, looks_binary, pasted_prefixes, under, view

OUTPUT_CAP = 16 * 1024                         # characters of command or search output a result may carry
READ_CAP = 20_000                              # characters of file text one read_file answers
INFO_CAP = 12_000                              # characters one info answer carries
MAX_SEEN = 20_000                              # (conversation, file) reads remembered for the gate
STATUSES = {"todo": "[ ]", "doing": "[>]", "done": "[x]"}
SHOWN = {"png": "an image", "jpg": "an image", "jpeg": "an image", "gif": "an image", "webp": "an image",
         "pdf": "a PDF", "wav": "audio", "mp3": "audio"}   # what read_file attaches for the model to see (llm.chat's)


class Tools(Plugin):
    name = "tools"
    description = ("Read, write, edit, list and search files; run commands; look up the SDK, "
                   "plugins and tools; check a plugin; ask the person; keep a plan; query the database.")

    def on_load(self, sdk):
        self.lock = Lock()
        self.writing = Lock()                  # one write_file or edit_file at a time: the agent runs a step's
                                               # calls together, and two edits of one file would each write
                                               # over the other's (each read the text before the other wrote)
        self.seen = {}                         # (conversation, real path) -> (mtime_ns, size) at the last read

    # --- the read-before-write gate -------------------------------------------------------

    def _conversation(self, sdk) -> str:
        return str(sdk.context.get("conversation") or "")

    def _remember(self, sdk, st: dict) -> None:
        """Note that this conversation has seen the file as st describes it."""
        conversation = self._conversation(sdk)
        if not conversation:
            return
        with self.lock:
            self.seen.pop((conversation, st["path"]), None)
            self.seen[(conversation, st["path"])] = (st["mtime"], st["size"])
            while len(self.seen) > MAX_SEEN:
                self.seen.pop(next(iter(self.seen)))

    def _gate(self, sdk, path: str, action: str) -> None:
        """Refuse to change an existing file this conversation has not read, or that changed since."""
        conversation = self._conversation(sdk)
        if not conversation:
            return
        try:
            st = sdk.fs.stat(path)
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return                         # a new file: nothing to have read
            raise
        if not st["is_file"]:
            return                             # the fs call itself says what is wrong
        with self.lock:
            seen = self.seen.get((conversation, st["path"]))
        if seen is None:
            raise sdk.Failed(f"{path} exists and you have not read it in this conversation; read it with "
                             f"read_file first, then {action}", "not_read")
        if seen != (st["mtime"], st["size"]):
            raise sdk.Failed(f"{path} changed since you read it; read it again with read_file, then {action}",
                             "stale")

    def _wrote(self, sdk, path: str) -> None:
        try:
            self._remember(sdk, sdk.fs.stat(path))
        except sdk.Failed:
            pass

    # --- files ----------------------------------------------------------------------------

    @capability("tools", kind="tool", label="read a file")
    def read_file(self, sdk, path: str, start: int = 1, end: int | None = None,
                  line_numbers: bool = True) -> str | dict:
        """Read a text file, or a window of its lines, numbered like "  12| text"; or see an image.

        At most about 20,000 characters come back, cut at a line, with a note
        saying which start= continues. An image (png, jpg, gif, webp), a PDF or
        audio (wav, mp3) is attached instead, so you see or hear the file itself;
        another binary file is reported by size, not shown.
        Reading a file is also what allows edit_file and write_file to change it.

        Args:
            path: The file to read; a relative path is inside the workspace.
            start: The first line to return, counted from 1.
            end: The last line to return (inclusive); omit it for everything from start on.
            line_numbers: Put the line number before each line; False gives the raw text. The
                numbers are not part of the file: never copy them into edit_file.
        """
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise sdk.Failed("start must be a line number from 1", "invalid_argument")
        if end is not None and (isinstance(end, bool) or not isinstance(end, int) or end < start):
            raise sdk.Failed("end must be a line number at or after start", "invalid_argument")
        st = sdk.fs.stat(path)
        if st["is_dir"]:
            raise sdk.Failed(f"{path} is a folder; list it with list_files", "invalid_argument")
        kind = SHOWN.get(path.rsplit(".", 1)[-1].lower()) if "." in path else None
        if kind and st["size"]:
            self._remember(sdk, st)
            return {"text": f"{path}: {kind}, {st['size']:,} bytes. It is attached: you are shown the file itself.",
                    "attachments": [st["path"]]}
        if st["size"] and looks_binary(sdk.fs.read_bytes(path, 0, 4096)):
            self._remember(sdk, st)
            return f"{path}: binary file, {st['size']} bytes; not shown as text"
        text = sdk.fs.read(path)
        self._remember(sdk, st)                # as it was before the read: a change during it counts as a change
        return view(text, start, end, numbers=bool(line_numbers), cap=READ_CAP)

    @capability("tools", kind="tool", label="write a file")
    def write_file(self, sdk, path: str, text: str) -> str:
        """Write text to a file, creating it (and missing folders) or replacing what was there.

        Replacing a file that exists needs a read_file of it first in this
        conversation, and is refused if it changed since. Prefer edit_file for a change
        to part of a file.

        Args:
            path: The file to write; a relative path is inside the workspace.
            text: The whole new content of the file.
        """
        if not isinstance(text, str):
            raise sdk.Failed("text must be a string", "invalid_argument")
        with self.writing:
            self._gate(sdk, path, "write it")
            written = sdk.fs.write(path, text)
            self._wrote(sdk, path)
        return f"wrote {len(text.encode('utf-8'))} bytes to {written.get('path', path)}"

    @capability("tools", kind="tool", label="edit a file")
    def edit_file(self, sdk, path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Replace one exact passage of a file with another.

        The passage must occur exactly once, unless replace_all is set: the edit
        is refused when it is missing or appears several times (give more
        surrounding lines then). The file must have been read with read_file in
        this conversation, and not changed since.

        Args:
            path: The file to edit; a relative path is inside the workspace.
            old: The exact text to replace, whitespace and newlines included, without
                the line numbers read_file puts in front.
            new: The text to put in its place; "" deletes the passage.
            replace_all: Replace every occurrence of old instead of exactly one.
        """
        if not isinstance(old, str) or not isinstance(new, str):
            raise sdk.Failed("old and new must be strings", "invalid_argument")
        if not old:
            raise sdk.Failed("old must not be empty", "invalid_argument")
        with self.writing:
            self._gate(sdk, path, "edit it")
            text = sdk.fs.read(path)
            hits = text.count(old)
            if hits == 0 and "\r\n" in text and "\r" not in old:    # a CRLF file: read_file showed it without the \r
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
                hits = text.count(old)
            if hits == 0:
                if pasted_prefixes(old):
                    raise sdk.Failed(f"{path}: the text to replace was not found. Its lines begin with line "
                                     "numbers like '12| ' - those come from read_file and are not in the file; "
                                     "copy the text without them (or read with line_numbers=False)", "not_found")
                raise sdk.Failed(f"{path}: the text to replace was not found; read the file and copy it exactly",
                                 "not_found")
            if hits > 1 and not replace_all:
                raise sdk.Failed(f"{path}: the text to replace occurs {hits} times; include more of its "
                                 "surroundings so it matches once, or pass replace_all=true", "invalid_argument")
            edited = text.replace(old, new) if replace_all else text.replace(old, new, 1)
            sdk.fs.write(path, edited)
            self._wrote(sdk, path)
        what = f"{hits} occurrence(s)" if replace_all else f"{len(old.splitlines())} line(s) with {len(new.splitlines())}"
        return f"edited {path}: replaced {what}; the file has {len(edited.splitlines())} line(s) now"

    @capability("tools", kind="tool", label="list files")
    def list_files(self, sdk, path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
        """List what a folder holds, one entry per line; folders end with a slash.

        Args:
            path: The folder to list; "." is the workspace.
            pattern: A glob to keep only matching names, e.g. "*.py" ("**/*.py" at any depth).
            recursive: Whether to walk into subfolders.
        """
        found = sdk.fs.list(path, glob=pattern, recursive=recursive, details=True)
        root = found["root"]
        lines = []
        for entry in found["entries"]:
            rel = under(entry["path"], root)
            if entry.get("is_dir"):
                lines.append(f"{rel}/")
            else:
                size = entry.get("size")
                lines.append(f"{rel}  ({size} bytes)" if size is not None else rel)
        if not lines:
            lines.append("(nothing)")
        if found.get("truncated") or found.get("scan_truncated"):
            lines.append("[the list was cut short; narrow the pattern or the folder]")
        return "\n".join(lines)

    @capability("tools", kind="tool", label="search files for text")
    def search_files(self, sdk, pattern: str, path: str = ".", regex: bool = False, glob: str = "",
                     case_insensitive: bool = False, context_lines: int = 0, mode: str = "content",
                     limit: int = 100) -> str:
        """Find text in the files under a folder; "file:line: text" per hit, newest files first.

        Args:
            pattern: The text to look for; a plain string unless regex is set.
            path: The folder (or single file) to search; "." is the workspace.
            regex: Treat pattern as a Python regular expression.
            glob: Only search files whose path matches, e.g. "**/*.py" ("*.py" is the top folder only).
            case_insensitive: Match regardless of upper and lower case.
            context_lines: Lines of context to show around each hit (0 to 10).
            mode: "content" for the matching lines, "files" for just the file names,
                "count" for the number of hits per file.
            limit: At most this many hits (or files) come back, 1 to 500.
        """
        if mode not in ("content", "files", "count"):
            raise sdk.Failed('mode must be "content", "files" or "count"', "invalid_argument")
        if isinstance(context_lines, bool) or not isinstance(context_lines, int) or not 0 <= context_lines <= 10:
            raise sdk.Failed("context_lines must be a whole number from 0 to 10", "invalid_argument")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise sdk.Failed("limit must be a whole number from 1 to 500", "invalid_argument")
        found = sdk.fs.search(pattern, path=path, glob=glob, regex=bool(regex), mode=mode,
                              case_insensitive=bool(case_insensitive), context_lines=context_lines, limit=limit)
        root = found.get("root", "")
        lines = []
        for hit in found["results"]:
            if mode == "count" and isinstance(hit, (list, tuple)):
                lines.append(f"{under(str(hit[0]), root)}: {hit[1]}")
            elif mode == "files":
                lines.append(under(str(hit), root))
            else:
                lines.append(str(hit))
        lines = lines or ["(no matches)"]
        notes = []
        if found.get("truncated"):
            notes.append(f"stopped at the limit of {limit}; narrow the search or raise limit")
        if found.get("scan_truncated"):
            notes.append("the search was cut short; narrow the folder or the glob")
        if found.get("skipped_binary"):
            notes.append(f"{found['skipped_binary']} binary file(s) skipped")
        if found.get("skipped_large"):
            notes.append(f"{found['skipped_large']} large file(s) skipped")
        if notes:
            lines.append("[" + "; ".join(notes) + "]")
        return cap_head("\n".join(lines), OUTPUT_CAP, "narrow the pattern, the folder or the glob, or lower limit")

    # --- programs -------------------------------------------------------------------------

    @capability("tools", kind="tool", exclusive=True, label="run a command")
    def run_command(self, sdk, command: list[str] | str, cwd: str | None = None, timeout: int = 120) -> str:
        """Run a command to completion and return its exit code and output.

        Args:
            command: The program and its arguments as a list, e.g. ["git", "status"];
                or one string for a shell line with pipes or && (each command on it
                is judged by itself; a line with $ or > always needs the person's approval).
            cwd: The folder to run it in; a relative path is inside the workspace.
            timeout: Seconds to wait before the command is killed, 1 to 600.
        """
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 600:
            raise sdk.Failed("timeout must be a number of seconds from 1 to 600", "invalid_argument")
        if isinstance(command, str):
            result = sdk.proc.run(command, timeout=float(timeout), cwd=cwd, shell="default")
        else:
            result = sdk.proc.run(command, timeout=float(timeout), cwd=cwd)
        parts = [f"$ {result['command']}", f"exit code: {result['code']}"]
        if result.get("changed"):                       # the files it named that it changed (a guess the disk confirmed)
            parts.append("changed: " + ", ".join(f"{c['path']} ({c['change']})" for c in result["changed"]))
        if result["stdout"]:
            parts.append("stdout:\n" + result["stdout"].rstrip("\n"))
        if result["stderr"]:
            parts.append("stderr:\n" + result["stderr"].rstrip("\n"))
        if result.get("truncated"):
            parts.append("[the kernel cut the command's output at its own limit]")
        return cap_output("\n".join(parts), OUTPUT_CAP)

    # --- looking things up ----------------------------------------------------------------

    @capability("tools", kind="tool", label="look up the SDK, docs, plugins and tools")
    def info(self, sdk, topic: str = "", name: str = "", section: str = "") -> str:
        """Look up how Second Brain works, from the running system: the SDK guide, the docs,
        the plugins and their state and settings, the kinds, the tools, the callable methods, the
        web app's pages (where things are, by address), and what the person always allowed or
        denied (permissions). Search finds words in all of them: use it first when you do not
        know where something is or what it is called.

        With no topic: the list of topics. With a topic and no name: an overview,
        one line per entry. With a name: that one entry in full.

        Args:
            topic: "search", "sdk", "docs", "plugins", "kinds", "tools", "methods", "pages" or
                "permissions"; "" for the list of topics.
            name: For search, the words to find ("api key"). Else one entry of the topic: a section
                number or title, or a method (sdk), a file (docs), a plugin (plugins, pages), a kind, a tool, or a
                method ("fs.read") or capability ("fs").
            section: For topic "docs": a section of the file given as name, by number or title.
        """
        topic = (topic or "").strip().upper()          # compared in capitals, as topics.TOPICS lists them
        name = (name or "").strip()
        if not topic:
            return topics.menu()
        method = name.removeprefix("sdk.")
        if topic == "SDK" and re.fullmatch(r"[a-z_]+\.[a-z_]+", method):    # "fs.write": a method, not a section
            topic, name = "METHODS", method
        if topic == "SDK":
            path = topics.docs_folder(sdk) + "/SDK.md"
            answer = topics.markdown(sdk, path, "SDK.md", name or section, 'info(topic="sdk", name=...)', INFO_CAP)
        elif topic == "DOCS":
            answer = topics.docs(sdk, name, (section or "").strip(), INFO_CAP)
        elif topic == "PLUGINS":
            answer = topics.plugins(sdk, name)
        elif topic == "KINDS":
            answer = topics.kinds(sdk, name)
        elif topic == "TOOLS":
            answer = topics.tools(sdk, name)
        elif topic == "METHODS":
            answer = topics.methods(sdk, name)
        elif topic == "PERMISSIONS":
            answer = topics.permissions(sdk)
        elif topic == "PAGES":
            answer = topics.pages(sdk, name)
        elif topic == "SEARCH":
            answer = topics.search(sdk, name, INFO_CAP)
        else:
            raise sdk.Failed(f"no topic '{topic.lower()}'.\n" + topics.menu(), "invalid_argument")
        hint = "pass name= for one entry" if not name else "ask for a smaller part (a subsection, or one method)"
        return cap_head(answer, INFO_CAP, hint)

    @capability("tools", kind="tool", label="check a plugin's or script's code")
    def validate(self, sdk, path: str) -> str:
        """Check a plugin file or folder the way Second Brain will before loading it, and say
        whether it is loaded; or a script, before it runs. Run it after every change to a plugin: a
        broken plugin does not load, and nothing else tells you. It changes nothing: what the code
        declares in pre_approve and is not allowed yet, it names; the person allows it on the
        Permissions page (/http/permissions), or when a script is scheduled.

        Args:
            path: The plugin file or folder; a relative path is inside the plugins folder
                ("notes.py", "notes/"); "plugins/notes.py" works too. A script is
                "scripts/<name>.py" or "scripts/<name>/".
        """
        if not isinstance(path, str) or not path.strip():
            raise sdk.Failed("path must name a plugin file or folder", "invalid_argument")
        target = path.strip()
        if target.replace("\\", "/").startswith("scripts/"):
            return self._validate_script(sdk, path, target.replace("\\", "/")[len("scripts/"):].strip("/"))
        if target.startswith("plugins/") or target.startswith("plugins\\"):
            target = target[len("plugins/"):]
        report = sdk.plugins.validate(target)
        if not report.get("ok"):
            text = report.get("verdict") or "\n".join(["Will not load. Fix these:"]
                                                      + [f"  {e}" for e in report.get("errors", [])])
            raise sdk.Failed(f"{path}: {text}", "invalid")
        name = report.get("name", "")
        lines = [f"{path}: {report.get('verdict') or 'passes'}"]
        entry = next((p for p in sdk.plugins.list() if p["name"] == name), None)
        if entry is None:
            lines.append(f"The plugin '{name}' is not picked up yet; saved plugins load within a second or two - "
                         f'check again with info(topic="plugins", name="{name}").')
        elif entry["state"] == "active":
            lines.append(f"The plugin '{name}' is active (if you saved it just now, it reloads within a "
                         "second or two).")
        elif entry["state"] == "failed":
            lines.append(f"The plugin '{name}' failed to load: {entry.get('error') or 'no reason given'}. "
                         "Fix it and save again; it is tried again then.")
        elif entry["state"] == "pending":
            lines.append(f"The plugin '{name}' is waiting: {entry.get('error') or 'for what it requires'}.")
        else:
            lines.append(f"The plugin '{name}' is {entry['state']}; check again in a second or two.")
        for note in report.get("notes") or []:             # such as a kind nobody defines (a misspelt one)
            lines.append(f"note: {note}")
        return "\n".join(lines + _unapproved(report.get("unapproved")))

    @staticmethod
    def _validate_script(sdk, path, name):
        """validate() for a script: what scripts.list says of it."""
        stem = name[:-len("/main.py")] if name.endswith("/main.py") else name
        found = next((s for s in sdk.scripts.list() if s["tree"] == "workspace" and s["name"] in (stem, stem + ".py")), None)
        if found is None:
            raise sdk.Failed(f"{path}: no script by that name in the workspace's scripts folder", "not_found")
        if found["error"]:
            raise sdk.Failed(f"{path}: {found['error']}", "invalid")
        entries = ", ".join(found["functions"]) or "none: give it a def main(sdk)"
        return "\n".join([f"{path}: passes. Entry functions: {entries}."] + _unapproved(found.get("unapproved")))

    # --- the person, the plan, the database ------------------------------------------------

    @capability("tools", kind="tool", exclusive=True, label="ask you a question")
    def ask_question(self, sdk, question: str, type: str = "text", options: list | None = None,
                     default: str | int | float | bool | list | dict | None = None, list: bool = False) -> str:
        """Ask the person a question and wait for the answer. Use it when you cannot go on
        without their choice; do not ask what you can find out yourself.

        Args:
            question: The question, in plain words.
            type: "text", "choice" (one of options), "boolean", "integer", "number", "file" or
                "folder" (the person picks one; the answer is its full path), or "json" (an
                object of names and values).
            options: For "choice": the possible answers, as strings.
            default: The answer to suggest.
            list: True for a list of answers of the type (several files, several choices).
        """
        if not isinstance(question, str) or not question.strip():
            raise sdk.Failed("question must be text", "invalid_argument")
        if options and type == "text":
            type = "choice"
        if options and type != "choice":
            raise sdk.Failed("options are for a choice: type='choice'", "invalid_argument")
        title, body = question.strip(), ""
        if len(title) > 200:
            title, body = "A question from the assistant", question.strip()
        one = {"type": "string", "enum": options} if type == "choice" else \
            {"type": "string", "format": type} if type in ("file", "folder") else {"type": "object"} if type == "json" else \
            {"type": {"text": "string"}.get(type, type)}
        schema = {"type": "array", "items": one} if list else one
        answer = sdk.dialog.ask(title, body, schema={**schema, **({"default": default} if default is not None else {})})
        if answer is None:
            return "The person did not answer (they closed the question)."
        return f"The person answered: {answer if isinstance(answer, str) else json.dumps(answer)}"

    @capability("tools", kind="tool", label="keep the plan")
    def todo(self, sdk, items: list[dict]) -> str:
        """Keep the plan for this conversation: send the WHOLE list every time (it replaces the last).

        Use it for work of several steps: write the steps, mark one "doing" while you
        work on it, and "done" when it is finished; add steps as you find them. [] clears the
        plan. The person sees it beside the chat, as you last sent it.

        Args:
            items: The steps in order, each {"text": "...", "status": "todo" | "doing" | "done"}.
        """
        try:
            plan = _plan_items(items)
        except ValueError as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        if not plan:
            return "The plan is empty."
        done = sum(1 for p in plan if p["status"] == "done")
        lines = [f"Plan ({done} of {len(plan)} done):"]
        lines += [f"{STATUSES[p['status']]} {p['text']}" for p in plan]
        return "\n".join(lines)

    @capability("tools", label="read a conversation's plan")
    def plan(self, sdk, conversation: str) -> list:
        """A conversation's plan as its last todo call on its path kept it, so an undo takes it back and a
        copy keeps it. A task forked from a chat does not take that chat's plan; until its first todo call,
        a task's plan is the steps it was started with (its meta "plan").

        Args:
            conversation: The conversation's id.

        Returns:
            [{text, status}], status todo, doing or done; [] when it has none.
        """
        info = sdk.conversations.info(conversation)
        start = info["forked_at"] if info["meta"].get("kind") == "task" else ""
        kept, answered = False, {}               # whether a todo call was answered without an error, and the answers seen
        for node in self._back(sdk, conversation, start):       # (an answer pairs with the latest call of its id: ids repeat)
            body = node["body"]
            if node["kind"] == "ToolAnswered":
                answered[body.get("call_id")] = not body.get("error")
            elif node["kind"] == "ToolCalled" and answered.pop(body.get("call_id"), False) and body.get("tool") in ("todo", "tools__todo"):
                kept = True
                try:
                    return _plan_items((body.get("args") or {}).get("items"))
                except ValueError:
                    continue
        if not kept and info["meta"].get("kind") == "task":
            try:
                return _plan_items(info["meta"].get("plan") or [])
            except ValueError:
                pass
        return []

    @staticmethod
    def _back(sdk, conversation, start):
        """A conversation's nodes from its end back to the node start, a page at a time, the ones a compaction covers too:
        a long chat is more than one read can hand back, and what is looked for is near the end."""
        before, more = "", True
        while more:
            page = sdk.conversations.tail(conversation, 200, before)
            for node in reversed(page["nodes"]):
                if node["id"] == start:
                    return
                yield node
            before, more = page["nodes"][0]["id"] if page["nodes"] else "", page["more"]

    @capability("tools", kind="tool", label="read from the database")
    def sql_query(self, sdk, sql: str, params: list | None = None) -> str:
        """Run a read-only SQL query (SELECT, WITH, or PRAGMA table_info) on the shared
        SQLite database and return the rows. sqlite_master lists the tables.

        Args:
            sql: One read-only statement; use ? placeholders for values.
            params: Values for the placeholders, in order.
        """
        if not isinstance(sql, str) or not sql.strip():
            raise sdk.Failed("sql must be a statement", "invalid_argument")
        try:
            rows = sdk.db.query(sql, params, 200)
        except sdk.Failed as exc:
            if exc.code in ("not_found", "unavailable") and "db" in str(exc):
                raise sdk.Failed("there is no database to query: the database plugin is not running "
                                 '(see info(topic="plugins", name="database"))', "unavailable") from None
            raise
        if not rows:
            return "(no rows)"
        columns = list(rows[0])
        lines = [" | ".join(columns)]
        for row in rows:
            lines.append(" | ".join(_cell(row.get(c)) for c in columns))
        more = "; there may be more: add LIMIT and OFFSET" if len(rows) >= 200 else ""
        lines.append(f"({len(rows)} row(s){more})")
        return cap_head("\n".join(lines), OUTPUT_CAP, "select fewer columns or rows")


def _cell(value) -> str:
    """One value as table text: bytes by size, long text cut, newlines flattened."""
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if value is None:
        return "NULL"
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= 200 else text[:200] + "..."


def _plan_items(items):
    """A todo list, checked: [{text, status}]. ValueError says what is wrong."""
    if not isinstance(items, list):
        raise ValueError('items must be a list of {"text", "status"}')
    plan = []
    for i, item in enumerate(items, 1):
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ValueError(f'item {i} needs a "text"')
        status = str(item.get("status") or "todo").strip().lower()
        if status not in STATUSES:
            raise ValueError(f'item {i}: status must be "todo", "doing" or "done", not "{status}"')
        plan.append({"text": " ".join(item["text"].split()), "status": status})
    return plan


def _unapproved(calls):
    """validate()'s line about what the code declares in pre_approve and is not always allowed yet."""
    if not calls:
        return []
    shown = "; ".join(f"{key}: {', '.join(entries)}" for key, entries in calls.items())
    return [f"Not allowed yet, of what it declares in pre_approve: {shown}. Only the person can allow it, on the "
            "Permissions page (/http/permissions) or when a script is scheduled; until then each call asks as it happens."]
