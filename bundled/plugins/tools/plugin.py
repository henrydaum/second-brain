"""The bundled tools: the model's hands on the workspace.

Every member here is a tool (kind `tool`, defined by the agent plugin) that
wraps one of the floor's built-in calls — sdk.fs, sdk.proc, sdk.scripts — and
hands the answer back as text a model can read. The tools carry no rules of
their own: what each one may touch is judged by the built-in call it makes,
on the chain the agent's call started.
"""

import json

from secondbrain import Plugin, capability

from .text import cap_output, under, window

OUTPUT_CAP = 16 * 1024                         # characters of command output a result may carry


class Tools(Plugin):
    name = "tools"
    description = "Read, write, edit, list and search files; run commands and scripts."

    # --- files ----------------------------------------------------------------------------

    @capability("tools", kind="tool", label="read a file")
    def read_file(self, sdk, path: str, start: int = 1, end: int | None = None) -> str:
        """Read a text file, or a window of its lines.

        Args:
            path: The file to read; a relative path is inside the workspace.
            start: The first line to return, counted from 1.
            end: The last line to return (inclusive); omit it for everything from start on.
        """
        if isinstance(start, bool) or not isinstance(start, int) or start < 1:
            raise sdk.Failed("start must be a line number from 1", "invalid_argument")
        if end is not None and (isinstance(end, bool) or not isinstance(end, int) or end < start):
            raise sdk.Failed("end must be a line number at or after start", "invalid_argument")
        return window(sdk.fs.read(path), start, end)

    @capability("tools", kind="tool", label="write a file")
    def write_file(self, sdk, path: str, text: str) -> str:
        """Write text to a file, creating it (and missing folders) or replacing what was there.

        Args:
            path: The file to write; a relative path is inside the workspace.
            text: The whole new content of the file.
        """
        if not isinstance(text, str):
            raise sdk.Failed("text must be a string", "invalid_argument")
        written = sdk.fs.write(path, text)
        return f"wrote {len(text.encode('utf-8'))} bytes to {written.get('path', path)}"

    @capability("tools", kind="tool", label="edit a file")
    def edit_file(self, sdk, path: str, old: str, new: str) -> str:
        """Replace one exact passage of a file with another.

        The passage must occur exactly once: the edit is refused when it is
        missing or appears several times (give more surrounding lines then).

        Args:
            path: The file to edit; a relative path is inside the workspace.
            old: The exact text to replace, whitespace and newlines included.
            new: The text to put in its place; "" deletes the passage.
        """
        if not isinstance(old, str) or not isinstance(new, str):
            raise sdk.Failed("old and new must be strings", "invalid_argument")
        if not old:
            raise sdk.Failed("old must not be empty", "invalid_argument")
        text = sdk.fs.read(path)
        hits = text.count(old)
        if hits == 0:
            raise sdk.Failed(f"{path}: the text to replace was not found; read the file and copy it exactly",
                             "not_found")
        if hits > 1:
            raise sdk.Failed(f"{path}: the text to replace occurs {hits} times; include more of its "
                             "surroundings so it matches once", "invalid_argument")
        edited = text.replace(old, new, 1)
        sdk.fs.write(path, edited)
        return (f"edited {path}: replaced {len(old.splitlines())} line(s) with "
                f"{len(new.splitlines())}; the file has {len(edited.splitlines())} line(s) now")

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
    def search_files(self, sdk, pattern: str, path: str = ".") -> str:
        """Find lines containing a text in the files under a folder; "file:line: text" per hit.

        Args:
            pattern: The text to look for (a plain string, not a regular expression).
            path: The folder (or single file) to search; "." is the workspace.
        """
        found = sdk.fs.search(pattern, path=path)
        lines = list(found["results"]) or ["(no matches)"]
        notes = []
        if found.get("truncated") or found.get("scan_truncated"):
            notes.append("the search was cut short; narrow the folder")
        if found.get("skipped_binary"):
            notes.append(f"{found['skipped_binary']} binary file(s) skipped")
        if found.get("skipped_large"):
            notes.append(f"{found['skipped_large']} large file(s) skipped")
        if notes:
            lines.append("[" + "; ".join(notes) + "]")
        return "\n".join(lines)

    # --- programs -------------------------------------------------------------------------

    @capability("tools", kind="tool", exclusive=True, label="run a command")
    def run_command(self, sdk, command: list[str] | str, cwd: str | None = None) -> str:
        """Run a command to completion and return its exit code and output.

        Args:
            command: The program and its arguments as a list, e.g. ["git", "status"];
                or one string for a shell line with pipes or && (a shell line always
                needs the person's approval).
            cwd: The folder to run it in; a relative path is inside the workspace.
        """
        if isinstance(command, str):
            result = sdk.proc.run(command, cwd=cwd, shell="default")
        else:
            result = sdk.proc.run(command, cwd=cwd)
        parts = [f"$ {result['command']}", f"exit code: {result['code']}"]
        if result["stdout"]:
            parts.append("stdout:\n" + result["stdout"].rstrip("\n"))
        if result["stderr"]:
            parts.append("stderr:\n" + result["stderr"].rstrip("\n"))
        if result.get("truncated"):
            parts.append("[the floor cut the command's output at its own limit]")
        return cap_output("\n".join(parts), OUTPUT_CAP)

    @capability("tools", kind="tool", label="run a script")
    def run_script(self, sdk, name: str, entry: str = "main", args: dict = {}) -> str:
        """Run one of the workspace's scripts and return what it answers.

        Args:
            name: The script: a file ("count.py") or a folder script ("count") in the scripts folder.
            entry: The function to run; "main" unless the script offers another.
            args: Keyword arguments for the function, by name.
        """
        if not isinstance(args, dict):
            raise sdk.Failed("args must be an object of keyword arguments", "invalid_argument")
        result = sdk.scripts.run(name, entry=entry, **args)
        if isinstance(result, str):
            return result
        return json.dumps(result, indent=2, ensure_ascii=False, default=str)
