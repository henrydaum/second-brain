"""Skills: procedures the agent has written down, to follow again.

A skill is a folder <workspace>/skills/<name>/ holding SKILL.md, whose first line is
"description: <one line>" and whose rest is the procedure in plain Markdown. Other files in the
folder are the skill's own scripts and templates. The person can read and edit all of it.

The model sees one line per skill in its system prompt (name: description), which changes only
when a skill is added, removed or its description changes, so the prompt cache keeps hitting;
use_skill reads one in full. save_skill writes one.

Seed skills ship in this plugin's seed/ folder; on_install copies each one into the workspace
unless a skill of that name is already there. After that they are the person's (and the
agent's) to change or delete; they are not copied again.
"""

import posixpath
import re
from threading import Lock

from secondbrain import Plugin, capability

FOLDER = "skills"                 # in the workspace
INDEX_LINES = 50                  # skills named in the system prompt
DESCRIPTION_CAP = 160             # characters of a description shown in the index
READ_CAP = 30_000                 # characters of one SKILL.md that use_skill answers
FILES_SHOWN = 50                  # other files of a skill that use_skill names


class Skills(Plugin):
    name = "skills"
    description = "Reusable procedures the agent reads when they fit and writes when it works something out."

    def on_load(self, sdk):
        self.lock = Lock()
        self.described = {}       # skill name -> ((mtime, size), description): the index without rereading

    def on_install(self, sdk):
        """Copy the seed skills into the workspace, each unless a skill of its name is there."""
        seed = self._seed_folder(sdk)
        if not seed:
            sdk.log.warning("skills: no seed folder found; no skills were copied")
            return
        for entry in sdk.fs.list(seed, details=True)["entries"]:
            if not entry["is_dir"] or sdk.fs.exists(f"{FOLDER}/{entry['name']}"):
                continue
            files = sdk.fs.list(entry["path"], recursive=True, files_only=True)["entries"]
            for path in files:
                rel = under(path, entry["path"])
                sdk.fs.move(path, f"{FOLDER}/{entry['name']}/{rel}", copy=True)
            sdk.log.info(f"skills: copied the seed skill {entry['name']}")

    # --- the prompt ------------------------------------------------------------------------

    @capability("skills", kind="prompt", where="system", label="list the agent's skills")
    def index(self, sdk, conversation: str) -> str:
        """One line per skill for the system prompt; stable while the skills are."""
        skills = self._skills(sdk)
        if not skills:
            return (f"Skills: none yet. save_skill(name, description, text) writes a procedure you worked out "
                    f"to {FOLDER}/<name>/SKILL.md, to follow again later.")
        lines = ["Skills you can use (use_skill to read one):"]
        lines += [f"- {name}: {text}" for name, text in skills[:INDEX_LINES]]
        if len(skills) > INDEX_LINES:
            lines.append(f"... and {len(skills) - INDEX_LINES} more in {FOLDER}/.")
        return "\n".join(lines)

    # --- the tools -------------------------------------------------------------------------

    @capability("skills", kind="tool", label="read a skill")
    def use_skill(self, sdk, name: str) -> str:
        """Read a skill - a procedure written down earlier - before doing the work it describes.

        The skills and what each is for are listed in the system prompt. Read the one that
        fits the task before you start, then follow it; where it turns out wrong or out of
        date, fix it with save_skill. Answers the skill's text and the other files in its
        folder (scripts, templates), which you can read or run from there.

        Args:
            name: The skill's name, as listed (e.g. "write-a-plugin").
        """
        slug = skill_name(sdk, name)
        folder = f"{FOLDER}/{slug}"
        path = f"{folder}/SKILL.md"
        if not sdk.fs.exists(path):
            known = [n for n, _ in self._skills(sdk)]
            raise sdk.Failed(f"there is no skill '{slug}'; the skills are: {', '.join(known) or 'none yet'}",
                             "not_found")
        text = sdk.fs.read(path)
        if len(text) > READ_CAP:
            text = text[:READ_CAP] + f"\n[cut at {READ_CAP} characters; read the rest with read_file]"
        listed = sdk.fs.list(folder, recursive=True, files_only=True)
        others = sorted(under(p, listed["root"]) for p in listed["entries"])
        others = [p for p in others if p != "SKILL.md"]
        out = [f"Skill '{slug}' ({path}):", "", text.rstrip()]
        if others:
            out += ["", f"Other files in {folder}/:"] + [f"- {p}" for p in others[:FILES_SHOWN]]
            if len(others) > FILES_SHOWN:
                out.append(f"... and {len(others) - FILES_SHOWN} more")
        return "\n".join(out)

    @capability("skills", kind="tool", label="save a skill")
    def save_skill(self, sdk, name: str, description: str, text: str) -> str:
        """Write down a procedure you worked out, so you (or a helper) can follow it next time;
        or improve an existing one. Replaces the skill's SKILL.md if it exists; read it with
        use_skill first and keep what still holds.

        Save a skill when a task took real working out and will come up again: the steps in
        order, the commands or code that worked, the traps and how you got past them, and how
        to check the result. Write it for a reader who has not seen this conversation.

        Args:
            name: A short name of lowercase words joined by "-", e.g. "release-notes"; it names
                the folder skills/<name>/.
            description: One line saying when to use it, e.g. "Draft release notes from the
                git log since the last tag". It is what the skills list shows.
            text: The procedure, in Markdown. Put scripts or templates it needs in the
                skill's folder with write_file and mention them here.
        """
        slug = skill_name(sdk, name)
        line = " ".join(str(description or "").split())
        if line.lower().startswith("description:"):
            line = line[len("description:"):].strip()
        if not line:
            raise sdk.Failed("description must say, in one line, when to use the skill", "invalid_argument")
        if not isinstance(text, str) or not text.strip():
            raise sdk.Failed("text must hold the procedure", "invalid_argument")
        body = text.strip("\n")
        first, _, rest = body.partition("\n")
        if first.strip().lower().startswith("description:"):        # the model wrote the line itself too
            body = rest.strip("\n")
        path = f"{FOLDER}/{slug}/SKILL.md"
        with self.lock:
            existed = sdk.fs.exists(path)
            sdk.fs.write(path, f"description: {line}\n\n{body.rstrip()}\n")
        return f"{'Updated' if existed else 'Saved'} the skill '{slug}' in {path}."

    # --- helpers ---------------------------------------------------------------------------

    def _skills(self, sdk):
        """[(name, description)] for every skills/<name>/SKILL.md, by name; cached by mtime and size."""
        try:
            listed = sdk.fs.list(FOLDER, glob="*/SKILL.md", recursive=True, files_only=True,
                                 details=True)["entries"]
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return []
            raise
        out = []
        for e in listed:
            name = posixpath.basename(posixpath.dirname(e["path"].replace("\\", "/")))
            key = (e.get("mtime"), e.get("size"))
            with self.lock:
                cached = self.described.get(name)
            if cached and cached[0] == key:
                text = cached[1]
            else:
                try:
                    text = description_of(sdk.fs.read(f"{FOLDER}/{name}/SKILL.md"))
                except sdk.Failed:
                    continue
                with self.lock:
                    self.described[name] = (key, text)
            out.append((name, text))
        return sorted(out)

    def _seed_folder(self, sdk):
        """This plugin's seed/ folder, in whichever tree the running copy came from."""
        try:
            for p in sdk.plugins.list():
                if p.get("name") == self.name and p.get("path"):
                    path = p["path"].replace("\\", "/")
                    folder = posixpath.dirname(path) if path.endswith(".py") else path
                    if sdk.fs.exists(f"{folder}/seed"):
                        return f"{folder}/seed"
        except sdk.Failed:
            pass
        fallback = posixpath.join(sdk.paths.get("bundled"), "plugins", "skills", "seed")
        return fallback if sdk.fs.exists(fallback) else ""


def skill_name(sdk, name) -> str:
    """A skill's folder name: lowercase words joined by '-' ("Write a plugin" -> write-a-plugin).

    Args:
        sdk: The sdk of the call, for its Failed.
        name: The name as given; "skills/x", "x/" and "x/SKILL.md" are understood too.
    """
    text = str(name or "").strip().lower().replace("\\", "/")
    if text.startswith(FOLDER + "/"):
        text = text[len(FOLDER) + 1:]
    if text.endswith("/skill.md"):
        text = text[:-len("/skill.md")]
    text = text.replace("'", "")
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60].strip("-")
    if not slug:
        raise sdk.Failed('name must name the skill in a few words, e.g. "release-notes"', "invalid_argument")
    return slug


def under(path: str, root: str) -> str:
    """path relative to the folder root it is inside, with '/' ("/a/skills/x/t.md", "/a/skills/x" -> "t.md").

    Args:
        path: A path under root, as sdk.fs.list answers it.
        root: The folder.
    """
    path, root = path.replace("\\", "/"), root.replace("\\", "/").rstrip("/") + "/"
    return path[len(root):] if path.startswith(root) else posixpath.basename(path)


def description_of(text: str) -> str:
    """The one-line description from a SKILL.md: its 'description:' first line, else its first line."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("description:"):
            line = line[len("description:"):].strip()
        else:
            line = line.lstrip("#").strip()
        return line if len(line) <= DESCRIPTION_CAP else line[:DESCRIPTION_CAP - 3] + "..."
    return "(no description)"
