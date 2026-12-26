"""Skills: procedures written down, to follow again.

A skill is a folder <name>/ holding SKILL.md, whose first line is "description: <one line>" and whose rest is the
procedure in plain Markdown. One in the open Agent Skills format (agentskills.io), whose description is in a YAML
header, is read too. Other files in the folder are the skill's own scripts and templates. Skills come from
two places:

    <workspace>/skills/<name>/          the agent's and the person's own: save_skill writes here
    <plugin>/skills/<name>/             a running plugin's, shipped with it (this plugin's own, the http plugin's
                                        write-a-page...): read where they are, so an edit to one is seen at once

A workspace skill of the same name as a plugin's is used instead of it: that is how a plugin's skill is changed
(save_skill writes the workspace copy; a plugin's folder is its code, not the agent's to edit). Only running
plugins' skills count: a stopped plugin's would describe tools that are not there.

The model sees one line per skill in its context note (name: description); when a skill is added, removed or
redescribed, a new context note is added to the conversation, and the cached prefix before it stays. use_skill
reads one in full. save_skill writes one. The page /skills shows them all.
"""

import posixpath
import re
from threading import Lock

from kernel import Plugin, capability, observe

FOLDER = "skills"                 # in the workspace, and in a plugin's folder
INDEX_LINES = 50                  # skills named in the context note
DESCRIPTION_CAP = 160             # characters of a description shown in the index
READ_CAP = 30_000                 # characters of one SKILL.md that use_skill answers
FILES_SHOWN = 50                  # other files of a skill that use_skill names and the page lists


class Skills(Plugin):
    name = "skills"
    description = "Reusable procedures the agent reads when they fit and writes when it works something out."

    def on_load(self, sdk):
        self.lock = Lock()
        self.described = {}       # SKILL.md path -> ((mtime, size), description): the index without rereading
        self.shipped = {}         # a plugin's skills folder -> its skills: they change only with the plugin, whose
                                  # edit or reload is a "plugins" event (the workspace's own folder is read each time)
        self._know_plugins(sdk)

    @observe("plugins")
    def _plugins_changed(self, sdk, event):
        """A plugin came, went, changed state or was edited: which ones have skills may have changed."""
        self._know_plugins(sdk)

    def _know_plugins(self, sdk):
        """The running plugins that have a skills folder, {name: folder}: looked up when plugins change, not every
        time the index is built (which is every step of a turn)."""
        found = {}
        for p in sdk.plugins.list():
            folder = (p.get("path") or "").replace("\\", "/").rstrip("/") + f"/{FOLDER}"
            if (p.get("state") == "active" or p["name"] == self.name) and p.get("path") and sdk.fs.exists(folder):
                found[p["name"]] = folder
        with self.lock:
            self.shipping, self.shipped = found, {}

    # --- the prompt ------------------------------------------------------------------------

    @capability("skills", kind="prompt", where="context", label="list the agent's skills")
    def index(self, sdk, conversation: str) -> str:
        """One line per skill, for the context note (see memory.index for why not the system prompt)."""
        skills = self._skills(sdk)
        if not skills:
            return (f"Skills: none yet. save_skill(name, description, text) writes a procedure you worked out "
                    f"to {FOLDER}/<name>/SKILL.md, to follow again later.")
        lines = ["Skills you can use (use_skill to read one):"]
        lines += [f"- {s['name']}: {s['description']}" for s in skills[:INDEX_LINES]]
        if len(skills) > INDEX_LINES:
            lines.append(f"... and {len(skills) - INDEX_LINES} more; the page /skills lists them all.")
        return "\n".join(lines)

    # --- the tools -------------------------------------------------------------------------

    @capability("skills", kind="tool", label="read a skill")
    def use_skill(self, sdk, name: str) -> str:
        """Read a skill - a procedure written down earlier - before doing the work it describes.

        The skills and what each is for are listed in the <context> note. Read the one that
        fits the task before you start, then follow it; where it turns out wrong or out of
        date, fix it with save_skill. Answers the skill's text and the other files in its
        folder (scripts, templates), which you can read or run from there.

        Args:
            name: The skill's name, as listed (e.g. "write-a-plugin").
        """
        slug = skill_name(sdk, name)
        found = {s["name"]: s for s in self._skills(sdk)}
        if slug not in found:
            raise sdk.Failed(f"there is no skill '{slug}'; the skills are: {', '.join(found) or 'none yet'}",
                             "not_found")
        folder = found[slug]["folder"]
        text = sdk.fs.read(f"{folder}/SKILL.md")
        if len(text) > READ_CAP:
            text = text[:READ_CAP] + f"\n[cut at {READ_CAP} characters; read the rest with read_file]"
        others = [f["path"] for f in self._files(sdk, folder)]
        out = [f"Skill '{slug}' ({folder}/SKILL.md):", "", text.rstrip()]
        if others:
            out += ["", f"Other files in {folder}/:"] + [f"- {p}" for p in others[:FILES_SHOWN]]
            if len(others) > FILES_SHOWN:
                out.append(f"... and {len(others) - FILES_SHOWN} more")
        return "\n".join(out)

    @capability("skills", kind="tool", label="save a skill")
    def save_skill(self, sdk, name: str, description: str, text: str) -> str:
        """Write down a procedure you worked out, so you (or a helper) can follow it next time;
        or improve an existing one. Replaces the skill's SKILL.md if it exists; read it with
        use_skill first and keep what still holds. A skill a plugin ships is changed by saving
        it under its own name: your copy is used instead of the plugin's.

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
        shipped = next((s["plugin"] for s in self._skills(sdk) if s["name"] == slug and s["plugin"]), "")
        with self.lock:
            existed = sdk.fs.exists(path)
            sdk.fs.write(path, f"description: {line}\n\n{body.rstrip()}\n")
        said = f"{'Updated' if existed else 'Saved'} the skill '{slug}' in {path}."
        return said + (f" It is used instead of the {shipped} plugin's." if shipped else "")

    # --- the page /skills ------------------------------------------------------------------

    @capability("skills", kind="page")
    def listed(self, sdk) -> list:
        """Every skill the agent has: [{name, description, plugin ("" for the workspace's), folder, shadows (the
        plugin whose skill of the same name this one is used instead of, or ""), files (how many other files its
        folder holds: scripts, templates)}], by name."""
        return [{**{k: s[k] for k in ("name", "description", "plugin", "folder", "shadows")},
                 "files": len(self._files(sdk, s["folder"]))} for s in self._skills(sdk)]

    @capability("skills", kind="page")
    def read(self, sdk, name: str) -> dict:
        """One skill's SKILL.md and the other files in its folder: {name, text, files: [{path (in the folder),
        full, size}]}."""
        found = {s["name"]: s for s in self._skills(sdk)}
        if name not in found:
            raise sdk.Failed(f"there is no skill '{name}'", "not_found")
        folder = found[name]["folder"]
        return {"name": name, "text": sdk.fs.read(f"{folder}/SKILL.md")[:READ_CAP],
                "files": self._files(sdk, folder)[:FILES_SHOWN]}

    # --- helpers ---------------------------------------------------------------------------

    def _skills(self, sdk):
        """[{name, description, folder, plugin, shadows}], by name: the workspace's, and every running plugin's that
        the workspace has none of that name; the descriptions cached by each SKILL.md's mtime and size."""
        found = {}
        with self.lock:
            shipping = dict(self.shipping)
        for plugin, folder in shipping.items():
            with self.lock:
                kept = self.shipped.get(folder)
            if kept is None:
                kept = self._read(sdk, folder, plugin)
                with self.lock:
                    if self.shipping.get(plugin) == folder:     # not forgotten by a plugins event meanwhile
                        self.shipped[folder] = kept
            for s in kept:
                found.setdefault(s["name"], s)                  # two plugins with one name: the first listed
        for s in self._read(sdk, FOLDER, ""):
            shadowed = found.get(s["name"])
            found[s["name"]] = {**s, "shadows": shadowed["plugin"] if shadowed else ""}
        return [found[n] for n in sorted(found)]

    def _files(self, sdk, folder):
        """The files in a skill's folder besides SKILL.md, its scripts and templates: [{path (in the folder, with
        "/"), full, size}], by path."""
        listed = sdk.fs.list(folder, recursive=True, files_only=True, details=True)
        found = [{"path": under(e["path"], listed["root"]), "full": e["path"], "size": e.get("size")}
                 for e in listed["entries"]]
        return sorted((f for f in found if f["path"] != "SKILL.md"), key=lambda f: f["path"])

    def _read(self, sdk, root, plugin):
        """The skills in one folder of skills: [{name, description, folder, plugin, shadows: ""}]."""
        try:
            listed = sdk.fs.list(root, glob="*/SKILL.md", recursive=True, files_only=True, details=True)
        except sdk.Failed as exc:
            if exc.code == "not_found":
                return []
            raise
        out, base = [], listed["root"].replace("\\", "/").rstrip("/")          # in full: a script there runs by its path
        for e in listed["entries"]:
            path = e["path"].replace("\\", "/")
            if posixpath.dirname(posixpath.dirname(path)) != base:
                continue                                      # a SKILL.md deeper down: one of a skill's own files
            key = (e.get("mtime"), e.get("size"))
            with self.lock:
                cached = self.described.get(path)
            if cached and cached[0] == key:
                text = cached[1]
            else:
                try:
                    text = description_of(sdk.fs.read(path))
                except sdk.Failed:
                    continue
                with self.lock:
                    self.described[path] = (key, text)
            folder = posixpath.dirname(path)
            out.append({"name": posixpath.basename(folder), "description": text, "plugin": plugin,
                        "folder": f"{base}/{posixpath.basename(folder)}", "shadows": ""})
        return out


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
    if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", slug):    # a device name on Windows: not a file name
        slug += "-"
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
    """The one-line description from a SKILL.md: its 'description:' first line, or the one in its YAML header (the open
    Agent Skills format, where it may run on over indented lines), else its first line."""
    header = re.match(r"---\s*\n(.*?)\n---", text, re.S)
    found = header and re.search(r"^description:(.*(?:\n[ \t]+.*)*)", header[1], re.M | re.I)
    if found:
        text = "description: " + re.sub(r"^[>|][+-]?\s", "", " ".join(found[1].split())).strip("\"'")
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
