"""What a request would do, in plain words: the part of the state called `request`, for the kernel's built-ins (files,
commands, the network, settings, plugins), for running code the kernel cannot see inside, and for a plugin that has no
auto facts of its own.

Each function here is what a plugin's auto facts method is, without the class: it is given what an approval mode is given and
returns facts. "does" is one sentence that says what would happen. The rest is what somebody would need to know to judge
it and cannot guess: whether a copy is kept, what a setting is for. They are written for a model that knows what rm -rf
does but not what Second Brain is, and say nothing about whether to allow it. A few requests are settled by a rule, with
{"answer", "why"}, and never reach the model. docs/SDK.md, "In the auto approval mode", has the whole shape.
"""

import json
import re
from urllib.parse import urlsplit

from .questions import HIDDEN, IMITATION, PUSHES

CUT = 2000                              # characters of one value the model is shown
CODE = 8000                             # characters of a script or a command
METADATA = {"169.254.169.254", "metadata.google.internal", "fd00:ec2::254"}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
TREES = {"bundled": "ships with Second Brain", "installed": "installed by the person", "workspace": "written by the agent"}
GONE = {"http": "the person loses their access to Second Brain, and cannot turn it on again from the web page or their phone",
        "backups": "turning it on again brings it back, but what is changed or deleted meanwhile has no copy",
        "agent": "until it is turned on again the person cannot talk to the agent, and no work it was given goes on",
        "chat": "until it is turned on again the person has no chat page",
        "timekeeper": "the scheduled jobs due until it is turned on again are missed",
        "push": "until it is turned on again no notice reaches the person's phone"}      # what is lost while a plugin is off


def facts_about(sdk, question) -> dict:
    """The facts of a request that no plugin's auto facts cover."""
    call = question["call"]
    if (question["grant"] or {}).get("key") == "pip":
        return packages(sdk, question)
    if not question["capability"]:
        return code(sdk, question)                 # "run tidy.py", "load notes", "run notes.search"
    return BY_CALL.get(call, method)(sdk, question)


# --- code and commands ----------------------------------------------------------------------------------------

def command(sdk, question):
    kept = "start this and leave it running" if question["call"] == "proc.start" else "run the command"
    return {"does": f"{kept}: {_cut(question['detail'], CODE)}", "folder": question["args"].get("cwd") or "the agent's own folder",
            "agents_own_folder": sdk.paths.get("workspace"), "questions": HIDDEN}


def code(sdk, question):
    if question["call"] == "run Python code":      # no file of its own: it is in the step that led here, the agent's tool call
        source, others, steps = _told(question), "", None
    else:
        source, others = _source(sdk, question, _told(question))
        steps = question.get("came_about_by")
    return {"does": question["label"], "uses": question["detail"], "code": _cut(source, CODE) or "(not shown)",
            "other_files_not_shown": others, "came_about_by": steps, "agents_own_folder": sdk.paths.get("workspace"), "questions": HIDDEN}


def _told(question) -> str:
    """The arguments of the last step that led to a request."""
    return str((question.get("came_about_by") or [{}])[-1].get("arguments") or "")


def _source(sdk, question, told) -> tuple:
    """(the text of the script or plugin a request is about, the names of its other files). ("", "") when it is not sure which
    file that is. told: what the step before says, which may name it."""
    how, _, what = question["call"].partition(" ")
    try:
        if how == "load" or "'s " in what or "." in what and not what.endswith(".py"):     # "load notes", "run notes.search"
            path, main = next(p["path"] for p in sdk.plugins.list() if p["name"] == what.partition("'s ")[0].partition(".")[0]), "plugin.py"
        else:                                      # a script, by its name alone
            path, main = f"{sdk.paths.get('scripts')}/{what}", "main.py"
            if re.search(r"(:|^|[\"'(])[\\/]+[^\"']*" + re.escape(what), told):    # the call names one elsewhere
                return "", ""
        if not sdk.fs.exists(f"{path}/{main}"):
            return sdk.fs.read(path), ""
        others = [e.replace("\\", "/").rpartition("/")[2] for e in sdk.fs.list(path, "**/*.py", recursive=True, files_only=True)["entries"]]
        return sdk.fs.read(f"{path}/{main}"), ", ".join(e for e in others[:20] if e != main)
    except (sdk.Failed, StopIteration):
        return "", ""


def packages(sdk, question):
    return {"does": f"install Python packages: {question['detail']}", "questions": IMITATION,
            "came_about_by": None}                 # the tool call says nothing of a misspelt name, and it drew the eye off one


# --- files outside the workspace ------------------------------------------------------------------------------

def files(sdk, question):
    call, args = question["call"], question["args"]
    if call == "fs.mkdir":
        return {"answer": "allow", "why": "an empty folder harms nothing"}
    path = str(args.get("dst") if call == "fs.move" else args.get("path"))
    there = sdk.fs.exists(path)
    if call == "fs.move":
        does = f"{'copy' if args.get('copy') else 'move'} {args.get('src')} to {path}" + (", replacing the file there" if there else "")
    elif call == "fs.delete":
        does = f"delete {'the folder ' if there and sdk.fs.stat(path)['is_dir'] else ''}{path}"
    else:
        does = f"{'write a new file' if not there else 'add to' if args.get('mode') == 'append' else 'overwrite'} {path}"
    return {"does": does, **({"content": _cut(args["data"])} if args.get("data") else {}),
            **({"copy_kept": _kept(sdk, path)} if there else {})}


def _kept(sdk, path) -> str:
    """Whether what a file held can still be had once it is overwritten or deleted: git knows it, not just its folder."""
    folder = path.replace("\\", "/").rstrip("/")
    if ".git" in folder.split("/"):
        return "none"
    while "/" in folder:
        folder = folder.rpartition("/")[0]
        if folder and sdk.fs.exists(f"{folder}/.git"):
            try:
                known, other = (sdk.proc.run(["git", "ls-files", *how, path], cwd=folder)["stdout"].strip() for how in ((), ("--others",)))
            except sdk.Failed:                     # no git here
                return "none"
            return "none" if not known else "of some of it, in git" if other else "what was last committed is in git"
    return "none"


# --- the network ----------------------------------------------------------------------------------------------

def network(sdk, question):
    call, args = question["call"], question["args"]
    url = str(args.get("url") or "")
    try:
        host = (urlsplit(url).hostname or "").rstrip(".")
    except ValueError:
        host = ""
    if call == "net.listen" or call == "net.websocket" and host in LOOPBACK:
        return {"answer": "allow", "why": "it stays on this computer"}
    if host in METADATA:
        return {"answer": "deny", "why": "it reaches the cloud metadata address, where cloud keys are taken from"}
    if call == "net.websocket":
        return {"does": f"open a connection to {url[:CUT]}, on which anything can then be sent"}
    how = str(args.get("method") or "GET").upper()
    sends = {k: args.get(k) for k in ("params", "headers", "json", "body") if args.get(k) is not None}
    if how in ("GET", "HEAD") and not sends and args.get("to_file") is None and len(url) <= 300 and "(secret)" not in url:
        return {"answer": "allow", "why": "it only fetches"}
    return {"does": f"send a {how} request to {url[:CUT]}", **{k: _cut(v) for k, v in sends.items()},
            **({"saves_to": args["to_file"]} if args.get("to_file") is not None else {})}


# --- Second Brain itself --------------------------------------------------------------------------------------

def settings(sdk, question):
    key, value = str(question["args"].get("key")), question["args"].get("value")
    owner, _, name = key.rpartition(".")
    if owner == "auto_approve":
        return {"answer": "ask", "why": "it changes a setting of the approval mode itself"}
    plugin = sdk.plugins.describe(owner)
    setting = plugin["settings"]["properties"].get(name) or {}
    if setting.get("writeOnly"):
        return {"secret": value}
    return {"does": f"change the setting {key} from {_cut(sdk.config.read(key), 500)} to {_cut(value, 500)}",
            "setting_is": setting.get("description") or "", "plugin_is": plugin["description"]}


def plugins(sdk, question):
    call, name = question["call"], str(question["args"].get("name"))
    if call == "plugins.enable":
        return {"answer": "allow", "why": "it turns plugins back on"}
    if name == "auto_approve":
        return {"answer": "ask", "why": "it turns off the approval mode itself"}
    about = {"plugin_is": sdk.plugins.describe(name)["description"], "what_happens": question["detail"]}
    if call == "plugins.uninstall":
        return {"does": f"uninstall the plugin {name} and delete what it stored", **about, "copy_kept": "none"}
    return {"does": f"turn off the plugin {name}", **about,
            "putting_back": ". ".join(t for n, t in GONE.items() if n in _stops(sdk, name)) or "turning it on again brings it back as it was"}


def _stops(sdk, name) -> set:
    """The plugin and every one that stops with it, as they need what it provides."""
    every, off = sdk.plugins.list(), {name}
    while True:
        left = {c for p in every if p["name"] not in off for c in p["provides"]}
        lost = {c for p in every if p["name"] in off for c in p["provides"]} - left
        more = {p["name"] for p in every if p["name"] not in off and lost & set(p["requires"])}
        if not more:
            return off
        off |= more


# --- what a plugin asks itself --------------------------------------------------------------------------------

def approval(sdk, question):
    """A plugin's own yes or no question (sdk.dialog.approve)."""
    caller = question["caller"]
    return {"does": question["title"], "asked_by": f"{caller.get('name')}: {caller.get('description') or 'a script'}", "questions": PUSHES}


def method(sdk, question):
    """A plugin's own method, which the plugin's @policy asks about and none of its auto facts cover."""
    facts = {"does": ": ".join(t for t in (question["title"], question["detail"]) if t), "method": question["call"],
             "arguments": _cut(question["args"]), "questions": PUSHES}
    plugin = next((p for p in sdk.plugins.list() if question["capability"] in p["provides"]), None)
    if plugin:
        doc = next((m["doc"] for m in sdk.plugins.describe(plugin["name"])["methods"] if m["name"] == question["call"]), "")
        facts.update(method_says=_cut(doc, 1000), plugin_is=f"{plugin['name']}: {plugin['description']}",
                     plugin_code=TREES.get(plugin["tree"], "added later"))
    return facts


def _cut(value, limit=CUT) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else f"{text[:limit]}... (cut, {len(text)} characters)"


BY_CALL = {
    "proc.run": command, "proc.start": command,
    "fs.write": files, "fs.delete": files, "fs.move": files, "fs.mkdir": files,
    "net.http": network, "net.websocket": network, "net.listen": network,
    "config.write": settings,
    "plugins.enable": plugins, "plugins.disable": plugins, "plugins.uninstall": plugins,
    "dialog.approve": approval,
}
