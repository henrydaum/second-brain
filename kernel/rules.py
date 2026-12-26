"""The rules beside the built-in syscalls: may this call happen, judged from its arguments.

A built-in's rule is a @policy method of its class (kernel/syscalls/fs.py, ...),
written like a plugin's: (self, caller, request) -> verdict, where request is
{"args": the call's arguments by name, defaults filled in; "caller": who asks;
"context": the chain's tags; "standing": the person's standing answers for the
method, {"allow": [...], "deny": [...]}}. The bodies live here, one function
per rule, so the policy methods stay one line and shared logic is in one place.

A rule says what the standing entries cover, allowed and denied alike: a
folder what is under it, a site its subdomains, a command its sub-commands. A
covering deny is Refused. The verdicts are kernel.security's: FREE, Ask, Never.
"""
from __future__ import annotations

import glob
import itertools
import json
import urllib.parse
import os
import re
import shlex
from pathlib import Path
from typing import Any

from kernel import commands, paths, security, values
from kernel.security import FREE, Ask, Never, Refused, Verdict, strictest
from kernel.sdk import Failed

MAX_GLOB = 2000            # files a command's wildcard is followed to, looking for one of Second Brain's own


# --- files ---------------------------------------------------------------------------

def writes(caller, request: dict, link: bool = False) -> Verdict:
    """fs.write, write_bytes, mkdir, delete: the path is written. Free inside the
    workspace, the temp folder and the folders you always allowed; never the
    kernel's own files or the app's code; otherwise ask. A plugin writes its own storage folder freely."""
    path = request["args"].get("path")
    return write_verdict(path, request["standing"], link, caller.name) if path is not None else FREE


def write_verdict(path: Any, standing: dict, link: bool = False, writer: str = "") -> Verdict:
    """The verdict on writing one path, 'standing' being the person's standing
    answers for the method: folders always allowed (and everything under them)
    and folders always denied (likewise). 'writer' is the plugin writing: its storage folder is free."""
    from kernel.syscalls import fs, resolve_path
    target = resolve_path(path, link=link)
    if (why := fs._protected(target, follow=not link, writing=True)):
        return Never(f"{target}: {why}")
    own = (paths.STORAGE / writer,) if writer else ()
    if any(paths.fold(target).is_relative_to(paths.fold(place)) for place in (paths.WORKSPACE.path, paths.TEMP, *own)):
        return FREE                                      # what is free stays free, whatever was denied above it
    for entry in standing.get("deny", []):
        place = _folder(entry)
        if place is not None and paths.fold(target).is_relative_to(paths.fold(place)):
            return Refused(f"you chose to always deny writing in {place}")
    free_places = map(_folder, standing.get("allow", []))
    if any(paths.fold(target).is_relative_to(paths.fold(place)) for place in free_places if place is not None):
        return FREE
    folder = target if target.is_dir() else target.parent
    offer = (str(folder),) if folder != Path(folder.anchor) else None
    return Ask("Change files outside the workspace", f"{target} is not in a folder you allowed", offer, always=False)


def _folder(entry: str) -> Path | None:
    from kernel.syscalls import resolve_path
    try:
        return resolve_path(entry)
    except Exception:
        return None


def move(caller, request: dict) -> Verdict:
    """fs.move: the destination is written; the source too, unless copying."""
    args, standing = request["args"], request["standing"]
    src = FREE if args.get("copy") else write_verdict(args["src"], standing, link=True, writer=caller.name)
    return _both(src, write_verdict(args["dst"], standing, writer=caller.name))


def _both(a: Verdict, b: Verdict) -> Verdict:
    """The stricter of two verdicts on one call; when both ask, one question that names both places."""
    if not (isinstance(a, Ask) and isinstance(b, Ask)):
        return strictest(a, b)
    grant = tuple(dict.fromkeys(a.grant + b.grant)) if a.grant and b.grant else None
    return Ask(a.title, f"{a.detail}, and {b.detail}", grant, always=False)


# --- the network ---------------------------------------------------------------------

def reaches(caller, request: dict) -> Verdict:
    """net.http: free for a host on your allowed sites (a site covers its subdomains);
    otherwise ask. A download (to_file) must also be a free write. On this computer
    each port is a service of its own, so the site asked about is '127.0.0.1:9222'
    (KI-167); an answer for the bare host still covers all of its ports."""
    from kernel.syscalls.net import host_of
    args = request["args"]
    host = site = host_of(args["url"])
    if host in ("localhost", "::1") or host.startswith("127."):
        try:
            parts = urllib.parse.urlsplit(str(args["url"]))
            port = parts.port or (443 if parts.scheme.lower() in ("https", "wss") else 80)
            site = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        except ValueError:
            pass

    def covers(h: str) -> bool:
        return bool(host) and (site == h or host == h or host.endswith("." + h))
    allowed = [h.lower().lstrip(".") for h in request["standing"]["allow"]]
    denied = [h.lower().lstrip(".") for h in request["standing"]["deny"]]
    refused = next((h for h in denied if covers(h)), None)
    reach = Refused(f"you chose to always deny {refused}") if refused else \
        FREE if any(covers(h) for h in allowed) else \
        Ask("Reach a site on the internet", f"{site or args['url']!r} is not on your allowed sites",
            (site,) if site else None, always=False)
    to_file = args.get("to_file")
    # A download is a write too: fs.write's rule judges it, with fs.write's standing
    # answers (the request carries net.http's), so a folder always allowed for
    # writing counts here as well.
    download = write_verdict(to_file, security.standing("fs.write"), writer=caller.name) if to_file is not None else FREE
    return _both(reach, download)


# --- commands ------------------------------------------------------------------------

def runs(caller, request: dict) -> Verdict:
    """proc.run, proc.start: free when every command on the line only reads
    ('git status', 'ls') or is among the commands you always allowed; otherwise
    ask, offering to always allow the ones that aren't. kernel/commands.py splits
    the line ('a && b | c' is three commands), names each one and knows the
    read-only ones.

    No "always" is offered when any part has no name: a line with a
    redirection or $(...), a program given by path, a shell or an interpreter.
    Remembering the rest would leave the question coming back anyway.
    A start that sets variables (env) is free only when always allowed: a variable
    can make a command that only reads run something else (GIT_EXTERNAL_DIFF)."""
    args = request["args"]
    argv, shell, cwd, env = args["argv"], args.get("shell"), args.get("cwd"), args.get("env")
    line = argv if isinstance(argv, str) else shlex.join(map(str, argv)) if isinstance(argv, list) else repr(argv)
    if env and isinstance(env, dict):
        line += f" (setting {', '.join(sorted(map(str, env)))})"
    parts = commands.segments(argv, shell)
    if not parts:
        return Ask("Run a command", line, always=False)
    try:
        folders = commands.folders(parts, cwd)
    except Exception:
        folders = None
    if folders is None:                              # no telling where a part of it would run
        return Ask("Run a command", line, always=False)
    reads = [not env and any(commands.read_only(part, shell, str(f)) for f in where) for part, where in zip(parts, folders)]
    if any(_names_own_file(part, only, f) for part, only, where in zip(parts, reads, folders) for f in where):
        return Ask("Run a command", f"{line} (asked every time: it names one of Second Brain's own files)",
                   always=False)
    allowed = [" ".join(a.lower().split()) for a in request["standing"]["allow"]]
    denied = [" ".join(d.lower().split()) for d in request["standing"]["deny"]]
    missing = []                                     # the names of the commands nothing covers; "" for one without a name
    for part, only_reads in zip(parts, reads):
        prefix = commands.command_prefix(part)
        refused = next((d for d in denied if prefix and (prefix == d or prefix.startswith(d + " "))), None)
        if refused:                                  # a denied command anywhere on the line refuses the line
            return Refused(f"you chose to always deny the command {refused!r}")
        listed = prefix and any(prefix == a or prefix.startswith(a + " ") for a in allowed)
        if not listed and not only_reads:
            missing.append(prefix)
    if not missing:
        return FREE
    return Ask("Run a command", line, tuple(dict.fromkeys(missing)) if all(missing) else None, always=False)


command_prefix = commands.command_prefix                 # 'git push' for ['git', 'push', '--force']


def _names_own_file(part: list[str], reads: bool, folder: Path) -> bool:
    """Whether a command run in this folder names, written out, one of Second Brain's own files:
    the app's code, the kernel's own part of the data folder (fs._protected), a
    folder that holds either, or a link to the kernel's records. One that only
    reads may name what fs.read hands over (the code, the logs), not the records
    or a folder they are in: 'diff -r .. x' prints them. Without this, one "always allow cat" would also
    allow 'cat settings.json' — every secret, no question: what fs refuses must
    not have a cheaper door here. It only takes the free pass away; the command
    is asked, never refused. Names written out in full count ('--out=<path>'
    too), and so does every file a word a shell would expand matches now
    ('head ../s*')."""
    from kernel.syscalls import fs, resolve_path
    program = commands._program(part[0])
    looks = program in commands.NAMES_ONLY
    if program in commands.SEARCHES_HERE and fs._holds_records(folder):
        return True
    for word in part[1:]:
        for name in {word, word.partition("=")[2]} - {""}:
            names = [name]
            if commands._expands(name):                  # a shell would expand it: judge every file it matches now
                pattern = re.sub(r"\{[^}]*\}", "*", os.path.expanduser(name))      # {a,b} read as *: never fewer
                names = itertools.islice(glob.iglob(pattern, root_dir=folder), MAX_GLOB)
            for written in names:
                try:
                    target = resolve_path(written, base=folder)
                except Exception:
                    continue                             # not something a path can be, so not one of our files either
                if fs._protected(target, writing=not (reads or looks)) or (not looks and fs._holds_records(target)):
                    return True
    return False


# --- settings ------------------------------------------------------------------------

def writes_setting(caller, request: dict) -> Verdict:
    """config.write: your own settings are free; another's ask; the standing
    permissions, never."""
    from kernel.syscalls.config import KERNEL, resolve
    args = request["args"]
    owner, short = resolve(caller, args["key"])
    if owner == KERNEL and short == "standing":
        return Never("the standing permissions change only by your own 'always' answers")
    if owner == KERNEL and f"{KERNEL}.{short}" in (security.MODE_SETTING, security.MODE_FROM):
        return Never("the approval mode changes only through approvals.set_mode")
    if owner == KERNEL and short == "workspace":
        return Ask(f"Move the workspace to {args.get('value')!r}", "everything in that folder could then be "
                   "changed without asking; only you may decide this", person=True)
    if owner == caller.name:
        return FREE
    value = args.get("value")                           # as typed: text as it is, anything else as JSON
    shown = "(hidden)" if f"{owner}.{short}" in values.SECRETS else value if isinstance(value, str) else \
        json.dumps(value, ensure_ascii=False, default=str)
    return Ask("Change another plugin's setting", f"{owner}.{short} = {shown}", (f"{owner}.{short}",), always=False)


def pre_approves(caller, missing: dict, asked_for: Any) -> Verdict:
    """approvals.pre_approve: free when nothing is missing; otherwise one question, for all of it,
    that only the person may answer. Each method must be one that can be called now."""
    if not missing:
        return FREE
    if caller.dispatcher.policy.chosen() == "lockdown":
        return Never("the approval mode is lockdown: nothing is asked for")
    from kernel.syscalls.info import _methods
    labels = {m["name"]: m.get("label") or m["name"] for m in _methods(caller.dispatcher)}
    for key in missing:
        if key not in labels:
            raise Failed(f"pre_approve: nothing called '{key}' can be called now", "not_found")
    lines = [f"{labels[key]}: {', '.join(entries)}" for key, entries in missing.items()]
    asked_for = " ".join(asked_for.split())[:100] if isinstance(asked_for, str) else ""
    shown = f" for {asked_for}" if asked_for else ""
    return Ask(f"Always allow these{shown}", "\n".join(lines), person=True)


def forgets_answer(caller, request: dict) -> Verdict:
    """approvals.forget: only the person may allow it, and never for good."""
    args = request["args"]
    return Ask("Take back a standing answer", f"{args.get('key')}: {args.get('entry')}", person=True)


# --- approval modes ------------------------------------------------------------------

def switches_mode(caller, request: dict) -> Verdict:
    """approvals.set_mode: tightening (to lockdown, or to ask from yolo or a
    plugin's mode) is free; loosening — to ask from lockdown, to yolo, to a mode
    a plugin offers — only the person may allow: the mode in force never answers this."""
    name = request["args"].get("name")
    chosen = caller.dispatcher.policy.mode if caller.dispatcher else "ask"
    if name == "lockdown" or (name == "ask" and chosen != "lockdown"):
        return FREE                                      # tightening, or no change
    if name == "ask":
        return Ask(f"Switch the approval mode from {chosen} to ask",
                   "requests that need approval would be put to you again", person=True)
    if name == "yolo":
        return Ask("Switch the approval mode to yolo",
                   "every request that needs approval would be allowed without asking you", person=True)
    owner = caller.dispatcher.mode_owner(name) if caller.dispatcher and isinstance(name, str) else None
    if owner is None:
        return FREE                                      # no such mode: set_mode says so
    return Ask(f"Let '{owner.name}' answer approval questions",
               f"approval mode '{name}' would decide which requests are allowed", person=True)
