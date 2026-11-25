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
import os
import re
import shlex
from pathlib import Path
from typing import Any

from kernel import commands, paths, security
from kernel.security import FREE, Ask, Never, Refused, Verdict, strictest

MAX_GLOB = 2000            # files a command's wildcard is followed to, looking for one of Second Brain's own


# --- files ---------------------------------------------------------------------------

def writes(caller, request: dict, link: bool = False) -> Verdict:
    """fs.write, write_bytes, mkdir, delete: the path is written. Free inside the
    workspace, the temp folder and the folders you always allowed; never the
    kernel's own files or the app's code; otherwise ask."""
    path = request["args"].get("path")
    return write_verdict(path, request["standing"], link) if path is not None else FREE


def write_verdict(path: Any, standing: dict, link: bool = False) -> Verdict:
    """The verdict on writing one path, 'standing' being the person's standing
    answers for the method: folders always allowed (and everything under them)
    and folders always denied (likewise)."""
    from kernel.syscalls import resolve_path
    target = resolve_path(path, link=link)
    if _protected(target):
        return Never(f"{target} belongs to Second Brain itself")
    if any(paths.fold(target).is_relative_to(paths.fold(place)) for place in (paths.WORKSPACE.path, paths.TEMP)):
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


def _protected(target: Path) -> bool:
    """The app's code, and the kernel's own part of the data folder: the folder
    itself, its records (settings.json, installed.json), its logs, the installed
    plugins and the uninstall copies. The rest is a folder like any other."""
    def fold(p: Path) -> Path:                           # a case-insensitive disk (a Mac's) has no second spelling
        return Path(str(p).casefold())
    target, data = fold(target), fold(paths.DATA_DIR)
    own = (paths.ROOT_DIR, paths.LOGS, paths.INSTALLED.path, paths.DATA_DIR / "uninstall")
    records = target.parent == data and target.suffix in (".json", ".tmp")
    return records or target == data or any(target.is_relative_to(fold(place)) for place in own)


def _folder(entry: str) -> Path | None:
    from kernel.syscalls import resolve_path
    try:
        return resolve_path(entry)
    except Exception:
        return None


def move(caller, request: dict) -> Verdict:
    """fs.move: the destination is written; the source too, unless copying."""
    args, standing = request["args"], request["standing"]
    src = FREE if args.get("copy") else write_verdict(args["src"], standing, link=True)
    return strictest(src, write_verdict(args["dst"], standing))


# --- the network ---------------------------------------------------------------------

def reaches(caller, request: dict) -> Verdict:
    """net.http: free for a host on your allowed sites (a site covers its subdomains);
    otherwise ask. A download (to_file) must also be a free write."""
    from kernel.syscalls.net import host_of
    args = request["args"]
    host = host_of(args["url"])
    allowed = [h.lower().lstrip(".") for h in request["standing"]["allow"]]
    denied = [h.lower().lstrip(".") for h in request["standing"]["deny"]]
    refused = next((h for h in denied if host and (host == h or host.endswith("." + h))), None)
    reach = Refused(f"you chose to always deny {refused}") if refused else \
        FREE if host and any(host == h or host.endswith("." + h) for h in allowed) else \
        Ask("Reach a site on the internet", f"{host or args['url']!r} is not on your allowed sites",
            (host,) if host else None, always=False)
    to_file = args.get("to_file")
    # A download is a write too: fs.write's rule judges it, with fs.write's standing
    # answers (the request carries net.http's), so a folder always allowed for
    # writing counts here as well.
    download = write_verdict(to_file, security.standing("fs.write")) if to_file is not None else FREE
    return strictest(_own_secrets(caller, args), reach, download)


def _own_secrets(caller, args: dict) -> Verdict:
    """A secret handle in a request may be used only by the plugin that declared the
    secret — not by a plugin it called — the same rule as secrets.reveal."""
    from kernel.syscalls.config import HANDLE_RE
    for m in HANDLE_RE.finditer(repr(args)):
        owner = m.group(1)
        if owner != caller.name:
            return Never(f"the secret {owner}.{m.group(2)} belongs to '{owner}'; '{caller.name}' may not send it")
    return FREE


# --- commands ------------------------------------------------------------------------

def runs(caller, request: dict) -> Verdict:
    """proc.run, proc.start: free when every command on the line only reads
    ('git status', 'ls') or is among the commands you always allowed; otherwise
    ask, offering to always allow the ones that aren't. kernel/commands.py splits
    the line ('a && b | c' is three commands), names each one and knows the
    read-only ones.

    No "always" is offered when any part has no name: a line with a
    redirection or $(...), a program given by path, a shell or an interpreter.
    Remembering the rest would leave the question coming back anyway."""
    args = request["args"]
    argv, shell, cwd = args["argv"], args.get("shell"), args.get("cwd")
    line = argv if isinstance(argv, str) else shlex.join(map(str, argv)) if isinstance(argv, list) else repr(argv)
    parts = commands.segments(argv, shell)
    if not parts:
        return Ask("Run a command", line, always=False)
    if _names_own_file(parts, cwd):
        return Ask("Run a command", f"{line} (asked every time: it names one of Second Brain's own files)",
                   always=False)
    allowed = [" ".join(a.lower().split()) for a in request["standing"]["allow"]]
    denied = [" ".join(d.lower().split()) for d in request["standing"]["deny"]]
    missing = []                                     # the names of the commands nothing covers; "" for one without a name
    for part in parts:
        prefix = commands.command_prefix(part)
        refused = next((d for d in denied if prefix and (prefix == d or prefix.startswith(d + " "))), None)
        if refused:                                  # a denied command anywhere on the line refuses the line
            return Refused(f"you chose to always deny the command {refused!r}")
        listed = prefix and any(prefix == a or prefix.startswith(a + " ") for a in allowed)
        if not listed and not commands.read_only(part, shell, cwd):
            missing.append(prefix)
    if not missing:
        return FREE
    return Ask("Run a command", line, tuple(dict.fromkeys(missing)) if all(missing) else None, always=False)


command_prefix = commands.command_prefix                 # 'git push' for ['git', 'push', '--force']


def _names_own_file(parts: list[list[str]], cwd: Any) -> bool:
    """Whether a command names, written out, one of Second Brain's own files:
    the app's code, the kernel's own part of the data folder (_protected), or a
    link to the kernel's records. Without this, one "always allow cat" would also
    allow 'cat settings.json' — every secret, no question: what fs refuses must
    not have a cheaper door here. It only takes the free pass away; the command
    is asked, never refused. Names written out in full count ('--out=<path>'
    too), and so does every file a word a shell would expand matches now
    ('head ../s*')."""
    from kernel.syscalls import fs, resolve_path
    try:
        folder = commands.folder(cwd)
    except Exception:
        return True                                      # no telling where it would run
    for part in parts:
        for word in part[1:]:
            for name in {word, word.partition("=")[2]} - {""}:
                names = [name]
                if commands._expands(name):              # a shell would expand it: judge every file it matches now
                    pattern = re.sub(r"\{[^}]*\}", "*", os.path.expanduser(name))      # {a,b} read as *: never fewer
                    names = itertools.islice(glob.iglob(pattern, root_dir=folder), MAX_GLOB)
                for written in names:
                    try:
                        target = resolve_path(written, base=folder)
                    except Exception:
                        continue                         # not something a path can be, so not one of our files either
                    if _protected(target) or fs._protected(target):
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
    if owner == caller.name or by_hand(caller):
        return FREE
    return Ask("Change another plugin's setting", f"{owner}.{short}")


def by_hand(caller) -> bool:
    """The person's own act: a chain rooted at them that passed only through the plugin holding
    the terminal (a command they typed). Nothing asks them to approve what they just asked for."""
    from kernel.syscalls import terminal
    holder = terminal.of(caller.dispatcher).holder if caller.dispatcher else ""
    return caller.chain.root == "user" and bool(holder) and set(caller.chain.links) == {holder}


def forgets_answer(caller, request: dict) -> Verdict:
    """approvals.forget: free by the person's own hand; otherwise only they may allow it."""
    if by_hand(caller):
        return FREE
    args = request["args"]
    return Ask("Take back a standing answer", f"{args.get('key')}: {args.get('entry')}", person=True)


def reveals_secret(caller, request: dict) -> Verdict:
    """secrets.reveal: a secret's plaintext goes only to the plugin that declared
    it — not to a plugin it calls, which would then hold the credential itself."""
    from kernel.syscalls.config import resolve
    owner, short = resolve(caller, request["args"]["key"])
    if owner == caller.name:
        return FREE
    return Never(f"the secret {owner}.{short} belongs to '{owner}'")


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
