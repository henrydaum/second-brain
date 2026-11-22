"""The rules beside each syscall: may this call happen, judged from its arguments.

A rule is a function (caller, args) -> verdict, where args are the call's
arguments by parameter name, defaults filled in. Each syscall class names its
rules: 'rule' for every method, 'rules' per method overriding it. A syscall
with no rule is free.

    class Fs:
        rule = free
        rules = {"write": writes("path"), "delete": writes("path")}

The verdicts are floor.policy's: FREE (None), Ask(...), Never(...).
"""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Callable

from floor import commands, paths, policy
from floor.policy import FREE, Ask, Never, Verdict, strictest

Rule = Callable[[Any, dict], Verdict]


def free(caller, args: dict) -> Verdict:
    return FREE


def asks(title: str, detail: str = "", person: bool = False) -> Rule:
    """Always asks (person=True: only the person may answer, never a mode)."""
    return lambda caller, args: Ask(title, detail, person=person)


def never(reason: str) -> Rule:
    return lambda caller, args: Never(reason)


# --- files ---------------------------------------------------------------------------

def writes(*params: str, link: bool = False) -> Rule:
    """Free inside the workspace, the temp folder and the allowed folders; never
    the floor's own files or the app's code; otherwise ask."""
    def rule(caller, args: dict) -> Verdict:
        return strictest(*(write_verdict(args[p], link) for p in params if args.get(p) is not None))
    return rule


def write_verdict(path: Any, link: bool = False) -> Verdict:
    from floor.syscalls import resolve_path
    target = resolve_path(path, link=link)
    if _protected(target):
        return Never(f"{target} belongs to Second Brain itself")
    free_places = [paths.WORKSPACE.path, paths.TEMP, *map(_folder, policy.standing("writable_folders"))]
    if any(_within(target, place) for place in free_places if place is not None):
        return FREE
    folder = target if target.is_dir() else target.parent
    offer = ("writable_folders", (str(folder),)) if folder != Path(folder.anchor) else None
    return Ask("Change files outside the workspace", f"{target} is not in a folder you allowed", offer)


def _protected(target: Path) -> bool:
    """The app's code, and the data folder apart from the workspace and temp."""
    if _within(target, paths.WORKSPACE.path) or _within(target, paths.TEMP):
        return False
    return _within(target, paths.ROOT_DIR) or _within(target, paths.DATA_DIR)


def _within(target: Path, place: Path) -> bool:
    try:
        target.relative_to(place)
        return True
    except ValueError:
        return False


def _folder(entry: str) -> Path | None:
    from floor.syscalls import resolve_path
    try:
        return resolve_path(entry)
    except Exception:
        return None


def move(caller, args: dict) -> Verdict:
    """fs.move: the destination is written; the source too, unless copying."""
    src = FREE if args.get("copy") else write_verdict(args["src"], link=True)
    return strictest(src, write_verdict(args["dst"]))


# --- the network ---------------------------------------------------------------------

def reaches(param: str = "url") -> Rule:
    """Free for a host on the allowed list (a site covers its subdomains); otherwise ask.
    A download (to_file) must also be a free write."""
    def rule(caller, args: dict) -> Verdict:
        from floor.syscalls.net import host_of
        host = host_of(args[param])
        allowed = [h.lower().lstrip(".") for h in policy.standing("allowed_hosts")]
        reach = FREE if host and any(host == h or host.endswith("." + h) for h in allowed) else \
            Ask("Reach a site on the internet", f"{host or args[param]!r} is not on your allowed sites",
                ("allowed_hosts", (host,)) if host else None)
        to_file = args.get("to_file")
        return strictest(_own_secrets(caller, args), reach, write_verdict(to_file) if to_file is not None else FREE)
    return rule


def _own_secrets(caller, args: dict) -> Verdict:
    """A secret handle in a request may be used only by the plugin that declared the
    secret — not by a plugin it called — the same rule as secrets.reveal."""
    from floor.syscalls.config import HANDLE_RE
    for m in HANDLE_RE.finditer(repr(args)):
        owner = m.group(1)
        if owner != caller.name:
            return Never(f"the secret {owner}.{m.group(2)} belongs to '{owner}'; '{caller.name}' may not send it")
    return FREE


# --- commands ------------------------------------------------------------------------

def runs(param: str = "argv") -> Rule:
    """Free when every command on the line only reads ('git status', 'ls') or is
    on the allowed list; otherwise ask, offering to always allow the ones that
    aren't. floor/commands.py splits the line ('a && b | c' is three commands),
    names each one and knows the read-only ones.

    No "always" is offered when any part has no name: a line with a
    redirection or $(...), a program given by path, a shell or an interpreter.
    Remembering the rest would leave the question coming back anyway."""
    def rule(caller, args: dict) -> Verdict:
        argv, shell, cwd = args[param], args.get("shell"), args.get("cwd")
        line = argv if isinstance(argv, str) else shlex.join(map(str, argv)) if isinstance(argv, list) else repr(argv)
        parts = commands.segments(argv, shell)
        if not parts:
            return Ask("Run a command", line)
        if _names_own_file(parts, cwd):
            return Ask("Run a command", f"{line} (asked every time: it names one of Second Brain's own files)")
        allowed = [" ".join(a.lower().split()) for a in policy.standing("allowed_commands")]
        missing = []                                     # the names of the commands nothing covers; "" for one without a name
        for part in parts:
            prefix = commands.command_prefix(part)
            listed = prefix and any(prefix == a or prefix.startswith(a + " ") for a in allowed)
            if not listed and not commands.read_only(part, shell, cwd):
                missing.append(prefix)
        if not missing:
            return FREE
        return Ask("Run a command", line, ("allowed_commands", tuple(dict.fromkeys(missing))) if all(missing) else None)
    return rule


command_prefix = commands.command_prefix                 # 'git push' for ['git', 'push', '--force']


def _names_own_file(parts: list[list[str]], cwd: Any) -> bool:
    """Whether a command names, written out, one of Second Brain's own files:
    the app's code, the data folder apart from the workspace and temp, or a
    link to the floor's records.

    This caps both ways a command becomes free. Without it, one "always allow
    cat" would also allow 'cat settings.json' — every secret, no question — and
    "always allow rm" the app's own code: what fs refuses outright must not
    have a cheaper door here. It only takes the free pass away; the command is
    asked, never refused.

    Only names written out in full ('--out=<path>' counts). 'cat *.json' names
    nothing until a shell expands it; commands.py keeps that one from being
    free or remembered in its own way."""
    from floor.syscalls import fs, resolve_path
    try:
        folder = commands.folder(cwd)
    except Exception:
        return True                                      # no telling where it would run
    for part in parts:
        for word in part[1:]:
            for name in {word, word.partition("=")[2]} - {""}:
                try:
                    target = resolve_path(name, base=folder)
                except Exception:
                    continue                             # not something a path can be, so not one of our files either
                if _protected(target) or fs._protected(target):
                    return True
    return False


# --- settings ------------------------------------------------------------------------

def writes_setting(param: str = "key") -> Rule:
    """Your own settings are free; another's ask; the standing lists, never."""
    def rule(caller, args: dict) -> Verdict:
        from floor.syscalls.config import FLOOR, resolve
        owner, short = resolve(caller, args[param])
        if owner == FLOOR and (short in policy.STANDING or short in policy.ALWAYS):
            return Never("the standing permissions change only by your own 'always' answers")
        if owner == FLOOR and f"{FLOOR}.{short}" in (policy.MODE_SETTING, policy.MODE_FROM):
            return Never("the approval mode changes only through approvals.set_mode")
        if owner == FLOOR and short == "workspace":
            return Ask(f"Move the workspace to {args.get('value')!r}", "everything in that folder could then be "
                       "changed without asking; only you may decide this", person=True)
        if owner == caller.name:
            return FREE
        return Ask("Change another plugin's setting", f"{owner}.{short}")
    return rule


def reveals_secret(param: str = "key") -> Rule:
    """A secret's plaintext goes only to the plugin that declared it: not to a plugin
    it calls, which would then hold the credential itself."""
    def rule(caller, args: dict) -> Verdict:
        from floor.syscalls.config import resolve
        owner, short = resolve(caller, args[param])
        if owner == caller.name:
            return FREE
        return Never(f"the secret {owner}.{short} belongs to '{owner}'")
    return rule


# --- approval modes ------------------------------------------------------------------

def switches_mode(caller, args: dict) -> Verdict:
    """Tightening (to lockdown, or to ask from yolo or a plugin's mode) is free;
    loosening — to ask from lockdown, to yolo, to a mode a plugin offers —
    only the person may allow: the mode in force never answers this."""
    name = args.get("name")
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
