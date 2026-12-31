"""What several built-ins need: things kept for plugins by id, and calls back into a plugin's own methods."""
from __future__ import annotations

import secrets
import threading
from typing import Any

from kernel.sandbox import OWN
from kernel.sdk import Failed
from kernel.security import Caller


class Kept:
    """What a built-in keeps for plugins, by id: its threads, timers, programs or connections. Each entry is a dict
    and its owner's alone ('<tree>:<name>'): someone else's looks like no one's. A plugin's go when it does (_drop).
    Hold 'lock' to look and then add as one step (a cap)."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    def add(self, owner: str, **entry: Any) -> dict:
        """Keep an entry, under a new id unless it brings one."""
        entry = {"id": secrets.token_urlsafe(12), "owner": owner, **entry}
        with self.lock:
            self._entries[entry["id"]] = entry
        return entry

    def get(self, owner: str, id: Any) -> dict | None:
        with self.lock:
            entry = self._entries.get(id) if isinstance(id, str) else None
        return entry if entry and entry["owner"] == owner else None

    def of(self, owner: str | None = None) -> list[dict]:
        """An owner's entries, the oldest first; everyone's, with no owner."""
        with self.lock:
            return [e for e in self._entries.values() if owner in (None, e["owner"])]

    def drop(self, entry: dict) -> None:
        with self.lock:
            self._entries.pop(entry["id"], None)


def own_method(caller: Caller, method: Any, args: Any, what: str) -> tuple[Any, str, dict]:
    """The caller's box and how to call its own method there, for 'what' runs them by name: threads, timers, requests."""
    box = caller.dispatcher.boxes.get(caller.name)
    name = method.rpartition(".")[2] if box is not None and method in box.methods else method   # "mail.poll": poll
    if box is None or not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
        raise Failed(f"{what} run your own methods by name, like '_poll'; not {method!r}", "invalid_argument")
    if not isinstance(args, (dict, type(None))):
        raise Failed("args must be a dict of keyword arguments, e.g. {'folder': 'inbox'}", "invalid_argument")
    return box, OWN + name, args or {}
