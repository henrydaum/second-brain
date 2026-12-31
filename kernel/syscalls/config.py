"""config — settings, the kernel's and every plugin's.

A setting is declared by its owner (a plugin's 'settings', KERNEL_SETTINGS
below) and its value lives in settings.json (kernel/store.py), falling back to
the default: 'max_results' is the caller's own, 'notes.max_results' the plugin
notes's, 'kernel.max_download_mb' the kernel's. A setting declared 'writeOnly' is a
credential: only its owner reads it. A plugin gets its own settings as self.settings.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from kernel import store
from kernel.values import SECRETS, declare, expand, problem    # kernel/values.py
from kernel.security import FREE, MODE_FROM, MODE_SETTING, STANDING_DOC, STANDING_SETTING, Ask, Caller, Never, Verdict
from kernel.plugin import capability, policy
from kernel.sdk import Failed

KERNEL = "kernel"
logger = logging.getLogger("kernel.config")
_misfits: dict[str, str] = {}      # "owner.key" -> why its stored value was last passed over ("" if it fits)

# The kernel's own settings. The security policy's standing permissions join these.
KERNEL_SETTINGS: dict[str, dict[str, Any]] = {k: declare(s) for k, s in {
    "max_download_mb": {"type": "integer", "default": 200, "description": "Largest file net.http(to_file=...) may download, in MB."},
    "workspace": {"type": "string", "format": "folder", "default": "", "description": "The active workspace: the folder whose plugins and scripts are "
                  "watched and that can be written freely. Empty means the default, inside the data folder."},
    "approval_mode": {"type": "string", "default": "ask", "description": "How requests that need approval are answered: lockdown, "
                      "ask, yolo, or a mode a plugin offers. Change it with approvals.set_mode."},
    "approval_mode_from": {"type": "string", "default": "", "description": "The plugin the approval mode was chosen from (empty for "
                           "the kernel's own modes). The kernel's own note, written by approvals.set_mode."},
    "standing": {"type": "object", "default": {}, "description": STANDING_DOC},
}.items()}

class Config:
    name = "config"

    @capability("config", label="read a setting")
    def read(self, caller: Caller, key: str | None = None) -> Any:
        """One setting's value, or all of the caller's own settings. Another plugin's
        secret reads only as "(set)", or its empty default while unset."""
        if key is None:
            return current(caller.dispatcher, caller.name)
        owner, short = resolve(caller, key)
        values = current(caller.dispatcher, owner)
        if short not in values:
            raise Failed(f"no setting '{owner}.{short}'", "not_found")
        hidden = f"{owner}.{short}" in SECRETS and owner != caller.name and values[short]
        return "(set)" if hidden else values[short]

    @capability("config", label="hide the secrets in a value")
    def hide(self, caller: Caller, value: Any) -> Any:
        """The value with every secret the kernel knows in it (a stored secret setting, an answer typed
        into a secret question) read as "(secret)", as observers and the log see it: for what goes on
        to be read elsewhere, such as a decision model's state. Lists and dicts are walked; a secret
        shorter than 8 characters is not hidden (KI-96)."""
        from kernel.observers import known, redact
        return redact(value, known())

    @capability("config", label="change a setting")
    def write(self, caller: Caller, key: str, value: Any) -> None:
        """Store a setting's value: your own freely ('max_results'), another
        plugin's ('notes.max_results') with approval."""
        owner, short = resolve(caller, key)
        spec = declared(caller.dispatcher, owner).get(short)
        if spec is None:
            raise Failed(f"no setting '{owner}.{short}' is declared", "not_found")
        if problem(spec, value):
            raise Failed(f"{owner}.{short}: {problem(spec, value)}", "invalid_argument")
        value = expand(spec, value)
        # Only a value other than the default is stored, so a default the plugin changes later is followed.
        store.update("settings", lambda s: s.pop(f"{owner}.{short}", None) if value == spec.get("default")
                     else s.__setitem__(f"{owner}.{short}", value))
        if owner in caller.dispatcher.boxes:             # its running plugin: self.settings follows, without a reload
            caller.dispatcher.boxes[owner].setting(short, value, hook=owner != caller.name)

    @policy("config.write")
    def write_policy(self, caller: Caller, request: dict) -> Verdict:
        """Your own settings are free; another plugin's ask; the kernel's standing
        permissions and approval mode, never."""
        value = request["args"]["value"]
        owner, short = resolve(caller, request["args"]["key"])
        key = f"{owner}.{short}"
        if key == STANDING_SETTING:
            return Never("the standing permissions change only by your own 'always' answers")
        if key in (MODE_SETTING, MODE_FROM):
            return Never("the approval mode changes only through approvals.set_mode")
        if key == f"{KERNEL}.workspace":
            return Ask(f"Move the workspace to {value!r}", "everything in that folder could then be "
                       "changed without asking; only you may decide this", person=True)
        if owner == caller.name:
            return FREE
        shown = "(hidden)" if key in SECRETS else value if isinstance(value, str) else \
            json.dumps(value, ensure_ascii=False, default=str)      # as typed: text as it is, anything else as JSON
        return Ask("Change another plugin's setting", f"{key} = {shown}", (key,), always=False)


# --- shared with the rest of the kernel -------------------------------------------

def resolve(caller: Caller, key: str) -> tuple[str, str]:
    """'x' -> (caller, 'x'); 'owner.x' -> ('owner', 'x')."""
    if not isinstance(key, str) or not re.fullmatch(r"([a-z][a-z0-9_]*\.)?[a-z][a-z0-9_]*", key):
        raise Failed(f"{key!r} is not a setting name like 'max_results' or 'notes.max_results'", "invalid_argument")
    owner, _, short = key.rpartition(".")
    return (owner or caller.name), short


def declared(dispatcher, owner: str) -> dict[str, dict[str, Any]]:
    """What 'owner' declares: the kernel's list, or a running plugin's 'settings'."""
    if owner == KERNEL:
        return KERNEL_SETTINGS
    box = dispatcher.boxes.get(owner) if dispatcher is not None else None
    if box is not None:
        return box.manifest.settings
    record = dispatcher.lifecycle.get(owner) if dispatcher is not None and dispatcher.lifecycle else None
    if record is None or record.manifest is None:
        raise Failed(f"no plugin '{owner}' is known, so its settings are unknown", "not_found")
    return record.manifest.settings                   # not running: what its file declares


def current(dispatcher, owner: str) -> dict[str, Any]:
    """Every declared setting of 'owner' with its stored value or default."""
    return values(owner, declared(dispatcher, owner))


def values(owner: str, declarations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Stored values over declared defaults, for one owner. A stored value that does not fit its
    declaration (edited by hand, or the declaration changed) reads as the default, with a warning."""
    stored, out = store.read("settings"), {}
    for k, spec in declarations.items():
        key = f"{owner}.{k}"
        why = problem(spec, stored[key]) if key in stored else ""
        if why and _misfits.get(key) != why:            # once, not at every read
            logger.warning("%s in settings.json does not fit its declaration (%s); its default is used", key, why)
        _misfits[key] = why
        out[k] = stored[key] if key in stored and not why else spec.get("default")
    return out

