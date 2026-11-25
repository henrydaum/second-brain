"""config and secrets — settings, the kernel's and every plugin's.

A setting is declared by its owner — a plugin in its 'settings', the kernel in
KERNEL_SETTINGS below — and its value lives in the kernel's settings.json
(kernel/store.py), falling back to the declared default. 'max_results' is the
caller's own setting; 'notes.max_results' the plugin notes's;
'kernel.max_download_mb' the kernel's.

A setting whose name starts with 'secret_' is a credential. config.read never
returns its value but a handle, '<secret:owner.secret_key>', which net.http
swaps for the real value on the way out — so a plugin can use a credential it
never holds. secrets.reveal hands over the plaintext, for libraries that open
their own connections. (A plugin receives its own settings, secrets included,
as self.settings when it loads, and they are kept current.)
"""
from __future__ import annotations

import json
import re
from typing import Any

from kernel import store
from kernel import rules
from kernel.security import STANDING_DOC, Verdict
from kernel.syscalls import Caller
from kernel.plugin import capability, policy
from kernel.sdk import Failed

KERNEL = "kernel"

# The kernel's own settings. The security policy's standing permissions join these.
KERNEL_SETTINGS: dict[str, dict[str, Any]] = {
    "max_download_mb": {"default": 200, "min": 1, "description": "Largest file net.http(to_file=...) may download, in MB."},
    "workspace": {"default": "", "description": "The active workspace: the folder whose plugins and scripts are "
                  "watched and that can be written freely. Empty means the default, inside the data folder."},
    "approval_mode": {"default": "ask", "description": "How requests that need approval are answered: lockdown, "
                      "ask, yolo, or a mode a plugin offers. Change it with approvals.set_mode."},
    "approval_mode_from": {"default": "", "description": "The plugin the approval mode was chosen from (empty for "
                           "the kernel's own modes). The kernel's own note, written by approvals.set_mode."},
    "standing": {"default": {}, "description": STANDING_DOC},
}

HANDLE_RE = re.compile(r"<secret:([a-z][a-z0-9_]*)\.(secret_[a-z0-9_]+)>")


class Config:
    name = "config"

    @capability("config", label="read a setting")
    def read(self, caller: Caller, key: str | None = None) -> Any:
        """One setting's value (secrets as handles), or all of the caller's own settings."""
        if key is None:
            owner = caller.name
            return {k: self._visible(owner, k, v) for k, v in current(caller.dispatcher, owner).items()}
        owner, short = resolve(caller, key)
        values = current(caller.dispatcher, owner)
        if short not in values:
            raise Failed(f"no setting '{owner}.{short}'", "not_found")
        return self._visible(owner, short, values[short])

    @capability("config", label="change a setting")
    def write(self, caller: Caller, key: str, value: Any) -> None:
        """Store a setting's value: your own freely ('max_results'), another
        plugin's ('notes.max_results') with approval."""
        owner, short = resolve(caller, key)
        spec = declared(caller.dispatcher, owner).get(short)
        if spec is None:
            raise Failed(f"no setting '{owner}.{short}' is declared", "not_found")
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            raise Failed(f"a setting's value must be JSON data, not {type(value).__name__}", "invalid_argument") from None
        default = spec.get("default")
        if default is not None and type(value) is not type(default) \
                and not (isinstance(default, float) and type(value) is int):
            raise Failed(f"{owner}.{short} takes a {type(default).__name__}, like {default!r}", "invalid_argument")
        if owner == KERNEL and "min" in spec and value < spec["min"]:
            raise Failed(f"kernel.{short} must be at least {spec['min']}", "invalid_argument")
        store.update("settings", lambda s: s.__setitem__(f"{owner}.{short}", value))
        if owner in caller.dispatcher.boxes:             # its running plugin: self.settings follows, without a reload
            caller.dispatcher.boxes[owner].setting(short, value, hook=owner != caller.name)

    @policy("config.write")
    def write_policy(self, caller: Caller, request: dict) -> Verdict:
        """Your own settings are free; another plugin's ask; the kernel's standing
        permissions and approval mode, never (kernel/rules.py)."""
        return rules.writes_setting(caller, request)

    @staticmethod
    def _visible(owner: str, short: str, value: Any) -> Any:
        return f"<secret:{owner}.{short}>" if short.startswith("secret_") and value else value   # unset: no handle


class Secrets:
    name = "secrets"

    @capability("secrets", label="read a secret in plain text")
    def reveal(self, caller: Caller, key: str) -> Any:
        """The plaintext of a secret_ setting."""
        owner, short = resolve(caller, key)
        if not short.startswith("secret_"):
            raise Failed(f"'{key}' is not a secret setting (secret settings start with 'secret_')", "invalid_argument")
        values = current(caller.dispatcher, owner)
        if short not in values:
            raise Failed(f"no setting '{owner}.{short}'", "not_found")
        return values[short]

    @policy("secrets.reveal")
    def reveal_policy(self, caller: Caller, request: dict) -> Verdict:
        """Only the plugin that declared the secret may read it; any other is refused."""
        return rules.reveals_secret(caller, request)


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
        return box.declared
    record = dispatcher.lifecycle.get(owner) if dispatcher is not None and dispatcher.lifecycle else None
    if record is None or record.manifest is None:
        raise Failed(f"no plugin '{owner}' is known, so its settings are unknown", "not_found")
    return record.manifest.settings                   # not running: what its file declares


def current(dispatcher, owner: str) -> dict[str, Any]:
    """Every declared setting of 'owner' with its stored value or default."""
    return values(owner, declared(dispatcher, owner))


def values(owner: str, declarations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Stored values over declared defaults, for one owner."""
    stored = store.read("settings")
    return {k: stored.get(f"{owner}.{k}", spec.get("default")) for k, spec in declarations.items()}


def reveal_handles(value: Any, dispatcher) -> Any:
    """Swap every '<secret:owner.key>' inside strings (in lists and dicts too)
    for the real value. Used where the kernel itself performs the act (net.http)."""
    if isinstance(value, str):
        def real(m: re.Match) -> str:
            owner, short = m.group(1), m.group(2)
            try:
                found = current(dispatcher, owner).get(short)
            except Failed:
                found = None
            if found is None:
                raise Failed(f"the secret '{owner}.{short}' has no value", "not_found")
            return str(found)
        return HANDLE_RE.sub(real, value)
    if isinstance(value, list):
        return [reveal_handles(v, dispatcher) for v in value]
    if isinstance(value, dict):
        return {k: reveal_handles(v, dispatcher) for k, v in value.items()}
    return value
