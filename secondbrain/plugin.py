"""The plugin contract: the base class every plugin subclasses.

A plugin is one file (plugins/notes.py), or a folder whose entry is plugin.py
with helper files beside it. The entry holds one Plugin subclass whose class
attributes are plain literals, so the floor can read them by parsing (see
secondbrain.manifest) without ever importing plugin code.

The SDK is handed to every method that may use it, as the argument 'sdk':

    class HealthTracker(Plugin):
        name = "health_tracker"
        requires = ["db"]

        def on_load(self, sdk):
            sdk.db.define(table="health", columns=["day", "steps"])

        @capability("health")
        def log_steps(self, sdk, day: str, steps: int) -> None:
            sdk.db.insert(table="health", row={"day": day, "steps": steps})

Words:
  capability  a named set of methods other plugins can call, e.g. "db".
              The capability name is not the plugin name: the plugin "database"
              may provide "db", and other plugins require "db".
  method      one callable of a capability, e.g. db.insert, called by other
              plugins as sdk.db.insert(...).
"""
from __future__ import annotations

import re
from typing import Any, Callable

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

CAPABILITY_MARK = "__capability__"
APPROVAL_MODE_MARK = "__approval_mode__"
DIALOG_MARK = "__dialog__"
POLICY_MARK = "__policy__"
LABEL_MARK = "__label__"
MAX_LABEL = 80                 # characters in a capability method's human-readable label
MAX_TIMEOUT = 3600.0           # the longest 'timeout' a plugin may declare, in seconds
MAX_MEMORY_MB = 16384          # the most 'memory_mb' a plugin may declare
BUILTIN_MODES = ("lockdown", "ask", "yolo")     # the floor's own approval modes


def capability(name: str, label: str = "") -> Callable[[Callable], Callable]:
    """Mark a method as part of a capability this plugin provides.

        @capability("db", label="add a row to a table")
        def insert(self, sdk, table: str, row: dict) -> int: ...

    makes db.insert available to other plugins. 'label' is optional: what the
    method does in a few plain words, as a person should read it — the floor
    shows it in approval questions instead of "db.insert" ("'agent' wants to
    add a row to a table"). Safety is decided by the method's @policy and the
    floor, never by the label.
    """
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise TypeError(f'@capability needs the capability name, e.g. @capability("db"), got {name!r}')
    if not isinstance(label, str) or "\n" in label or len(label) > MAX_LABEL:
        raise TypeError(f"@capability's label is a few words on one line, at most {MAX_LABEL} characters")

    def mark(method: Callable) -> Callable:
        setattr(method, CAPABILITY_MARK, name)
        setattr(method, LABEL_MARK, label)
        return method
    return mark


def approval_mode(name: str) -> Callable[[Callable], Callable]:
    """Offer a method as an approval mode — a way of answering the floor's
    approval questions that the user may choose, next to lockdown, ask and yolo:

        @approval_mode("careful")
        def careful(self, sdk, question: dict):
            '''Allow reading-only commands; ask the person about the rest.'''
            return True if question["call"] == "proc.run" and ... else None

    The method is called with the question as plain data and answers True
    (allow), False (refuse) or None (ask the person). Offering a mode is free;
    switching to it always needs the person's permission.
    """
    if not isinstance(name, str) or not NAME_RE.match(name) or name in BUILTIN_MODES:
        raise TypeError(f'@approval_mode needs a mode name other than {", ".join(BUILTIN_MODES)}, '
                        f'e.g. @approval_mode("careful"), got {name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, APPROVAL_MODE_MARK, name)
        return method
    return mark


def policy(method_name: str) -> Callable[[Callable], Callable]:
    """Mark a method as the policy for one capability method — the plugin's own
    rule, run by the floor before that method, in the plugin's process, read-only:

        @policy("notes.delete")
        def delete_policy(self, sdk, request):
            '''Drafts go freely; other notes ask; .keep files never.'''
            path = request["args"]["path"]
            if path.endswith(".keep"):
                return sdk.never("notes ending in .keep are never deleted")
            if path.startswith("drafts/") or path.rsplit("/", 1)[0] in request["standing"]["allow"]:
                return None                           # free
            return sdk.ask("Delete a note", f"{path} is not a draft", grant=[path.rsplit("/", 1)[0]])

    'request' is plain data: 'args' (the call's arguments by name), 'caller'
    (who asks: name, tree, trusted, description, chain) and 'standing' (the
    person's standing answers for this method: {"allow": [...], "deny": [...]},
    grants as this policy phrased them, "*" for the whole method). It answers None (free), sdk.ask(...) or sdk.never(...). A
    policy can only tighten; it may read through the SDK but change nothing;
    it has 10 seconds; if it fails, the person is asked. Named by the full
    method ("notes.delete"), one per method, written (self, sdk, request).
    The floor's own built-ins are written the same way.
    """
    if not isinstance(method_name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", method_name):
        raise TypeError(f'@policy needs the method it judges, e.g. @policy("notes.delete"), got {method_name!r}')

    def mark(method: Callable) -> Callable:
        setattr(method, POLICY_MARK, method_name)
        return method
    return mark


def dialog(method: Callable) -> Callable:
    """Mark the method that puts dialogs to a person — a question with options,
    a yes or no, some text — and returns the answer:

        @dialog
        def ask(self, sdk, dialog: dict):
            '''Show the dialog in this chat and return what the person picked.'''
            ...
            return answer            # or None: nobody is here to answer

    The floor sends every dialog to everything that can answer and takes the
    first answer; the others get {"kind": "cancel", "id": ...} to take theirs
    down. A plugin outside the app's own tree answers dialogs only once the
    person has allowed it. One @dialog method per plugin.
    """
    setattr(method, DIALOG_MARK, True)
    return method


class Plugin:
    """Base class for every plugin.

    Declarations (literals, read without importing):
      name         required; lowercase [a-z0-9_]; identifies the plugin
      description  one line saying what it does
      requires     capabilities this plugin cannot load without, e.g. ["db"]
      pip          pip packages to install before loading
      settings     {"key": {"default": ..., "description": "..."}} owned by this plugin
      autoload     False: not loaded at startup, only when asked (plugins.load)
      subprocess   True: always run in its own process, even if it ships with the app
      timeout      seconds one call into it may run (default 300, at most 3600)
      memory_mb    its memory ceiling when it runs in its own process (default 4096, at most 16384)
      min_approval_mode  an approval mode its work also runs under, besides the person's
                   choice: "lockdown" (never ask the person; refuse what needs approval),
                   "ask" (never allow without asking) or a mode a plugin offers. It can only
                   tighten: every mode in force answers a request and the strictest answer
                   wins. "" = none

    Worked out by the floor from the code, never written:
      provides     the capabilities named in this class's @capability marks
      grants       every method the plugin's files call through the SDK
                   (sdk.db.insert -> "db.insert"). This is what the user's
                   approval of the plugin covers. A capability called but not
                   required is optional: if it is missing the call raises
                   sdk.Failed.

    Methods the floor calls, all optional, all given the SDK:
      on_load(self, sdk)      after every capability in 'requires' is available
      on_unload(self, sdk)    before the plugin goes away; release what the
                              floor can't see (threads, sockets)
      @capability("x") methods: def name(self, sdk, ...)
      @approval_mode("x") methods: def name(self, sdk, question) -> True | False | None
      @dialog method:               def name(self, sdk, dialog) -> the answer, or None
      @policy("cap.method") methods: def name(self, sdk, request) -> None | sdk.ask(...) | sdk.never(...)
    """

    name: str = ""
    description: str = ""
    requires: list[str] = []
    pip: list[str] = []
    settings: dict[str, dict[str, Any]] = {}
    autoload: bool = True
    subprocess: bool = False
    timeout: float = 300.0
    memory_mb: int = 4096
    min_approval_mode: str = ""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        # Instance-level settings are the *values* (defaults filled in by the floor);
        # the class-level 'settings' dict is the declaration.
        self.settings = dict(settings or {})

    def on_load(self, sdk: Any) -> None: ...
    def on_unload(self, sdk: Any) -> None: ...

    @classmethod
    def methods(cls) -> dict[str, Callable]:
        """'capability.method' -> function, for every @capability on this class."""
        found = {}
        for attr, fn in vars(cls).items():                       # definition order
            cap = getattr(fn, CAPABILITY_MARK, None) if callable(fn) else None
            if cap:
                found[f"{cap}.{attr}"] = fn
        return found

    @classmethod
    def approval_modes(cls) -> dict[str, Callable]:
        """mode name -> function, for every @approval_mode on this class."""
        return {getattr(fn, APPROVAL_MODE_MARK): fn for fn in vars(cls).values()
                if callable(fn) and getattr(fn, APPROVAL_MODE_MARK, None)}

    @classmethod
    def policies(cls) -> dict[str, Callable]:
        """method name ("notes.delete") -> function, for every @policy on this class."""
        return {getattr(fn, POLICY_MARK): fn for fn in vars(cls).values()
                if callable(fn) and getattr(fn, POLICY_MARK, None)}

    @classmethod
    def dialog_method(cls) -> Callable | None:
        """The @dialog method, if this plugin has one."""
        return next((fn for fn in vars(cls).values() if callable(fn) and getattr(fn, DIALOG_MARK, False)), None)

    @classmethod
    def provides(cls) -> list[str]:
        return list(dict.fromkeys(m.split(".")[0] for m in cls.methods()))
