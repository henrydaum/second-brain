"""The security policy: may this call happen?

BEING REDESIGNED (next step). Henry, 2026-11-20: grants "are meant to last for
the chain of provenance only" — approving A's call to B does not let B do
anything new, and nothing is approved "until the end of time". The only
lasting permissions are four standing lists in the floor's settings (sites,
folders, commands, script imports). What follows describes the interim
model, which keeps "always" answers in memory for the life of the process.

Every call a plugin or script makes through the SDK comes here before it runs.
Each method has a rating, set by the floor — never by the plugin:

  always_safe    runs without asking (writing to the log, reading a stream
                 you were given)
  safe           needs approval; this is the default for every method a
                 plugin provides, so capabilities plugins add get the same
                 scrutiny as the floor's own
  always_unsafe  refused

A plugin's 'grants' — the SDK calls the floor found in its code — is the most
it can ever be approved for. A safe call outside that list is refused
('undeclared'); one inside it is allowed once the plugin holds a grant for it.
Grants come from the user ("always" answers, kept in memory) or,
for plugins that ship with the app, from trust: a bundled plugin holds its
whole list. Installing a plugin (checkpoint 3) is where the user will approve
a store plugin's list.

A grant belongs to one plugin, identified by where it lives and its name
('workspace:notes'), so a draft in the agent's workspace never inherits the
grants of the installed plugin it shadows. When P calls Q, Q's calls are
judged under Q's grants: approving P never silently approves what Q does.

Asking needs someone present: if the chain of calls did not start with the
user (a timer, the floor loading a plugin, a thread the plugin started), the
call is refused rather than left waiting. This is best effort: a process box
says which call each request belongs to, so a plugin's own background thread
can claim to be part of a call the user is making, and get a question asked.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable

from secondbrain.sdk import Denied

MAX_DEPTH = 8                  # longest chain of plugins calling plugins
REFUSAL_MEMORY = 30.0          # seconds a "no" is remembered, so a plugin can't re-ask in a loop


class Rating(str, Enum):
    ALWAYS_SAFE = "always_safe"
    SAFE = "safe"
    ALWAYS_UNSAFE = "always_unsafe"


@dataclass(frozen=True)
class Chain:
    """Who started the work, and the plugins it passed through, last = the caller.
    'clocks' are the timeouts running along the way; they stop while the user
    is being asked something."""
    root: str = "floor"                    # "user" | "floor" | "plugin" (a plugin's own thread)
    links: tuple[str, ...] = ()
    clocks: tuple = field(default=(), compare=False, repr=False)

    @property
    def caller(self) -> str:
        return self.links[-1] if self.links else self.root

    @property
    def attended(self) -> bool:
        return self.root == "user"

    def push(self, name: str) -> "Chain":
        return Chain(self.root, self.links + (name,), self.clocks)

    def timed(self, clock) -> "Chain":
        return Chain(self.root, self.links, self.clocks + (clock,))

    def __str__(self) -> str:
        return " → ".join((self.root, *self.links))


@dataclass(frozen=True)
class Approval:
    """What the user is asked."""
    plugin: str                    # who wants it, e.g. "workspace:cleaner"
    method: str                    # the call that triggered the question
    args: list
    kwargs: dict
    chain: Chain
    methods: tuple[str, ...]       # everything approving "always" would grant

    def describe(self) -> str:
        also = [m for m in self.methods if m != self.method]
        text = f"{self.chain}: '{self.plugin}' wants to call {self.method}"
        return text + (f" (and may also use: {', '.join(also)})" if also else "")


# The approver answers "once", "always" or "no".
Approver = Callable[[Approval], str]

class Policy:
    def __init__(self, ratings: dict[str, Rating], approver: Approver | None = None,
                 default: Rating = Rating.SAFE) -> None:
        self.ratings = dict(ratings)
        self.default = default          # for methods plugins provide
        self.approver = approver
        self._granted: set[tuple[str, str]] = set()     # remembered "always" answers
        self._trusted: set[tuple[str, str]] = set()     # held because the plugin ships with the app
        self._refused: dict[tuple[str, str], float] = {}
        self._lock = threading.RLock()  # one question at a time

    def rate(self, method: str) -> Rating:
        return self.ratings.get(method, self.default)

    def granted(self, who: str, method: str) -> bool:
        return (who, method) in self._granted or (who, method) in self._trusted

    def trust(self, who: str, methods: Iterable[str]) -> None:
        """Hold these methods for as long as this process runs (plugins that ship with the app)."""
        with self._lock:
            self._trusted.update((who, m) for m in methods)

    def grant(self, who: str, methods: Iterable[str]) -> None:
        with self._lock:
            new = [(who, m) for m in methods if (who, m) not in self._granted]
            self._granted.update(new)

    def revoke(self, who: str) -> None:
        with self._lock:
            self._granted = {g for g in self._granted if g[0] != who}
            self._trusted = {g for g in self._trusted if g[0] != who}

    def check(self, chain: Chain, method: str, args: list, kwargs: dict,
              who: str | None = None, grants: Iterable[str] | None = None) -> None:
        """Return if the call may go ahead; raise Denied if not. 'who' identifies
        the caller for grants (default: its name); 'grants' is the caller's list —
        None means the floor has no list for it, and then nothing is undeclared."""
        rating = self.rate(method)
        if rating is Rating.ALWAYS_SAFE:
            return
        if rating is Rating.ALWAYS_UNSAFE:
            raise Denied(f"{method} is never allowed", "never")
        who = who or chain.caller
        grants = None if grants is None else tuple(grants)
        if grants is not None and method not in grants:
            raise Denied(f"'{who}' calls {method}, which its code does not show; calls must be written "
                         f"out as sdk.<capability>.<method>(...) to be approved", "undeclared")
        if self.granted(who, method):
            return
        if not chain.attended or self.approver is None:
            raise Denied(f"'{who}' needs your approval to call {method}, and nobody was there to give it", "unattended")
        with self._lock:
            if self.granted(who, method):                # answered while we waited for the lock
                return
            if time.monotonic() - self._refused.get((who, method), -REFUSAL_MEMORY) < REFUSAL_MEMORY:
                raise Denied(f"you did not allow '{who}' to call {method}", "refused")
            pending = [m for m in dict.fromkeys((*(grants or ()), method))
                       if self.rate(m) is Rating.SAFE and not self.granted(who, m)]
            for clock in chain.clocks:
                clock.pause()
            try:
                answer = self.approver(Approval(who, method, list(args), dict(kwargs), chain, tuple(pending)))
            finally:
                for clock in chain.clocks:
                    clock.resume()
            if answer == "always":
                self.grant(who, pending)
            elif answer != "once":
                self._refused[(who, method)] = time.monotonic()
                raise Denied(f"you did not allow '{who}' to call {method}", "refused")
