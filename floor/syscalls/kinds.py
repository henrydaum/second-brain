"""kinds — the members of a kind: list them, call one chosen at run time, and see
which kinds are defined.

    sdk.kinds.defined()                                   -> [{name, definer, description, ...}]
    sdk.kinds.list("tool")                                -> [{name, plugin, label, doc, params, schema, ...}]
    sdk.kinds.call("tool", "weather.forecast", {"city": "Paris"})

A kind (floor/kinds.py) is a label on capability methods: @capability("weather",
kind="tool"). kinds.call is the one way to call a method whose name is chosen at
run time, and it reaches only members of the kind named — which is a literal in
the caller's code, recorded as the grant "kind:tool". The call is then the
caller's own: the member's policy, label, standing answers and timeouts apply
as for sdk.weather.forecast(...). A closed kind answers to its definer alone.
"""
from __future__ import annotations

from typing import Any

from floor import kinds
from floor.syscalls import Caller
from secondbrain.plugin import capability
from secondbrain.sdk import Failed


class Kinds:
    name = "kinds"

    @capability("kinds", label="list the kinds of method")
    def defined(self, caller: Caller) -> list[dict]:
        """Every kind defined, by name: {name, definer, description, params or
        methods (+ required), meta, closed}. 'definer' is a plugin's name, or
        "floor" for its own two."""
        known = kinds.definitions_of(caller.dispatcher)
        return [{"name": name, **spec} for name, spec in sorted(known.items())]

    @capability("kinds", label="list the members of a kind")
    def list(self, caller: Caller, kind: str) -> list[dict]:
        """The members of a kind among the running plugins, one per method, by name:
        {name, capability, method, plugin, tree, label, doc, params: [{name, type,
        default, required, doc}], schema, stream, meta}. 'schema' is a JSON Schema
        for the arguments, from the annotations and the docstring's Args: lines;
        'stream' says the method yields; 'meta' is the kind's defaults under the
        member's own keywords."""
        known = self._known(caller, kind)
        return [kinds.describe(box, m, known) for box, m in kinds.members(caller.dispatcher, kind)]

    @capability("kinds", label="call a member of a kind")
    def call(self, caller: Caller, kind: str, name: str, args: dict | None = None) -> Any:
        """Call one member of a kind by name, with its arguments by keyword. The
        call is the caller's own, judged as sdk.<capability>.<method>(**args) would be."""
        self._known(caller, kind)
        if args is not None and not isinstance(args, dict):
            raise Failed("args are the member's arguments by name, a dict", "invalid_argument")
        if not any(m.full_name == name for _, m in kinds.members(caller.dispatcher, kind)):
            raise Failed(f"'{name}' is not a member of the kind '{kind}'; kinds.list('{kind}') names them", "not_found")
        return caller.dispatcher.dispatch(caller.chain, name, [], dict(args or {}), via=kind)

    @staticmethod
    def _known(caller: Caller, kind: str) -> dict[str, dict]:
        """The definitions, once the kind is one of them and open to this caller."""
        known = kinds.definitions_of(caller.dispatcher)
        if not isinstance(kind, str) or kind not in known:
            raise Failed(f"no kind '{kind}'; kinds.defined() names them", "not_found")
        why = kinds.closed_to(caller.name, kind, known)
        if why:
            what = "the floor's own" if known[kind]["definer"] == kinds.FLOOR else "closed"
            raise Failed(f"the kind '{kind}' is {what}; {why}", "closed")
        return known
