"""plugins — what is there, what state each plugin is in, loading, unloading,
installing and uninstalling them, and checking a plugin's code. All free but
uninstall, which asks: whether a plugin's *code* may run is judged when it
loads (docs/POLICY.md §3), and installing its pip packages asks then too."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from kernel import discovery, kinds, paths, security, validator
from kernel.security import FREE, Ask, Verdict
from kernel.syscalls import Caller, config, resolve_path, terminal
from kernel.syscalls.fs import _protected
from kernel import manifest
from kernel.manifest import ManifestError
from kernel.plugin import capability, policy
from kernel.sdk import Denied, Failed


ANY = "*"          # plugins.call: made by name, by a plugin trusted to (kernel/dispatch.py, _check)


class Plugins:
    name = "plugins"

    @capability("plugins", label="list the plugins")
    def list(self, caller: Caller) -> list[dict]:
        """Every plugin found in the three trees, with its state (pending, loading,
        active, unloading, failed) and, if it is not running, why."""
        life = caller.dispatcher.lifecycle
        if life is None:
            raise Failed("nothing here is managing plugins", "unavailable")
        return life.list()

    @capability("plugins", label="describe a plugin")
    def describe(self, caller: Caller, name: str) -> dict:
        """One plugin's declarations and the methods it provides, with their parameters ("kernel": its own settings)."""
        if name == config.KERNEL:
            return {"name": name, "description": "Second Brain itself", "settings": {
                "type": "object", "properties": config.KERNEL_SETTINGS, "additionalProperties": False}}
        held = caller.dispatcher.lifecycle and caller.dispatcher.lifecycle.get(name)   # as read: rediscovering is slow
        found = None if held and held.manifest else discovery.discover(paths.dirs("plugins")).plugins
        m = held.manifest if found is None else found.get(name)
        if m is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        return _describe(m, kinds.definitions_of(caller.dispatcher) if found is None else kinds.definitions(found.values()))

    @capability("plugins", label="check a plugin's code")
    def validate(self, caller: Caller, path: str) -> dict:
        """Check a plugin file or folder the way the kernel will before loading it.
        Changes nothing. Relative paths are in the workspace's plugins folder.
        'warnings' include a member whose kind nobody defines (a misspelt kind) and a name that another
        plugin has, which this one would run instead of; 'unapproved' is what
        its pre_approve asks for that the person has not always allowed yet."""
        target = resolve_path(path, base=paths.WORKSPACE.path / "plugins")
        if target.name == manifest.ENTRY and target.parent not in paths.dirs("plugins"):
            target = target.parent                            # a folder plugin, named by its entry file
        if _protected(target):
            raise Denied(f"{path} is one of the kernel's own records, not a plugin", "protected")
        known = kinds.definitions_of(caller.dispatcher)       # the kinds its members must fit
        try:
            m = manifest.read(target)
            known = {**kinds.definitions([m]), **known}       # the kinds it defines itself count before it has loaded
            kinds.check(m, known)
        except ManifestError as e:
            return {"ok": False, "errors": [str(e)], "warnings": []}
        for kind in m.kinds:                                  # the one-definer rule, as load applies it
            definer = known.get(kind, {}).get("definer", m.name)
            if definer != m.name:
                return {"ok": False, "errors": [f"{m.path}: would fail to load: the kind '{kind}' is already defined by '{definer}'"],
                        "warnings": []}
        report = validator.validate({rel: m.root / rel for rel in m.files})
        located = paths.locate(m.path, resolve=False)
        life = caller.dispatcher.lifecycle
        replaces = life.registry.replaces(m.name, m.path) if life else []
        shipped = report.ok and located is not None and located.tree.name == "bundled"    # loads inline and trusted as it is
        return {"ok": report.ok, "trusted": report.trusted or shipped,
                "verdict": "Passes: trusted (it ships with the app)." if shipped else report.render(),
                "errors": [str(f) for f in report.errors],         # (what ships is trusted whatever the validator would warn of)
                "warnings": ([] if shipped else [str(f) for f in report.warnings]) + kinds.notes(m, known) + replaces,
                "needs_process": report.needs_process and not shipped, **_describe(m, known)}

    @capability("plugins", label="call a method by name")
    def call(self, caller: Caller, method: str, args: list | None = None, kwargs: dict | None = None, by: str = "") -> Any:
        """Call any method by its name, judged as sdk.<capability>.<method>(...) written out would be. Only for a
        plugin that ships with the app and passes on what others ask for (network): its own code can't show what.
        'by' is who started the work, in the words a question about it uses: "started by the computer Windows"."""
        if caller.tree != "bundled":
            raise Denied("only a plugin that ships with Second Brain may call a method by its name", "undeclared")
        chain = replace(caller.chain, root=by) if by else caller.chain
        return caller.dispatcher.dispatch(chain, method, list(args or []), dict(kwargs or {}), via=ANY)

    @capability("plugins", label="load a plugin")
    def load(self, caller: Caller, name: str) -> dict:
        """Load a plugin that is pending or failed. Answers its entry from list()."""
        return self._order(caller, "load", name)

    @capability("plugins", label="unload a plugin")
    def unload(self, caller: Caller, name: str) -> dict:
        """Unload a plugin (the plugins that need it unload first). It stays
        unloaded until load() or until its file changes."""
        return self._order(caller, "unload", name)

    @capability("plugins", label="turn a plugin on")
    def enable(self, caller: Caller, name: str) -> dict:
        """Turn a plugin back on: take it off the disabled list and load it, with the plugins it needs
        that were turned off too. Answers its entry from list(), with 'also': the others turned on."""
        return self._order(caller, "enable", name)

    @capability("plugins", label="turn a plugin off")
    def disable(self, caller: Caller, name: str) -> dict:
        """Turn a plugin off: unload it (what needs it unloads first) and keep it unloaded
        through restarts and edits, until enable(). Uninstalling it, or deleting its files, forgets this.
        'also' in the answer names what stopped with it; those come back when it does."""
        return self._order(caller, "disable", name)

    @policy("plugins.enable")
    def enable_policy(self, caller: Caller, request: dict) -> Verdict:
        """Free, unless it needs plugins that were turned off: then it asks, naming them."""
        life, name = caller.dispatcher.lifecycle, request["args"].get("name")
        if life is None:
            return FREE                              # the call itself then fails: nothing manages plugins
        with life._lock:                             # records are not added or removed while we read
            also = life.registry.needs(name)
        one = len(also) == 1
        return Ask(f"Turn on '{name}'", f"it needs {_names(also)}, which {'is' if one else 'are'} "
                   f"turned off: {'it comes' if one else 'they come'} on too") if also else FREE

    @policy("plugins.disable")
    def disable_policy(self, caller: Caller, request: dict) -> Verdict:
        """Turning off another plugin asks, naming what stops with it: it stays off at every start. Your own is free."""
        life, name = caller.dispatcher.lifecycle, request["args"].get("name")
        if name == caller.name or life is None:
            return FREE
        with life._lock:
            stops = life.registry.stops(name)
        s = "s" if len(stops) == 1 else ""
        return Ask(f"Turn off '{name}'", "unload it now and keep it unloaded at every start, until it is turned on again"
                   + (f"; {_names(stops)} need{s} it and stop{s} with it" if stops else ""))

    @capability("plugins", label="reload a plugin")
    def reload(self, caller: Caller, name: str) -> dict:
        """Unload and load a plugin again, with whatever depends on it."""
        return self._order(caller, "reload", name)

    @capability("plugins", label="install a plugin")
    def install(self, caller: Caller, name: str) -> dict:
        """Install a plugin found in the folders now — its pip packages (asking
        first), its settings' defaults, its on_install — by loading it; if it is
        installed already, bring its install in line with its current code.
        Answers its install record: {tree, path, pip, settings, uninstall_hook, installed}."""
        life = caller.dispatcher.lifecycle
        if life is None:
            raise Failed("nothing here is managing plugins", "unavailable")
        if life.get(name) is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        if not life.can_wait(caller.chain.links, name, stops=True):
            raise Failed(f"'{name}' cannot be installed from inside its own work; ask again afterwards", "busy", True)
        return life.install(name, chain=caller.chain)

    @capability("plugins", label="uninstall a plugin")
    def uninstall(self, caller: Caller, name: str) -> dict:
        """Uninstall a plugin: unload it, run its on_uninstall, remove its settings, delete its storage
        folder, and the Python packages its install put in (unless something else needs them), and forget
        it. Works whether or not its files are still here: if they are, it stays unloaded, and the next
        time it loads it is installed again (settings back to their defaults, on_install runs). Use it to
        clean up a plugin the kernel would not uninstall by itself, or to reset one."""
        life = caller.dispatcher.lifecycle
        if life is None:
            raise Failed("nothing here is managing plugins", "unavailable")
        wait = life.can_wait(caller.chain.links, name, stops=True)
        return life.uninstall(name, wait=wait) or {"name": name, "scheduled": "uninstall"}

    @policy("plugins.uninstall")
    def uninstall_policy(self, caller: Caller, request: dict) -> Verdict:
        """Always asks: it removes the plugin's settings, its stored data and the Python packages it installed."""
        name = request["args"].get("name")
        return Ask(f"Uninstall '{name}'", "remove its settings, delete its stored data (its storage folder) "
                   "and remove the Python packages it installed", always=False)

    @staticmethod
    def _order(caller: Caller, what: str, name: str) -> dict:
        life = caller.dispatcher.lifecycle
        if life is None:
            raise Failed("nothing here is managing plugins", "unavailable")
        if life.get(name) is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        holder = terminal.of(caller.dispatcher).holder
        doing = {"unload": "unloading", "disable": "turning off"}.get(what)
        if doing and holder and not life.can_wait((holder,), name, stops=True):     # it, or what it needs
            raise Denied(f"{doing} '{name}' would stop '{holder}', which holds the terminal"
                         + (" (reload it instead)" if what == "unload" else ""), "never")
        # A plugin can't wait for its own stop (or one it is causing): the order is carried out once the call returns.
        wait = life.can_wait(caller.chain.links, name, stops=what not in ("load", "enable"))
        kwargs = {"wait": wait} if what in ("unload", "disable") else {"wait": wait, "chain": caller.chain}
        done = getattr(life, what)(name, **kwargs)
        return done or {**life.registry.describe(life.get(name)), "scheduled": what}


def _names(names: list[str]) -> str:
    """'a', 'a' and 'b', 'a', 'b' and 'c'."""
    quoted = [f"'{n}'" for n in names]
    return " and ".join([", ".join(quoted[:-1]), quoted[-1]] if len(quoted) > 1 else quoted)


def _policy_doc(m: manifest.Manifest, method: str) -> Any:
    """What the plugin's @policy for a method says of itself: its docstring, True if
    it has none, False if the method has no policy."""
    return next((p.doc or True for p in m.policies if p.method == method), False)


def _describe(m: manifest.Manifest, known: dict[str, dict]) -> dict[str, Any]:
    """'known' is every kind defined (kernel/kinds.py): a member's meta shows the kind's defaults filled in."""
    return {
        "name": m.name, "description": m.description, "requires": list(m.requires),
        "provides": list(m.provides), "grants": list(m.grants), "pip": list(m.pip),
        "pre_approve": {k: list(v) for k, v in m.pre_approve.items()},
        "unapproved": {k: list(v) for k, v in security.unapproved(m.pre_approve).items()},
        "settings": {"type": "object", "properties": m.settings, "additionalProperties": False},   # one schema
        "files": list(m.files), "kinds": m.kinds, "notes": kinds.notes(m, known),
        "policies": [{"method": p.method, "doc": p.doc} for p in m.policies],    # its own rules for its methods
        "methods": [{"name": x.full_name, "label": x.label, "doc": x.doc, "returns": x.returns,
                     "policy": _policy_doc(m, x.full_name), "kind": x.kind, "stream": x.stream,
                     "meta": {**known.get(x.kind, {}).get("meta", {}), **x.meta} if x.kind else {},
                     "parameters": [{"name": p.name, "annotation": p.annotation, "default": p.default,
                                     "required": not p.has_default and not p.name.startswith("**")}
                                    for p in x.parameters]} for x in m.methods],
    }
