"""plugins — what is there, what state each plugin is in, loading, unloading
and uninstalling them, and checking a plugin's code. All free but
uninstall, which asks: whether a plugin's *code* may run is judged when it
loads (docs/POLICY.md §3), and installing its pip packages asks then too."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from kernel import discovery, kinds, paths, security, validator
from kernel.security import FREE, Ask, Caller, Verdict
from kernel.syscalls import config, terminal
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
        return caller.dispatcher.lifecycle.list()

    @capability("plugins", label="describe a plugin")
    def describe(self, caller: Caller, name: str) -> dict:
        """One plugin's declarations and the methods it provides, with their parameters ("kernel": its own settings)."""
        if name == config.KERNEL:
            return {"name": name, "description": "Second Brain itself", "settings": {
                "type": "object", "properties": config.KERNEL_SETTINGS, "additionalProperties": False}}
        record = caller.dispatcher.lifecycle.get(name) or \
            next((r for r in discovery.discover() if r.name == name), None)      # just written: not registered yet
        if record is None or record.manifest is None:
            raise Failed(f"no plugin named '{name}'" + (f" that can be read: {record.error}" if record else ""), "not_found")
        return _describe(record.manifest, kinds.definitions_of(caller.dispatcher))

    @capability("plugins", label="check a plugin's code")
    def validate(self, caller: Caller, path: str) -> dict:
        """Check a plugin file or folder the way the kernel will before loading it.
        Changes nothing. Relative paths are in the workspace's plugins folder.
        'warnings' include a member whose kind nobody defines (a misspelt kind) and a name that another
        plugin has, which this one would run instead of; 'unapproved' is what
        its pre_approve asks for that the person has not always allowed yet."""
        target = paths.resolve(path, base=paths.WORKSPACE.path / "plugins")
        if target.name == manifest.ENTRY and target.parent not in paths.dirs("plugins"):
            target = target.parent                            # a folder plugin, named by its entry file
        if paths.protected(target):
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
        life = caller.dispatcher.lifecycle
        replaces = life.registry.replaces(m.name, m.path) if life else []
        shipped = report.ok and paths.tree_of(m.path) == "bundled"    # loads inline and trusted as it is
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
        """Load a plugin that is pending or failed; its first load installs it (its pip packages, asking
        first; its on_install). Answers its entry from list()."""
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
        life, name = caller.dispatcher.lifecycle, request["args"]["name"]
        with life._lock:                             # records are not added or removed while we read
            also = life.registry.needs(name)
        one = len(also) == 1
        return Ask(f"Turn on '{name}'", f"it needs {_names(also)}, which {'is' if one else 'are'} "
                   f"turned off: {'it comes' if one else 'they come'} on too") if also else FREE

    @policy("plugins.disable")
    def disable_policy(self, caller: Caller, request: dict) -> Verdict:
        """Turning off another plugin asks, naming what stops with it: it stays off at every start. Your own is free."""
        life, name = caller.dispatcher.lifecycle, request["args"]["name"]
        if name == caller.name:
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

    @capability("plugins", label="uninstall a plugin")
    def uninstall(self, caller: Caller, name: str) -> dict:
        """Uninstall a plugin: unload it, run its on_uninstall, remove its settings, delete its storage
        folder, and the Python packages its install put in (unless something else needs them), and forget
        it. Works whether or not its files are still here: if they are, it stays unloaded, and the next
        time it loads it is installed again (settings back to their defaults, on_install runs). Use it to
        clean up a plugin the kernel would not uninstall by itself, or to reset one."""
        life = caller.dispatcher.lifecycle
        wait = life.can_wait(caller.chain.links, name, stops=True)
        return life.uninstall(name, wait=wait) or {"name": name, "scheduled": "uninstall"}

    @policy("plugins.uninstall")
    def uninstall_policy(self, caller: Caller, request: dict) -> Verdict:
        """Always asks: it removes the plugin's settings, its stored data and the Python packages it installed."""
        return Ask(f"Uninstall '{request['args']['name']}'", "remove its settings, delete its stored data (its storage folder) "
                   "and remove the Python packages it installed", always=False)

    @staticmethod
    def _order(caller: Caller, what: str, name: str) -> dict:
        life = caller.dispatcher.lifecycle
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
        "methods": [{**d, "meta": kinds.meta_of(x, known)} for d, x in zip(m.described(), m.methods)],
    }
