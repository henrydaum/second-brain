"""The lifecycle: the only part of the kernel that changes a plugin's state.

One worker thread takes orders from a queue, one at a time, so transitions
never race: start(), sync() (the folders changed), load / unload / reload(name),
stop(). After every order it settles, by the rule borrowed from Cordis: a
plugin runs only while every capability it requires is provided by an ACTIVE
plugin. PENDING plugins whose requirements are met load, providers first;
ACTIVE ones whose provider went away or was replaced unload, after the plugins
that loaded against them; repeat until nothing moves. An edit is an unload and
a load of one plugin, and its dependents follow. docs/KERNEL.md §6.
"""
from __future__ import annotations

import logging
import queue
import re
import threading
from pathlib import Path
from typing import Any, Callable

from kernel import installs, manifest, paths, store
from kernel.boxes import open_plugin
from kernel.syscalls import config
from kernel.dispatch import Dispatcher
from kernel.security import Chain
from kernel.registry import DISABLED, Changes, Record, Registry, State
from kernel.sdk import Denied, Failed

logger = logging.getLogger("kernel.lifecycle")

ASKABLE = ("unattended", "lockdown", "refused")      # a load refused for want of a yes: it waits, it hasn't failed
RESTARTS = 3                                         # a plugin whose box dies while running is started again this often


class Lifecycle:
    def __init__(self, dispatcher: Dispatcher, registry: Registry | None = None) -> None:
        self.dispatcher = dispatcher
        self.registry = registry or Registry()
        dispatcher.lifecycle = self
        self._orders: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()              # guards adding and removing records
        self._hook: str | None = None              # the plugin whose on_load / on_unload is running now
        self._closing = False                      # stop() was called: nothing more is loaded

    # --- orders -----------------------------------------------------------------------
    def start(self) -> Changes:
        """Begin taking orders, and load every plugin found in the folders."""
        if self._thread is None:
            self._closing = False
            self._thread = threading.Thread(target=self._work, name="lifecycle", daemon=True)
            self._thread.start()
        changes = self.sync()
        self._order(self._sweep)
        return changes

    def stop(self) -> None:
        """Unload every plugin, dependents first, and stop taking orders."""
        if self._thread is None:
            return
        self._closing = True
        record = self.registry.records.get(self._hook or "")
        box = self.dispatcher.boxes.get(self._hook or "")
        if record is not None and record.state is State.LOADING and box is not None and not box.dead:
            box.abort("its on_load was cut short: the app is stopping")   # or every order would wait it out
        self._order(self._unload_all)
        self._orders.put(None)
        self._thread.join()
        self._thread = None

    def sync(self, wait: bool = True, hold: tuple[str, ...] = ()) -> Changes | None:
        """Bring the registry in line with the plugin folders. 'hold' names plugin
        files or folders still being written: they are left as they are for now."""
        return self._order(lambda: self._sync(hold), wait=wait)

    def load(self, name: str, chain: Chain | None = None, wait: bool = True) -> dict | None:
        """Load a plugin that is pending or failed (asking the user, if its code needs a yes and 'chain' has one)."""
        return self._order(lambda: self._on_request(name, "load", chain), wait=wait)

    def unload(self, name: str, wait: bool = True) -> dict | None:
        """Unload a plugin and keep it unloaded until load() or its file changes."""
        return self._order(lambda: self._on_request(name, "unload", None), wait=wait)

    def enable(self, name: str, chain: Chain | None = None, wait: bool = True) -> dict | None:
        """Take a plugin off the disabled list and load it."""
        return self._order(lambda: self._on_request(name, "enable", chain), wait=wait)

    def disable(self, name: str, wait: bool = True) -> dict | None:
        """Put a plugin on the disabled list and unload it: it stays unloaded through restarts and edits."""
        return self._order(lambda: self._on_request(name, "disable", None), wait=wait)

    def reload(self, name: str, chain: Chain | None = None, wait: bool = True) -> dict | None:
        return self._order(lambda: self._on_request(name, "reload", chain), wait=wait)

    def install(self, name: str, chain: Chain | None = None, wait: bool = True) -> dict | None:
        """Install a found plugin now (it loads; on_install runs), or reconcile an installed one; its entry."""
        return self._order(lambda: self._install(name, chain), wait=wait)

    def uninstall(self, name: str, wait: bool = True) -> dict | None:
        """Unload and uninstall a plugin; if its files are still here it is held until loaded again."""
        return self._order(lambda: self._uninstall(name), wait=wait)

    def box_died(self, box) -> None:
        """A box ended by itself (crash, killed call). Told by the dispatcher."""
        if self._thread is not None:
            self._order(lambda: self._died(box), wait=False)

    # --- reading ------------------------------------------------------------------------
    def list(self) -> list[dict]:
        with self._lock:                           # records are not added or removed while we read
            installed, off = store.read(installs.RECORD), installs.disabled()
            return [self.registry.describe(r, installed, off) for _, r in sorted(self.registry.records.items())]

    def get(self, name: str) -> Record | None:
        return self.registry.records.get(name)

    def can_wait(self, callers: tuple[str, ...], name: str, stops: bool) -> bool:
        """May a call made by these plugins wait for an order about 'name'? Not if
        the order would stop one of them (it would wait for the call to end), nor
        if one of them is inside the on_load / on_unload the worker is running."""
        if self._hook in callers:
            return False
        stopping = {name, *self.registry.stops(name)} if stops else set()
        return not (stopping & set(callers))

    # --- the worker ---------------------------------------------------------------------
    def _order(self, fn: Callable[[], Any], wait: bool = True) -> Any:
        if self._thread is None:
            raise Failed("the plugin lifecycle is not running", "unavailable")
        if threading.current_thread() is self._thread:
            return fn()                                # an order given while carrying one out
        slot: dict = {"done": threading.Event(), "waited": wait}
        self._orders.put((fn, slot))
        if not wait:
            return None
        slot["done"].wait()
        if "error" in slot:
            raise slot["error"]
        return slot.get("value")

    def _work(self) -> None:
        while True:
            order = self._orders.get()
            if order is None:
                return
            fn, slot = order
            before = self._states()
            try:
                slot["value"] = fn()
            except BaseException as e:  # noqa: BLE001 — the worker must outlive any one order
                if not isinstance(e, Failed):
                    logger.exception("a lifecycle order failed")
                elif not slot["waited"]:                 # nobody is reading the answer (the watcher's syncs): say it here
                    logger.error("a lifecycle order failed: %s", e)
                slot["error"] = e
            finally:
                slot["done"].set()
            try:
                self._tell(before)
            except Exception:  # noqa: BLE001 — the worker must outlive any one order
                logger.exception("the observers of plugins could not be told")

    def _states(self) -> dict[str, tuple[str, int]]:
        """Each plugin's state and box: a reload, an edit or a restart is active -> active with a new box."""
        return {n: (r.state.value, id(r.box)) for n, r in self.registry.records.items()}

    def _tell(self, before: dict[str, tuple[str, int]]) -> None:
        """Every plugin observing "plugins" hears what one order changed."""
        now = self._states()
        changes = [{"name": n, "was": before[n][0] if n in before else "new", "state": now[n][0] if n in now else "disposed"}
                   for n in sorted(before.keys() | now.keys()) if before.get(n) != now.get(n)]
        if changes and not self._closing:
            self.dispatcher.observers.tell("plugins", {"changes": changes})

    # --- what the orders do (worker thread only) ----------------------------------------------
    def _sync(self, hold: tuple[str, ...] = ()) -> Changes:
        wanted = config.values(config.KERNEL, config.KERNEL_SETTINGS)["workspace"] or None   # as config.read shows it
        try:
            if paths.use_workspace(wanted):
                logger.info("the active workspace is now %s", paths.WORKSPACE.path)
        except OSError as e:
            logger.error("cannot use %r as the workspace: %s", wanted, e)
        fresh = self.registry.scan()
        for path in map(Path, hold):                 # still changing: keep what we have, take nothing new
            fresh = {n: r for n, r in fresh.items() if r.path != path}
            fresh.update({n: r for n, r in self.registry.records.items() if r.path == path})
        changes = self.registry.diff(fresh)
        for name in changes.removed:
            record = self.registry.records[name]
            self._unload(record)
            record.state = State.DISPOSED
            with self._lock:
                del self.registry.records[name]
            logger.info("%s: removed", name)
            self._gone(name, record)
        for record in [r for n, r in self.registry.records.items() if n not in changes.changed and r.path not in map(Path, hold)]:
            record.broken = ""                       # its files read as the copy still running again: drop the note
        for name in changes.changed:
            old = self.registry.records[name]
            if fresh[name].manifest is None and old.state is State.ACTIVE and old.path == fresh[name].path and any(
                    not (p := old.manifest.root / rel).is_file() or manifest._sha(p) != sha for rel, sha in old.manifest.files.items()):
                if old.broken != fresh[name].error:      # its own files saved so they do not read: the last good copy keeps running
                    logger.warning("%s: still running the last good copy; %s", name, fresh[name].error)
                old.broken = fresh[name].error
                continue
            self._unload(old)
            with self._lock:
                self.registry.records[name] = fresh[name]
            logger.info("%s: changed; %s", name, _verdict(fresh[name]))
            if fresh[name].manifest is not None:
                installs.moved(fresh[name].manifest)     # a same-named copy in another tree may have taken over
        off = installs.disabled()                    # again: a rename above may have carried a name onto the list
        for name in changes.added:
            if name in off:
                fresh[name].held = DISABLED
            with self._lock:
                self.registry.records[name] = fresh[name]
            logger.info("%s: found in %s; %s", name, fresh[name].tree, _verdict(fresh[name]))
        for name in changes.added + changes.changed:
            if fresh[name].state is State.FAILED and self.registry.records.get(name) is fresh[name]:   # not a copy kept running
                logger.warning("%s: %s", name, fresh[name].error)
            for note in self.registry.replaces(name, fresh[name].path):
                logger.warning("%s: %s", name, note)
        self._settle()
        return changes

    def _on_request(self, name: str, what: str, chain: Chain | None) -> dict:
        record = self.registry.records.get(name)
        if record is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        if what in ("load", "reload") and name in installs.disabled():
            raise Failed(f"'{name}' was turned off by the person; plugins.enable turns it back on", "unavailable")
        # what else this turns on (the plugins it needs that were off) or stops (what needs it)
        also = self.registry.needs(name) if what == "enable" else self.registry.stops(name) if what == "disable" else []
        if what in ("enable", "disable"):
            for n in [name, *also] if what == "enable" else [name]:
                installs.turn_off(n, what == "disable")
        if what in ("unload", "reload", "disable"):
            self._unload(record)
        if what in ("unload", "disable"):
            record.held = "unloaded on request" if what == "unload" else DISABLED
        else:
            for r in [self.registry.records[n] for n in also] + [record]:    # what it needs first
                if r.state is State.ACTIVE:
                    continue
                r.crashes = 0                        # loaded by hand: it may be started again after crashes, afresh
                if r.manifest is None:
                    raise Failed(r.error, "invalid")
                r.held, r.error, r.state = "", "", State.PENDING
                if not self.registry.missing(r):
                    self._load(r, chain)
        self._settle()
        if what == "disable":                        # another provider may have taken over: name only what stopped
            also = [n for n in also if (r := self.registry.records.get(n)) and r.state is not State.ACTIVE]
        return {**self.registry.describe(record), "also": also}

    def _install(self, name: str, chain: Chain | None) -> dict:
        record = self.registry.records.get(name)
        if record is None:
            raise Failed(f"no plugin named '{name}'", "not_found")
        if record.manifest is None:
            raise Failed(record.error, "invalid")
        if record.state is State.ACTIVE and installs.entry(name) is not None:
            installs.prepare(record.manifest, self.dispatcher, chain)      # installed: reconcile
        else:
            self._unload(record)                     # running from before the record knew it: load it again
            self._on_request(name, "load", chain)
        entry = installs.entry(name)
        if record.state is State.FAILED or not (entry and entry["installed"]):
            raise Failed(f"'{name}' is not installed: {self.registry.describe(record)['error']}", "not_installed")
        return entry

    def _uninstall(self, name: str) -> dict:
        record = self.registry.records.get(name)
        if record is None and installs.entry(name) is None:
            raise Failed(f"no plugin named '{name}' is installed", "not_found")
        if record is not None:
            self._unload(record)
            record.held = "uninstalled on request; loading it installs it again"
        done = installs.uninstall(name, self.dispatcher)
        self._settle()
        return {"name": name, "uninstalled": done}

    def _gone(self, name: str, record: Record | None = None) -> None:
        """A plugin's files are gone: uninstall it, if that is certain."""
        entry = installs.entry(name)
        if entry is None:            # never installed: only its place on the disabled list is left to forget
            if record is not None and not installs.unsafe(name, {"tree": record.tree, "path": str(record.path)}, self.registry.found):
                installs.turn_off(name, False)
            return
        found = self.registry.found
        now = next((m for m in found.plugins.values() if str(m.path) == entry.get("path")), None) if found else None
        if now is not None and now.name != name and installs.entry(now.name) is None:
            installs.rename(name, now.name)          # the same file under a new name: not an uninstall
            return
        why = installs.unsafe(name, entry, found)
        if why:
            logger.warning("%s: not found, but %s: keeping '%s' installed; sdk.plugins.uninstall('%s') removes it",
                           name, why, name, name)
        else:
            installs.uninstall(name, self.dispatcher)

    def _sweep(self) -> None:
        """After startup: uninstall what was removed while the app was not watching."""
        try:
            names = [n for n in installs.entries() if n not in self.registry.records]
        except Failed as e:
            logger.error("cannot check the installed plugins: %s", e)
            return
        for name in names:
            self._gone(name)

    def _died(self, box) -> None:
        for record in list(self.registry.records.values()):
            if record.box is box and record.state is State.ACTIVE:
                for dependent in self.registry.dependents(record):
                    self._unload(dependent)
                record.state, record.box, record.against = State.FAILED, None, {}
                self._retry_clashed()
                record.error = box._stopped() if hasattr(box, "_stopped") else f"'{record.name}' stopped"
                logger.warning("%s: %s", record.name, record.error)
                box.stop(unload=False)                   # tidy up after it, or its uninstall finds "a box is running"
                if record.crashes < RESTARTS:            # started again a few times; an edit starts the count afresh
                    record.crashes, record.state = record.crashes + 1, State.PENDING
                    logger.warning("%s: starting it again (%d of %d)", record.name, record.crashes, RESTARTS)
                self._settle()

    def _unload_all(self) -> None:
        while running := [r for r in self.registry.records.values() if r.state is State.ACTIVE]:
            self._unload(running[0])

    def _settle(self) -> None:
        while not self._closing:                    # stop() may arrive while a load is running
            if stale := self.registry.stale():
                self._unload(stale[0])
            elif ready := self.registry.ready():
                self._load(ready[0])
            else:
                return

    # --- the two transitions ----------------------------------------------------------------
    def _load(self, record: Record, chain: Chain | None = None) -> None:
        """PENDING -> LOADING -> ACTIVE, or FAILED (or back to PENDING, held, if it needs a yes nobody gave)."""
        if record.broken:                            # the last good copy stopped, and its file still does not read
            record.state, record.error, record.broken, record.manifest = State.FAILED, record.broken, "", None
            return
        record.state, record.error, record.clashed = State.LOADING, "", False
        record.against = {cap: p.name for cap in record.requires if (p := self.registry.provider(cap))}
        self._hook = record.name
        try:
            m = record.manifest
            fresh = installs.prepare(m, self.dispatcher, chain)
            record.box = open_plugin(m, self.dispatcher, chain=chain, installed=(lambda: installs.finish(m)) if fresh else None)
            record.state = State.ACTIVE
            for r in self.registry.records.values():     # one that failed may have failed for want of what this provides
                if r.state is State.FAILED and set(r.requires) & set(record.provides):
                    r.state = State.PENDING
        except Denied as e:
            record.against = {}
            if e.code in ASKABLE:
                # "'kernel' needs your approval for load x (...)" reads oddly after our own words: keep what and why
                what = re.sub(r"^'[^']+' needs (your )?approval for ", "", str(e))
                record.state, record.held = State.PENDING, f"needs your approval: {what}"
                logger.warning("%s: not loaded, %s", record.name, record.held)
            else:
                record.state, record.error = State.FAILED, str(e)
                logger.warning("%s: failed to load: %s", record.name, e)
        except Failed as e:
            record.state, record.error, record.against, record.clashed = State.FAILED, str(e), {}, e.code == "conflict"
            logger.warning("%s: failed to load: %s", record.name, e)
        except Exception as e:  # noqa: BLE001
            logger.exception("%s: failed to load", record.name)
            record.state, record.error, record.against = State.FAILED, f"{type(e).__name__}: {e}", {}
        finally:
            self._hook = None

    def _unload(self, record: Record) -> None:
        """ACTIVE -> UNLOADING -> PENDING; the plugins that loaded against it go first."""
        if record.state is not State.ACTIVE:
            return
        for dependent in self.registry.dependents(record):
            self._unload(dependent)
        record.state = State.UNLOADING
        self._hook = record.name
        try:
            record.box.stop()
        except Exception:  # noqa: BLE001
            logger.exception("%s: while unloading", record.name)
        finally:
            self._hook = None
        record.box, record.against, record.state = None, {}, State.PENDING
        logger.info("unloaded %s", record.name)
        self._retry_clashed()

    def _retry_clashed(self) -> None:
        """A plugin stopped: the ones that failed for clashing with a running plugin may load now,
        after the others (an edited or restarted plugin keeps what it provided)."""
        for r in self.registry.records.values():
            if r.state is State.FAILED and r.clashed:
                r.state = State.PENDING


def _verdict(record: Record) -> str:
    if record.manifest is None:
        return "refused by the validator"
    return "the validator trusts it" if record.trusted else "passes the validator, not trusted (runs in its own process)"
