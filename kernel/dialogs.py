"""Dialogs: questions the kernel puts to the person, and who may answer them.

A dialog is one question with a typed answer: an approval, or something a
plugin asks through sdk.dialog. The kernel draws nothing itself: it hands each
dialog to every answerer at once — the callables a front end gave it, and every
running plugin with a member of the kind "dialog" (its own asker included: it
may be the very channel the person uses) — and takes the first valid answer;
the others hear it was answered (.cancel(id), or {"kind": "cancel", "id"}).

An answerer that raises, returns None or answers off-type is passed over. A
dialog has no time limit. If nobody can answer, or the kernel stops first, the
answer is None — for an approval, a no. docs/SDK.md, "Asking the person".
"""
from __future__ import annotations

import itertools
import logging
import math
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

from kernel import kinds
from kernel.security import Chain

if TYPE_CHECKING:
    from kernel.dispatch import Dispatcher
    from kernel.security import Question

logger = logging.getLogger("kernel.dialogs")

CANCEL_TIMEOUT = 10.0      # seconds a dialog plugin may take to hear a dialog was cancelled
POLL = 0.5                 # seconds between looks at whether the kernel is stopping or a dialog plugin went away
MAX_TEXT = 100_000         # longest text answer
TYPES = ("choice", "boolean", "text", "secret", "number", "integer")    # secret: text never shown or observed

_ids = itertools.count(1)

Answerer = Callable[["Dialog"], Any]


@dataclass
class Dialog:
    """One question for the person. 'kind' is "approval" (the kernel asks leave
    for a call) or "input" (a plugin asks); 'type' is the answer's: "choice" (one
    of 'options': [{"answer", "label"}]), "boolean", "text", "secret", "number", "integer".
    'detail' is the whole request as plain data for an approval (Question.data),
    and who asks for input ({"who", "chain"}); 'question' is the Question itself
    (native answerers only)."""
    title: str
    body: str = ""
    type: str = "text"
    options: list[dict] = field(default_factory=list)
    default: Any = None
    kind: str = "input"
    detail: dict = field(default_factory=dict)
    question: "Question | None" = None
    id: str = field(default_factory=lambda: f"d{next(_ids)}")

    def data(self) -> dict:
        """The dialog as plain data: what a plugin's dialog member receives."""
        return {"kind": self.kind, "id": self.id, "title": self.title, "body": self.body, "type": self.type,
                "options": [dict(o) for o in self.options], "default": self.default, "detail": self.detail}

    def fits(self, answer: Any) -> bool:
        """Is this a valid answer to the dialog?"""
        if self.type == "choice":
            return any(answer == o["answer"] and type(answer) is type(o["answer"]) for o in self.options)
        if self.type == "boolean":
            return isinstance(answer, bool)
        if self.type in ("text", "secret"):
            return isinstance(answer, str) and len(answer) <= MAX_TEXT
        if self.type == "integer":
            return isinstance(answer, int) and not isinstance(answer, bool)
        if self.type == "number":
            return isinstance(answer, (int, float)) and not isinstance(answer, bool) and math.isfinite(answer)
        return False


class Dialogs:
    """The kernel's dialogs: who may answer, and asking them."""

    def __init__(self, dispatcher: "Dispatcher") -> None:
        self.dispatcher = dispatcher
        self.native: list[Answerer] = []
        self._lock = threading.Lock()          # one dialog at a time, as one person answers them
        self._closed = threading.Event()       # the kernel is stopping: open dialogs end unanswered

    def add(self, answerer: Answerer) -> None:
        """Add a native answerer (the front end's)."""
        self.native.append(answerer)

    def plugins(self) -> list:
        """The running plugins' dialog methods: [(box, "screen.show")], by method name."""
        return [(box, m.full_name) for box, m in kinds.members(self.dispatcher, "dialog")]

    def can_answer(self, chain: Chain | None = None) -> bool:
        """Is there anyone to put a dialog to?"""
        return bool(self.native or self.plugins())

    def ask(self, dialog: Dialog, chain: Chain | None = None) -> Any:
        """Put the dialog to every answerer; return the first valid answer, or
        None if nobody gave one (nobody could, every answerer passed, the
        kernel stopped, or the chain's work was cancelled). Time spent here does not count against the callers'
        timeouts."""
        chain = chain or Chain()
        with chain.paused(), self._lock:
            return self._broadcast(dialog, chain)

    def close(self) -> None:
        """The kernel is stopping: every open dialog ends now, unanswered."""
        self._closed.set()

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def _broadcast(self, dialog: Dialog, chain: Chain) -> Any:
        answers: queue.Queue = queue.Queue()
        natives, plugins = list(self.native), self.plugins()
        askers = [(f"native #{i + 1}", fn, None) for i, fn in enumerate(natives)]
        askers += [(box.name, None, (box, method)) for box, method in plugins]
        if not askers or self._closed.is_set():
            return None
        for label, fn, box in askers:
            threading.Thread(target=self._one, args=(dialog, label, fn, box, answers),
                             name=f"dialog-{dialog.id}-{label}", daemon=True).start()
        pending, winner, answer = {label for label, _, _ in askers}, None, None
        while pending:
            try:
                label, value = answers.get(timeout=POLL)
            except queue.Empty:
                if self._closed.is_set() or chain.cancelled:
                    logger.info("dialog %s (%s): the kernel is stopping or the work was cancelled; no answer", dialog.id, dialog.title)
                    break
                # A dialog plugin that went away mid-question (unloaded, died) will not answer;
                # an inline one cannot even fail, its thread just stays wherever it was.
                for label, _, plugin in askers:
                    if plugin and label in pending and (plugin[0].dead or plugin[0] not in self.dispatcher.offering):
                        logger.warning("dialog %s: %s stopped before answering; passed over", dialog.id, label)
                        pending.discard(label)
                continue
            pending.discard(label)
            if value is not None and label in {l for l, _, _ in askers}:
                winner, answer = label, value
                break
        if winner:
            logger.debug("dialog %s (%s) answered by %s", dialog.id, dialog.title, winner)
        for label, fn, box in askers:
            if label != winner:
                self._cancel(dialog, label, fn, box)
        return answer

    def _one(self, dialog: Dialog, label: str, fn, plugin, answers: queue.Queue) -> None:
        value = None
        try:
            if fn is not None:
                value = fn(dialog)
            else:
                box, method = plugin                 # no time limit: the person may take as long as they like
                value = box.call(method, [dialog.data()], chain=Chain("kernel"))
            if value is not None and not dialog.fits(value):
                logger.warning("dialog %s: %s answered %r, which does not fit a %s question; ignored",
                               dialog.id, label, value, dialog.type)
                value = None
        except Exception as e:  # noqa: BLE001 — one answerer failing must not stop the others
            logger.warning("dialog %s: %s failed: %s", dialog.id, label, e)
            value = None
        answers.put((label, value))

    def _cancel(self, dialog: Dialog, label: str, fn, plugin) -> None:
        def run() -> None:
            try:
                if fn is not None:
                    cancel = getattr(fn, "cancel", None)
                    if callable(cancel):
                        cancel(dialog.id)
                elif not plugin[0].dead:
                    plugin[0].call(plugin[1], [{"kind": "cancel", "id": dialog.id}], chain=Chain("kernel"),
                                   timeout=CANCEL_TIMEOUT)
            except Exception as e:  # noqa: BLE001
                logger.debug("dialog %s: cancelling at %s: %s", dialog.id, label, e)
        threading.Thread(target=run, name=f"dialog-{dialog.id}-cancel", daemon=True).start()
