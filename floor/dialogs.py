"""Dialogs: questions the floor puts to the person, and who may answer them.

A dialog is one question with a typed answer — an approval ("may 'cleaner'
delete these files?"), or something a plugin asks through sdk.dialog ("Which
folder?"). The floor does not draw dialogs itself. It hands each one to every
answerer at once and takes the first valid answer:

  native answerers   callables the front end gives the floor (the terminal's
                     prompt, a test's script). answer(dialog) -> answer or None.
                     One with a .cancel(id) attribute hears when another
                     answerer got there first.
  plugin answerers   running plugins with a @dialog method. The method gets the
                     dialog as plain data (Dialog.data) and returns the answer,
                     or None to leave it to the others; when another answerer
                     got there first it is called again with
                     {"kind": "cancel", "id": ...}, so it can take the question
                     off the screen.

An answerer that raises, returns None or returns an answer that does not fit
the dialog's type is passed over. If nobody answers within DIALOG_TIMEOUT
seconds, or nobody can answer at all, the answer is None — for an approval,
that is a no.

Every running @dialog plugin is asked, including one whose own work raised the
question — it may be the very channel the person is using. Installing one is
trusting it with the person's questions, approvals among them.
"""
from __future__ import annotations

import itertools
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

from floor.policy import Chain

if TYPE_CHECKING:
    from floor.dispatch import Dispatcher
    from floor.policy import Question

logger = logging.getLogger("floor.dialogs")

DIALOG_TIMEOUT = 300.0     # seconds to wait for an answer before taking None
DIALOG_GRACE = 10.0        # seconds past the dialog's timeout before a dialog plugin that has not returned is stopped
CANCEL_TIMEOUT = 10.0      # seconds a dialog plugin may take to hear a dialog was cancelled
MAX_TEXT = 100_000         # longest text answer
KINDS = ("approval", "input")
TYPES = ("choice", "boolean", "text", "number", "integer")

_ids = itertools.count(1)

Answerer = Callable[["Dialog"], Any]


@dataclass
class Dialog:
    """One question for the person.

    kind      "approval" (the floor asks leave for a call) or "input" (a plugin asks)
    title     one line: what is being asked
    body      more words, or ""
    type      what kind of answer: "choice" (one of options), "boolean",
              "text", "number" or "integer"
    options   for a choice: [{"answer": ..., "label": ...}], in order
    default   the answer to suggest, or None
    detail    for an approval, the whole request as plain data (Question.data);
              for input, who asks: {"who", "chain"}
    question  for an approval, the Question itself (native answerers only)
    """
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
        """The dialog as plain data: what a plugin's @dialog method receives."""
        return {"kind": self.kind, "id": self.id, "title": self.title, "body": self.body, "type": self.type,
                "options": [dict(o) for o in self.options], "default": self.default, "detail": self.detail}

    def fits(self, answer: Any) -> bool:
        """Is this a valid answer to the dialog?"""
        if self.type == "choice":
            return any(answer == o["answer"] and type(answer) is type(o["answer"]) for o in self.options)
        if self.type == "boolean":
            return isinstance(answer, bool)
        if self.type == "text":
            return isinstance(answer, str) and len(answer) <= MAX_TEXT
        if self.type == "integer":
            return isinstance(answer, int) and not isinstance(answer, bool)
        if self.type == "number":
            return isinstance(answer, (int, float)) and not isinstance(answer, bool) and math.isfinite(answer)
        return False


class Dialogs:
    """The floor's dialogs: who may answer, and asking them."""

    def __init__(self, dispatcher: "Dispatcher", timeout: float = DIALOG_TIMEOUT) -> None:
        self.dispatcher = dispatcher
        self.timeout = timeout
        self.native: list[Answerer] = []
        self._lock = threading.Lock()          # one dialog at a time, as one person answers them

    def add(self, answerer: Answerer) -> None:
        """Add a native answerer (the front end's)."""
        self.native.append(answerer)

    def plugins(self) -> list:
        """The running plugin boxes with a @dialog method."""
        return sorted((b for b in list(self.dispatcher.offering)
                       if not b.dead and b.manifest is not None and b.manifest.dialog),
                      key=lambda b: b.name)

    def can_answer(self, chain: Chain | None = None) -> bool:
        """Is there anyone to put a dialog to?"""
        return bool(self.native or self.plugins())

    def ask(self, dialog: Dialog, chain: Chain | None = None) -> Any:
        """Put the dialog to every answerer; return the first valid answer, or
        None if nobody gave one in time. Time spent here does not count against
        the callers' timeouts."""
        chain = chain or Chain()
        clocks = list(chain.clocks)
        for clock in clocks:
            clock.pause()
        try:
            with self._lock:
                return self._broadcast(dialog, chain)
        finally:
            for clock in clocks:
                clock.resume()

    def _broadcast(self, dialog: Dialog, chain: Chain) -> Any:
        answers: queue.Queue = queue.Queue()
        natives, boxes = list(self.native), self.plugins()
        askers = [(f"native #{i + 1}", fn, None) for i, fn in enumerate(natives)]
        askers += [(b.name, None, b) for b in boxes]
        if not askers:
            return None
        for label, fn, box in askers:
            threading.Thread(target=self._one, args=(dialog, label, fn, box, answers),
                             name=f"dialog-{dialog.id}-{label}", daemon=True).start()
        deadline = time.monotonic() + self.timeout
        pending, winner, answer = len(askers), None, None
        while pending:
            try:
                label, value = answers.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                logger.warning("dialog %s (%s): no answer within %gs", dialog.id, dialog.title, self.timeout)
                break
            pending -= 1
            if value is not None:
                winner, answer = label, value
                break
        if winner:
            logger.debug("dialog %s (%s) answered by %s", dialog.id, dialog.title, winner)
        for label, fn, box in askers:
            if label != winner:
                self._cancel(dialog, label, fn, box)
        return answer

    def _one(self, dialog: Dialog, label: str, fn, box, answers: queue.Queue) -> None:
        value = None
        try:
            if fn is not None:
                value = fn(dialog)
            else:
                # The person may take the whole DIALOG_TIMEOUT to answer; a plugin that has
                # not returned a little after that (it ignored the cancel) is cut off.
                value = box.call("dialog:", [dialog.data()], chain=Chain("floor"),
                                 timeout=self.timeout + DIALOG_GRACE)
            if value is not None and not dialog.fits(value):
                logger.warning("dialog %s: %s answered %r, which does not fit a %s question; ignored",
                               dialog.id, label, value, dialog.type)
                value = None
        except Exception as e:  # noqa: BLE001 — one answerer failing must not stop the others
            logger.warning("dialog %s: %s failed: %s", dialog.id, label, e)
            value = None
        answers.put((label, value))

    def _cancel(self, dialog: Dialog, label: str, fn, box) -> None:
        def run() -> None:
            try:
                if fn is not None:
                    cancel = getattr(fn, "cancel", None)
                    if callable(cancel):
                        cancel(dialog.id)
                elif not box.dead:
                    box.call("dialog:", [{"kind": "cancel", "id": dialog.id}], chain=Chain("floor"),
                             timeout=CANCEL_TIMEOUT)
            except Exception as e:  # noqa: BLE001
                logger.debug("dialog %s: cancelling at %s: %s", dialog.id, label, e)
        threading.Thread(target=run, name=f"dialog-{dialog.id}-cancel", daemon=True).start()
