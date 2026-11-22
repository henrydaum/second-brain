"""For the SDK tour: a plugin that hands out live objects (handles) and streams.

A notebook is an ordinary Python object that stays inside this plugin; callers
get a reference (a handle) and pass it back. 'count' yields its answers one by
one, which makes it a stream.
"""
from secondbrain import Plugin, capability, handle


class Notebook:
    def __init__(self, title: str) -> None:
        self.title = title
        self.lines: list[str] = []


class TourObjects(Plugin):
    name = "tour_objects"
    description = "Hands out notebooks (handles) and counts aloud (streams), for the SDK tour."

    def on_load(self, sdk):
        self.stopped_at = []             # where each stream that was ended early had got to

    @capability("tour_objects")
    def open(self, sdk, title: str):
        """A new notebook. The caller gets a handle, not the notebook."""
        return handle(Notebook(title))

    @capability("tour_objects")
    def add(self, sdk, book, line: str) -> int:
        """Write a line into a notebook; 'book' arrives here as the real object again."""
        book.lines.append(line)
        return len(book.lines)

    @capability("tour_objects")
    def show(self, sdk, book) -> dict:
        return {"title": book.title, "lines": list(book.lines)}

    @capability("tour_objects")
    def count(self, sdk, upto: int):
        """Count from 1 to 'upto', one number at a time: a stream."""
        n = 0
        try:
            for n in range(1, upto + 1):
                yield n
        finally:
            if n < upto:                 # the reader stopped listening before the end
                self.stopped_at.append(n)

    @capability("tour_objects")
    def stopped(self, sdk) -> list:
        """Where each stream that was ended early had got to."""
        return list(self.stopped_at)
