"""What crosses between two nodes: JSON text, with bytes as base64 and a live object as a reference to it.

A live object (kernel handle(obj): a page of the browser, say) stays on the node that made it. The other node's plugins
hold a handle to a Far, which names it; passed back in a call to its own node, it stands for the object again.
"""
import base64
import json

from kernel import Failed, Handle, handle

LIMIT = 10 * 1024 * 1024 - 1024          # characters of one message: the kernel ends a connection that brings a bigger one


class Far:
    """A live object on another node."""

    def __init__(self, node, token):
        self.node, self.token = node, token


def pack(message: dict, node: str) -> str:
    """A message for a node, as text. Raises 'not_crossable' for a value that can't go, 'too_large' for one too big."""
    def out(value):
        if isinstance(value, (bytes, bytearray)):
            return {"__bytes__": base64.b64encode(value).decode("ascii")}
        if isinstance(value, Far) and value.node == node:
            return {"__yours__": value.token}
        if isinstance(value, Handle) and message["t"] in ("result", "item"):
            return {"__mine__": value.token}
        if isinstance(value, (Far, Handle)):
            raise Failed(f"a live object can only be passed to the computer it is on, and this one is not on {node}",
                         "not_crossable")
        raise Failed(f"a {type(value).__name__} can't go to another computer: pass JSON (text, numbers, lists, dicts) "
                     "or bytes", "not_crossable")
    try:
        text = json.dumps(message, default=out)
    except (TypeError, ValueError) as e:                    # a key that isn't text, a list that holds itself
        raise Failed(f"that can't go to another computer: {e}", "not_crossable") from None
    if len(text) > LIMIT:
        raise Failed(f"{len(text) / 1e6:.0f} MB is too much for one call to another computer, which carries 10 MB: do it in "
                     "parts (fs.read_bytes takes offset and length)", "too_large")
    return text


def unpack(text: str | bytes, node: str) -> dict:
    """A message a node sent."""
    def back(d):
        if len(d) == 1:
            (key, value), = d.items()
            if key == "__bytes__":
                return base64.b64decode(value)
            if key == "__mine__":
                return handle(Far(node, value))
            if key == "__yours__":
                return Handle(value)
        return d
    return json.loads(text, object_hook=back)
