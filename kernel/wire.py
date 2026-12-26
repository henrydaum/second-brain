"""The wire between a box and the kernel: one JSON object per line.

Values that may cross: None, bool, int, float (finite), str, list/tuple,
dict with str keys, bytes (sent as {"__bytes__": base64}) and handles
({"__handle__": token} / {"__stream__": token}). Anything else
is refused in the sender, before a byte is written — live objects stay with
their owner (docs/KERNEL.md §4, "Objects"). The same encode/decode runs for inline
boxes too, so a plugin sees identical values wherever it runs.

The exchange between the kernel and a process box. Every message is an
object with a kind 'k'; calls and requests carry an id chosen by their sender,
so several can be in flight at once and nested calls work.

  kernel -> box
    start   {mode: "plugin"|"script", name, package, root, files, entry,
             class_name, methods, settings, memory_mb}
    call    {id, caller, tags, method, args, kwargs}   'caller' and 'tags': who
                                            called, and the chain's context tags.
                                            A provided method, on_load/on_unload,
                                            a script function, own:<method> (a
                                            thread or a timer's tick), or the kernel's
                                            __stream_next__ / __release__ / __printed__
    result  {id, ok, value | error}         answer to one of the box's requests
    setting {key, value}                    one of the plugin's settings was written
  box -> kernel
    ready   {ok, methods | error}           after loading and checking the code
    request {id, call, tags, method, args, kwargs}  plugin code used the SDK;
                                            'call' is the call it happened during,
                                            'tags' what sdk.scope() adds for it
    return  {id, ok, value | error}         answer to a call
  error = {kind: "denied"|"failed", message, code, retryable}
End of the kernel's stream means stop: the box exits.
"""
from __future__ import annotations

import base64
import json
import math
from typing import Any, BinaryIO

from kernel.sdk import Denied, Failed, Handle

MAX_MESSAGE = 16 * 1024 * 1024            # bytes per line; bigger data goes by file path
MAX_ERROR = 100_000                       # characters of an error's message that cross; the rest is cut
RESERVED = ("__bytes__", "__handle__", "__stream__")   # dict keys the wire uses for itself


class ProtocolError(Exception):
    """The other side sent something that is not a valid message."""


def encode(value: Any, held: list | None = None) -> Any:
    """Turn a value into plain JSON data, or raise Failed naming what can't cross. With 'held' (roundtrip's), bytes
    are kept there, as they are, rather than written out: they cannot change, so they need no copy."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise Failed("text with unpaired surrogate characters cannot cross the box boundary", "not_crossable") from None
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Failed(f"{value!r} cannot cross the box boundary", "not_crossable")
        return value
    if isinstance(value, Handle):
        return {"__stream__" if value.stream else "__handle__": value.token}
    if isinstance(value, (bytes, bytearray, memoryview)):
        if held is not None:
            held.append(bytes(value))
            return {"__bytes__": len(held) - 1}
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return [encode(v, held) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise Failed(f"dict key {k!r} cannot cross the box boundary; keys must be strings", "not_crossable")
            if k in RESERVED and len(value) == 1:
                raise Failed(f"a dict whose only key is {k!r} cannot cross the box boundary", "not_crossable")
            out[k] = encode(v, held)
        return out
    raise Failed(f"a {type(value).__name__} cannot cross the box boundary; send data (text, numbers, "
                 "lists, dicts, bytes) or a file path instead", "not_crossable")


def decode(value: Any, held: list | None = None) -> Any:
    if isinstance(value, list):
        return [decode(v, held) for v in value]
    if isinstance(value, dict):
        if len(value) == 1:
            if "__bytes__" in value:
                return held[value["__bytes__"]] if held is not None else base64.b64decode(value["__bytes__"])
            if "__handle__" in value:
                return Handle(str(value["__handle__"]))
            if "__stream__" in value:
                return Handle(str(value["__stream__"]), stream=True)
        return {k: decode(v, held) for k, v in value.items()}
    return value


def walk(value: Any, fn) -> Any:
    """Rebuild a decoded value, replacing every Handle h in it with fn(h)."""
    if isinstance(value, Handle):
        return fn(value)
    if isinstance(value, list):
        return [walk(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: walk(v, fn) for k, v in value.items()}
    return value


def roundtrip(value: Any) -> Any:
    """What the other side of a wire would receive — same values, same errors,
    same size limit. Inline boxes use this so both kinds behave alike. Bytes go through as they are (encode's
    'held'), counted at the size their base64 would be on a pipe."""
    held: list = []
    text = json.dumps(encode(value, held), ensure_ascii=False, allow_nan=False)
    size = len(text) + sum(4 * ((len(b) + 2) // 3) + 2 - len(str(i)) for i, b in enumerate(held))
    if size > MAX_MESSAGE:
        raise Failed(f"a value of {size} characters is over the {MAX_MESSAGE} byte limit; "
                     "send large data as a file path", "too_large")
    return decode(json.loads(text), held)


def pack(message: dict) -> bytes:
    data = json.dumps(encode(message), separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE:
        raise Failed(f"message of {len(data)} bytes is over the {MAX_MESSAGE} byte limit; "
                     "send large data as a file path", "too_large")
    return data


def read(stream: BinaryIO) -> dict | None:
    """The next message, or None at end of stream."""
    line = stream.readline(MAX_MESSAGE + 1)
    if not line:
        return None
    if len(line) > MAX_MESSAGE or not line.endswith(b"\n"):
        raise ProtocolError("message too long or cut off")
    try:
        message = decode(json.loads(line))
    except (ValueError, RecursionError) as e:            # not JSON, bytes that are not base64, or nested too deep to read
        raise ProtocolError(f"not readable: {e}") from None
    if not isinstance(message, dict) or not isinstance(message.get("k"), str):
        raise ProtocolError("a message must be an object with a 'k' field")
    return message


def error_of(exc: BaseException) -> dict:
    """The wire form of an exception: {"kind": "denied"|"failed", "message", "code"}. The message
    is made safe to send (half an emoji, or megabytes of text, must not stop the answer)."""
    def safe(value: Any) -> str:
        try:
            return str(value)[:MAX_ERROR].encode("utf-8", "backslashreplace").decode("utf-8")
        except Exception:  # noqa: BLE001 — an exception whose own str() fails
            return type(value).__name__
    if isinstance(exc, Denied):
        return {"kind": "denied", "message": safe(exc), "code": safe(exc.code)}
    if isinstance(exc, Failed):
        return {"kind": "failed", "message": safe(exc), "code": safe(exc.code), "retryable": bool(exc.retryable)}
    return {"kind": "failed", "message": f"{type(exc).__name__}: {safe(exc)}", "code": "error"}


def raise_error(error: dict) -> None:
    if error.get("kind") == "denied":
        raise Denied(str(error.get("message", "")), str(error.get("code") or "denied"))
    raise Failed(str(error.get("message", "")), str(error.get("code") or "failed"), bool(error.get("retryable")))
