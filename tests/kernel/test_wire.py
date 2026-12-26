"""The wire: what crosses a box boundary, and how.

Tenet 5: only JSON crosses the wall (plus bytes), what cannot cross is refused in the sender,
a malformed or oversized message is a protocol error, and an error keeps its kind and code.
"""
import io

import pytest

from kernel import Denied, Failed, wire


def test_json_and_bytes_cross_and_nothing_else():
    value = {"s": "héllo", "n": 1, "f": 1.5, "b": True, "none": None, "list": [1, (2, 3)], "bytes": b"\x00\xff"}
    assert wire.roundtrip(value) == {**value, "list": [1, [2, 3]]}
    for bad in (object(), {1: "int key"}, float("nan"), "\udc80"):
        with pytest.raises(Failed) as err:
            wire.encode(bad)
        assert err.value.code == "not_crossable", bad


def test_messages_are_framed_checked_and_capped(monkeypatch):
    buf = io.BytesIO()
    buf.write(wire.pack({"k": "call", "id": 1, "method": "a.b", "args": [b"raw"], "kwargs": {}}))
    buf.seek(0)
    assert wire.read(buf) == {"k": "call", "id": 1, "method": "a.b", "args": [b"raw"], "kwargs": {}}
    assert wire.read(buf) is None
    for line in (b"not json\n", b"[1]\n", b'{"no_k": 1}\n', b'{"k":"x","v":{"__bytes__":"a"}}\n',
                 b'{"k":"x","v":' + b"[" * 5000 + b"]" * 5000 + b"}\n"):       # nested too deep to read
        with pytest.raises(wire.ProtocolError):
            wire.read(io.BytesIO(line))
    monkeypatch.setattr(wire, "MAX_MESSAGE", 100)
    with pytest.raises(Failed) as err:
        wire.pack({"k": "x", "v": "a" * 200})
    assert err.value.code == "too_large"
    with pytest.raises(wire.ProtocolError):
        wire.read(io.BytesIO(b'{"k":"' + b"a" * 200 + b'"}\n'))


def test_errors_keep_their_kind_code_and_retryable():
    for exc, kind, code in ((Denied("no", "refused"), Denied, "refused"), (Failed("gone", "box_exited"), Failed, "box_exited"),
                            (ValueError("boom"), Failed, "error")):
        with pytest.raises(Failed) as raised:
            wire.raise_error(wire.error_of(exc))
        assert type(raised.value) is kind and raised.value.code == code
    with pytest.raises(Failed) as raised:
        wire.raise_error(wire.error_of(Failed("busy", "timeout", retryable=True)))
    assert raised.value.retryable is True
    sent = wire.error_of(Failed("half an emoji \ud83d" + "x" * (2 * wire.MAX_ERROR)))   # still crosses: made safe, and cut
    assert len(wire.pack({"error": sent})) < 2 * wire.MAX_ERROR and "emoji" in sent["message"]
    assert wire.pack({"error": wire.error_of(Failed("could not", ValueError("x")))})      # a code that is no text crosses too
