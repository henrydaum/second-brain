"""The wire: what crosses a box boundary, and how."""
import io

import pytest

from secondbrain import Denied, Failed, wire


def test_values_roundtrip():
    value = {"s": "héllo", "n": 1, "f": 1.5, "b": True, "none": None, "list": [1, (2, 3)], "bytes": b"\x00\xff"}
    assert wire.roundtrip(value) == {**value, "list": [1, [2, 3]]}


@pytest.mark.parametrize("value", [object(), {1: "int key"}, float("nan"), {"__bytes__": "x"}, {1, 2}])
def test_what_cannot_cross_is_refused_in_the_sender(value):
    with pytest.raises(Failed) as err:
        wire.encode(value)
    assert err.value.code == "not_crossable"


def test_messages_over_a_stream():
    buf = io.BytesIO()
    wire.write(buf, {"k": "call", "id": 1, "method": "a.b", "args": [b"raw"], "kwargs": {}})
    wire.write(buf, {"k": "return", "id": 1, "ok": True, "value": None})
    buf.seek(0)
    assert wire.read(buf) == {"k": "call", "id": 1, "method": "a.b", "args": [b"raw"], "kwargs": {}}
    assert wire.read(buf)["k"] == "return"
    assert wire.read(buf) is None


@pytest.mark.parametrize("line", [b"not json\n", b"[1]\n", b'{"no_k": 1}\n', b'{"k": "x"}'])
def test_bad_messages_are_protocol_errors(line):
    with pytest.raises(wire.ProtocolError):
        wire.read(io.BytesIO(line))


def test_size_cap(monkeypatch):
    monkeypatch.setattr(wire, "MAX_MESSAGE", 100)
    with pytest.raises(Failed) as err:
        wire.pack({"k": "x", "v": "a" * 200})
    assert err.value.code == "too_large"
    with pytest.raises(wire.ProtocolError):
        wire.read(io.BytesIO(b'{"k":"' + b"a" * 200 + b'"}\n'))


def test_retryable_crosses():
    with pytest.raises(Failed) as raised:
        wire.raise_error(wire.error_of(Failed("busy", "timeout", retryable=True)))
    assert raised.value.retryable is True and Denied("no").retryable is False


def test_errors_keep_their_kind_and_code():
    for exc in (Denied("no", "refused"), Failed("gone", "box_exited"), ValueError("boom")):
        err = wire.error_of(exc)
        with pytest.raises(Failed) as raised:
            wire.raise_error(err)
        assert type(raised.value) is (Denied if isinstance(exc, Denied) else Failed)
        assert raised.value.code == {"Denied": "refused", "Failed": "box_exited", "ValueError": "error"}[type(exc).__name__]
