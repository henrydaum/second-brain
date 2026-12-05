"""The bundled push plugin (bundled/plugins/push): notices on the person's devices through Web Push.

Plugin tests (see tests/README.md): the cryptography is the standards' own, checked byte for byte against their
examples (a push no browser can read fails without a word on the device); a device that subscribes is sent a first
notification it can decrypt; a notice marked "push" reaches the devices and an unmarked one does not; a device its
push service no longer has is dropped; a question nobody answers in time reaches the devices, and is still answered. The push service is a fake behind net.http's opener: nothing leaves.
"""
import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

from kernel import installs, paths, store
from kernel.dispatch import Dispatcher
from kernel.lifecycle import Lifecycle
from kernel.security import Chain
from kernel.syscalls import net

spec = importlib.util.spec_from_file_location(
    "push_webpush", Path(__file__).resolve().parents[2] / "bundled" / "plugins" / "push" / "webpush.py")
webpush = importlib.util.module_from_spec(spec)
spec.loader.exec_module(webpush)
u = webpush.unb64


def test_the_cryptography_is_the_standards():
    keys = webpush._round_keys(bytes(range(16)))                                      # FIPS 197, C.1
    assert webpush._encrypt_block(keys, bytes.fromhex("00112233445566778899aabbccddeeff")).hex() == \
        "69c4e0d86a7b0430d8cdb78070b4c55a"
    x = 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721               # RFC 6979, A.2.5
    assert webpush.public(x).hex().upper() == "04" + "60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6" \
        "7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299"
    assert webpush.sign(x, b"sample").hex().upper() == "EFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716" \
        "F7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8"
    assert webpush.sign(x, b"test").hex().upper() == "F1ABB023518351CD71D881567B1EA663ED3EFCF6C5132B354F28D3B0B7D38367" \
        "019F4113742A2B14BD25926B49C649155F267E60D3814B4C0CC84250E46F0083"
    body = webpush.encrypt(                                                           # RFC 8291, Appendix A
        u("V2hlbiBJIGdyb3cgdXAsIEkgd2FudCB0byBiZSBhIHdhdGVybWVsb24"),
        u("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4"),
        u("BTBZMqHH6r4Tts7J_aSIgg"), int.from_bytes(u("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"),
        u("DGv6ra1nlYgDCS1FRnbzlw"))
    assert webpush.b64(body) == ("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLo"
                                 "cInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLV"
                                 "WGNWQexSgSxsj_Qulcy4a-fN")


class Browser:
    """A device's side: its keys, and reading what it is sent (RFC 8291, the other way)."""
    def __init__(self, endpoint):
        self.private, self.auth = webpush.new_private(), b"0123456789abcdef"
        self.subscription = {"endpoint": endpoint, "keys": {"p256dh": webpush.b64(webpush.public(self.private)),
                                                           "auth": webpush.b64(self.auth)}}

    def read(self, body):
        salt, as_public, data = body[:16], body[21:86], body[86:]
        assert int.from_bytes(body[16:20], "big") == 4096 and body[20] == 65
        secret = webpush.ecdh(self.private, as_public)
        ikm = webpush._hkdf(self.auth, secret, b"WebPush: info\x00" + webpush.public(self.private) + as_public, 32)
        cek = webpush._hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
        nonce = webpush._hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
        text = webpush.aes_gcm(cek, nonce, data[:-16])[:-16]                     # counter mode runs both ways
        assert webpush.aes_gcm(cek, nonce, text)[-16:] == data[-16:]               # and the tag is right
        assert text.endswith(b"\x02")
        return json.loads(text[:-1])


class Service:
    """A fake push service behind net.http: it keeps what it is sent and answers 'status'."""
    def __init__(self):
        self.sent, self.status = [], 201

    def open(self, request, timeout=None):
        self.sent.append({"url": request.full_url, "headers": {k.lower(): v for k, v in request.header_items()},
                          "body": request.data})
        status = self.status

        class Reply:
            headers = {"content-type": "application/json"}
            def __init__(self): self.status, self.left = status, b"" if status < 300 else b'{"reason":"Unregistered"}'
            def read(self, n=-1): out, self.left = self.left, b""; return out
            def __enter__(self): return self
            def __exit__(self, *a): return False
        return Reply()


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    paths.relocate(tmp_path / "data")
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    service = Service()
    monkeypatch.setattr(net, "_open", service.open)
    store.write("settings", {"kernel.approval_mode": "yolo"})
    life = Lifecycle(Dispatcher(answerer=lambda dialog: life.answer(dialog)))
    life.answer = lambda dialog: "no"
    life.service = service
    life.start()
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def settle(check, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_a_device_gets_what_is_marked_to_push_and_is_dropped_when_gone(life):
    phone = Browser("https://push.example.test/sub/1")
    first = call(life, "push.subscribe", phone.subscription, "iPhone", "https://brain.example.test")
    assert first == {"device": "iPhone", "ok": True, "status": 201, "text": "sent"}
    [sent] = life.service.sent
    headers = sent["headers"]
    assert sent["url"] == phone.subscription["endpoint"] and headers["content-encoding"] == "aes128gcm"
    assert headers["ttl"] and headers["authorization"].startswith("vapid t=")
    token, key = headers["authorization"][len("vapid t="):].split(", k=")
    assert key == call(life, "push.key")["key"]
    claims = json.loads(u(token.split(".")[1]))
    assert claims["aud"] == "https://push.example.test" and claims["sub"].startswith("mailto:")
    assert claims["exp"] - time.time() <= 24 * 3600                                   # Apple refuses more than a day
    message = phone.read(sent["body"])
    assert message["web_push"] == 8030 and message["notification"]["title"] == "Notifications are on"
    assert message["notification"]["navigate"] == "https://brain.example.test/"

    again = call(life, "push.subscribe", phone.subscription, "iPhone", "https://brain.example.test")
    assert again["text"] == "kept" and len(life.service.sent) == 1                    # known: nothing sent again

    call(life, "conversations.notify", "", {"type": "notice", "title": "Not for the phone"})
    call(life, "conversations.notify", "", {"type": "notice", "title": "Inbox", "text": "3 new", "url": "/chat?t=x",
                                            "push": True})
    settle(lambda: len(life.service.sent) == 2)
    time.sleep(0.2)
    assert len(life.service.sent) == 2                                                # the unmarked one stayed home
    note = phone.read(life.service.sent[1]["body"])["notification"]
    assert (note["title"], note["body"], note["navigate"]) == ("Inbox", "3 new", "https://brain.example.test/chat?t=x")

    life.service.status = 410                                                         # the service dropped it
    [gone] = call(life, "push.test")
    assert gone["status"] == 410 and not gone["ok"]
    assert call(life, "push.devices") == []


def test_a_question_nobody_answers_reaches_the_devices(life):
    phone = Browser("https://push.example.test/sub/2")
    call(life, "push.subscribe", phone.subscription, "iPhone", "https://brain.example.test")
    call(life, "config.write", "push.remind_after", 0)                                # at once, for the test
    answered, got = threading.Event(), []
    life.answer = lambda dialog: "Ann" if answered.wait(10) else None                 # nobody at the screen, yet
    asking = threading.Thread(target=lambda: got.append(call(life, "dialog.ask", "Your name?", "For the form")))
    asking.start()
    settle(lambda: len(life.service.sent) == 2)
    note = phone.read(life.service.sent[1]["body"])["notification"]
    assert (note["title"], note["body"]) == ("Second Brain has a question", "Your name?: For the form")
    answered.set()                                                                    # the person came back
    asking.join(10)
    assert got == ["Ann"]
