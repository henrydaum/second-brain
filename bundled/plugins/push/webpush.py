"""Web Push's cryptography, in plain Python: what the standard library lacks to send one push.

  - VAPID (RFC 8292): the server signs a short JWT (ES256: ECDSA on P-256 with SHA-256) naming the push service, and
    sends it with its public key; the browser was subscribed with that same key.
  - Message encryption (RFC 8291, with RFC 8188's aes128gcm): an ephemeral P-256 key agreed with the browser's key
    and its auth secret gives an AES-128-GCM key; the body is one record.

These are standards, settled since 2017: what changes from one iOS to the next is in plugin.py (what is sent) and in
the shell's push.js and push-sw.js (how the browser takes it), never here. tests/plugins/test_push_plugin.py checks
this file byte for byte against the RFCs' own examples (RFC 8291 Appendix A, RFC 6979 A.2.5).

Pure Python is slow (a few milliseconds a key operation), which is nothing at a few pushes a day, and its timing
leaks nothing anyone could measure: it runs on the person's own computer.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlsplit

# --- P-256 (NIST, FIPS 186-4) ------------------------------------------------------------------------------------------

P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
A = P - 3
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
     0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)


def _add(p, q):
    """The sum of two points (None is the point at infinity)."""
    if p is None:
        return q
    if q is None:
        return p
    (x1, y1), (x2, y2) = p, q
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        slope = (3 * x1 * x1 + A) * pow(2 * y1, -1, P) % P
    else:
        slope = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (slope * slope - x1 - x2) % P
    return x3, (slope * (x1 - x3) - y1) % P


def _mul(k, point):
    """k times a point."""
    out = None
    while k:
        if k & 1:
            out = _add(out, point)
        point = _add(point, point)
        k >>= 1
    return out


def point(raw: bytes):
    """A public key's point from its 65 uncompressed bytes (0x04, x, y); ValueError if it is not on the curve."""
    if len(raw) != 65 or raw[0] != 4:
        raise ValueError("a P-256 public key is 65 bytes, starting 0x04")
    x, y = int.from_bytes(raw[1:33], "big"), int.from_bytes(raw[33:], "big")
    if x >= P or y >= P or (y * y - x * x * x - A * x - B) % P:
        raise ValueError("that public key is not a point on P-256")
    return x, y


def public(private: int) -> bytes:
    """The 65 uncompressed bytes of a private key's public key."""
    x, y = _mul(private, G)
    return b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")


def new_private() -> int:
    return secrets.randbelow(N - 1) + 1


def ecdh(private: int, their_public: bytes) -> bytes:
    """The shared secret: the x of private times their point, 32 bytes."""
    return _mul(private, point(their_public))[0].to_bytes(32, "big")


def _nonce(private: int, digest: bytes) -> int:
    """RFC 6979's deterministic k for one signature (no random number to get wrong)."""
    x = private.to_bytes(32, "big") + (int.from_bytes(digest, "big") % N).to_bytes(32, "big")
    v, k = b"\x01" * 32, b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + x, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + x, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        candidate = int.from_bytes(v, "big")
        if 1 <= candidate < N:
            return candidate
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign(private: int, message: bytes) -> bytes:
    """ECDSA P-256 with SHA-256: r and s, 32 bytes each (the form a JWT takes)."""
    digest = hashlib.sha256(message).digest()
    e = int.from_bytes(digest, "big") % N
    k = _nonce(private, digest)
    r = _mul(k, G)[0] % N
    s = pow(k, -1, N) * (e + r * private) % N
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


# --- AES-128 (FIPS 197) and GCM (SP 800-38D) --------------------------------------------------------------------------

def _sbox():
    box, p, q = [0] * 256, 1, 1
    while True:
        p = (p ^ (p << 1) ^ (0x1B if p & 0x80 else 0)) & 0xFF                 # p times 3
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09                                                          # q divided by 3: q is p's inverse
        rot = lambda b, n: ((b << n) | (b >> (8 - n))) & 0xFF                  # noqa: E731
        box[p] = q ^ rot(q, 1) ^ rot(q, 2) ^ rot(q, 3) ^ rot(q, 4) ^ 0x63
        if p == 1:
            break
    box[0] = 0x63
    return box


SBOX = _sbox()


def _xtime(b):
    return ((b << 1) ^ 0x1B) & 0xFF if b & 0x80 else b << 1


def _round_keys(key: bytes) -> list:
    """AES-128's 11 round keys, 16 bytes each."""
    words = [list(key[i:i + 4]) for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        temp = list(words[i - 1])
        if i % 4 == 0:
            temp = [SBOX[b] for b in temp[1:] + temp[:1]]
            temp[0] ^= rcon
            rcon = _xtime(rcon)
        words.append([a ^ b for a, b in zip(words[i - 4], temp)])
    return [sum(words[r * 4:r * 4 + 4], []) for r in range(11)]


def _encrypt_block(keys, block: bytes) -> bytes:
    s = [a ^ b for a, b in zip(block, keys[0])]
    for r in range(1, 11):
        s = [SBOX[b] for b in s]
        s = [s[(i + 4 * (i % 4)) % 16] for i in range(16)]                    # shift row i left by i
        if r < 10:
            mixed = []
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c:4 * c + 4]
                mixed += [_xtime(a0) ^ _xtime(a1) ^ a1 ^ a2 ^ a3, a0 ^ _xtime(a1) ^ _xtime(a2) ^ a2 ^ a3,
                          a0 ^ a1 ^ _xtime(a2) ^ _xtime(a3) ^ a3, _xtime(a0) ^ a0 ^ a1 ^ a2 ^ _xtime(a3)]
            s = mixed
        s = [a ^ b for a, b in zip(s, keys[r])]
    return bytes(s)


def _gmul(x: int, y: int) -> int:
    """Multiplication in GCM's field (its bit order: the first bit is the highest)."""
    z, v = 0, y
    for i in range(127, -1, -1):
        if (x >> i) & 1:
            z ^= v
        v = (v >> 1) ^ (0xE1 << 120) if v & 1 else v >> 1
    return z


def aes_gcm(key: bytes, nonce: bytes, plaintext: bytes) -> bytes:
    """AES-128-GCM with a 12-byte nonce and no associated data: the ciphertext, then the 16-byte tag."""
    keys = _round_keys(key)
    h = int.from_bytes(_encrypt_block(keys, bytes(16)), "big")
    out = bytearray()
    for i in range(0, len(plaintext), 16):
        pad = _encrypt_block(keys, nonce + (2 + i // 16).to_bytes(4, "big"))  # counters from 2 (1 masks the tag)
        out += bytes(a ^ b for a, b in zip(plaintext[i:i + 16], pad))
    tag = 0
    for i in range(0, len(out), 16):
        tag = _gmul(tag ^ int.from_bytes(out[i:i + 16].ljust(16, b"\x00"), "big"), h)
    tag = _gmul(tag ^ len(out) * 8, h)                                        # lengths: none of data, the text's
    mask = int.from_bytes(_encrypt_block(keys, nonce + b"\x00\x00\x00\x01"), "big")
    return bytes(out) + (tag ^ mask).to_bytes(16, "big")


# --- Web Push ---------------------------------------------------------------------------------------------------------

def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64(text: str) -> bytes:
    text = str(text or "").strip().replace("+", "-").replace("/", "_")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _hkdf(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    return hmac.new(prk, info + b"\x01", hashlib.sha256).digest()[:length]


def encrypt(plaintext: bytes, ua_public: bytes, auth: bytes, as_private: int | None = None,
            salt: bytes | None = None) -> bytes:
    """A push message's body (RFC 8291, aes128gcm, one record): the header, then the text encrypted for the browser
    whose public key and auth secret its subscription gave. as_private and salt are for the RFC's example; leave
    them out to get fresh ones, as every message must."""
    as_private = as_private or new_private()
    salt = salt or secrets.token_bytes(16)
    as_public = public(as_private)
    secret = ecdh(as_private, ua_public)
    ikm = _hkdf(auth, secret, b"WebPush: info\x00" + ua_public + as_public, 32)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    header = salt + (4096).to_bytes(4, "big") + bytes([len(as_public)]) + as_public
    return header + aes_gcm(cek, nonce, plaintext + b"\x02")                 # 0x02: the last record's delimiter


def vapid(endpoint: str, private: int, subject: str, now: float | None = None, life: int = 12 * 3600) -> str:
    """The Authorization header for one push service: "vapid t=<JWT>, k=<public key>". The JWT names the service
    (aud: its origin), expires after 'life' seconds (Apple refuses more than a day) and gives a contact (sub)."""
    split = urlsplit(endpoint)
    claims = {"aud": f"{split.scheme}://{split.netloc}", "exp": int((now or time.time()) + life), "sub": subject}
    head = b64(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    body = b64(json.dumps(claims, separators=(",", ":")).encode())
    token = f"{head}.{body}"
    return f"vapid t={token}.{b64(sign(private, token.encode()))}, k={b64(public(private))}"
