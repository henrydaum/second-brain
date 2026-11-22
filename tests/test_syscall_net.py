"""net.http, against a real HTTP server on 127.0.0.1 started by the tests."""
import gzip
import json
import socket
import threading
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from floor import paths, store
from floor.boxes import open_plugin
from floor.dispatch import Dispatcher
from floor.policy import Chain
from floor.syscalls import net
from secondbrain import Denied, Failed
from test_boxes import plugin

BIG = 3 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status=200, body=b"", headers=None, length=True):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if length:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        path, query = url.path, urllib.parse.parse_qs(url.query)
        port = self.server.server_address[1]
        if path == "/text":
            self.reply(200, "hello wörld".encode(), {"Content-Type": "text/plain; charset=utf-8", "X-Thing": "1"})
        elif path == "/json":
            self.reply(200, b'{"a": [1, 2]}', {"Content-Type": "application/json"})
        elif path == "/empty":
            self.reply(204)
        elif path == "/missing":
            self.reply(404, b"no such page; try /text", {"Content-Type": "text/plain"})
        elif path == "/gzip":
            self.reply(200, gzip.compress(b"zipped text"), {"Content-Encoding": "gzip"})
        elif path == "/deflate":
            data = zlib.compress(b"deflated text")
            self.reply(200, data[2:-4] if "raw" in query else data, {"Content-Encoding": "deflate"})
        elif path == "/br":
            self.reply(200, b"\x8b\x05\x80brotli", {"Content-Encoding": "br"})
        elif path == "/bomb":
            self.reply(200, gzip.compress(b"\0" * 50_000_000), {"Content-Encoding": "gzip"})
        elif path == "/slow":
            time.sleep(1.5)
            self.reply(200, b"late")
        elif path == "/big":
            self.reply(200, b"x" * int(query["n"][0]), {"Content-Type": "application/octet-stream"},
                       length="nolength" not in query)
        elif path == "/query":
            self.reply(200, json.dumps(query).encode())
        elif path == "/headers":
            self.reply(200, json.dumps({k.lower(): v for k, v in self.headers.items()}).encode())
        elif path == "/hop":                                        # /hop?n=2 -> /hop?n=1 -> /big
            n = int(query["n"][0])
            self.reply(302, headers={"Location": f"/hop?n={n - 1}" if n > 1 else "/big?n=5"})
        elif path == "/loop":
            self.reply(302, headers={"Location": "/loop"})
        elif path == "/to-file":                                    # a redirect out of http(s)
            self.reply(302, headers={"Location": "file://127.0.0.1/etc/hostname"})
        elif path == "/echo-hop":                                   # a same-host hop that repeats the query
            self.reply(302, headers={"Location": f"/big?n=3&{url.query}"})
        elif path == "/elsewhere":                                  # same server, another host name
            self.reply(301, headers={"Location": f"http://localhost:{port}/text"})
        else:
            self.reply(500, b"unknown test path")

    def do_POST(self):
        if self.path == "/see-other":
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            return self.reply(303, headers={"Location": "/headers"})
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.reply(201, json.dumps({"method": self.command, "body": body,
                                    "type": self.headers.get("Content-Type")}).encode())

    do_PUT = do_POST


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass                                        # clients hanging up early is what several tests do


@pytest.fixture(scope="module")
def server():
    s = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture
def d():
    d = Dispatcher()
    d._check = lambda *a, **k: None          # these tests are about net, not the policy
    yield d
    for box in list(d.boxes.values()):
        box.stop()


@pytest.fixture
def http(d):
    return lambda url, **kw: d.dispatch(Chain("floor", ("tester",)), "net.http", [url], kw)


def failure(fn, *args, **kwargs) -> Failed:
    with pytest.raises(Failed) as err:
        fn(*args, **kwargs)
    return err.value


# --- answers ---------------------------------------------------------------------------------

def test_a_reply_is_status_body_headers(http, server):
    a = http(f"{server}/text")
    assert (a["status"], a["body"], a["truncated"]) == (200, "hello wörld", False)
    assert a["headers"]["x-thing"] == "1" and a["headers"]["content-type"].startswith("text/plain")


def test_an_error_status_is_an_answer_with_the_servers_explanation(http, server):
    a = http(f"{server}/missing")
    assert (a["status"], a["body"]) == (404, "no such page; try /text")


def test_parse_json(http, server):
    assert http(f"{server}/json", parse="json")["body"] == {"a": [1, 2]}
    assert http(f"{server}/empty", parse="json")["body"] is None
    err = failure(http, f"{server}/missing", parse="json")
    assert err.code == "bad_response" and "404" in str(err) and "no such page" in str(err)


def test_gzip_and_deflate_are_undone_other_encodings_leave_an_empty_body(http, server):
    assert http(f"{server}/gzip")["body"] == "zipped text"
    assert http(f"{server}/deflate")["body"] == "deflated text"
    assert http(f"{server}/deflate?raw=1")["body"] == "deflated text"
    a = http(f"{server}/br")
    assert a["body"] == "" and a["headers"]["content-encoding"] == "br"


def test_bodies_are_capped(http, server, monkeypatch):
    monkeypatch.setattr(net, "MAX_BODY", 1000)
    a = http(f"{server}/big?n=5000")
    assert a["truncated"] and a["body"] == "x" * 1000
    assert http(f"{server}/big?n=1000")["truncated"] is False
    a = http(f"{server}/bomb")                       # 50 MB of zeros in ~50 KB: cut at the cap, not inflated
    assert a["truncated"] and len(a["body"]) == 1000
    a = http(f"{server}/big?n=5000", max_bytes=10)
    assert a["truncated"] and a["body"] == "x" * 10


def test_params_are_encoded_with_repeated_keys(http, server):
    a = http(f"{server}/query?page=2", params={"q": "a b&c", "tag": ["x", "y"]}, parse="json")
    assert a["body"] == {"page": ["2"], "q": ["a b&c"], "tag": ["x", "y"]}
    assert http(f"{server}/query", params=[("k", "1"), ("k", "2")], parse="json")["body"] == {"k": ["1", "2"]}


def test_sending_a_body(http, server):
    a = http(f"{server}/echo", method="post", json={"n": 1}, parse="json")
    assert a["status"] == 201 and a["body"] == {"method": "POST", "body": '{"n": 1}', "type": "application/json"}
    a = http(f"{server}/echo", method="PUT", json=[1], headers={"content-type": "application/x-mine"}, parse="json")
    assert a["body"]["type"] == "application/x-mine"
    a = http(f"{server}/echo", method="POST", body="plain words", parse="json")
    assert a["body"]["body"] == "plain words"
    assert failure(http, f"{server}/echo", method="POST", body="x", json={}).code == "invalid_argument"


def test_redirects_are_answers(http, server):
    a = http(f"{server}/hop?n=1")
    assert a["status"] == 302 and a["headers"]["location"] == "/big?n=5"


def test_no_reply_is_a_retryable_failure(http, server, monkeypatch):
    monkeypatch.setattr(net, "TIMEOUT", 0.3)
    err = failure(http, f"{server}/slow")
    assert (err.code, err.retryable) == ("timeout", True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    err = failure(http, f"http://127.0.0.1:{closed}/")
    assert (err.code, err.retryable) == ("unreachable", True)


@pytest.mark.parametrize("url, kw", [
    ("file:///etc/passwd", {}), ("ftp://example.com/x", {}), ("example.com", {}), ("http:///nohost", {}),
    ("http://x.com", {"method": "GET /evil"}), ("http://x.com", {"parse": "xml"}),
    ("http://x.com", {"headers": ["a"]}), ("http://x.com", {"body": {"a": 1}}),
    ("http://x.com", {"params": 5}), ("http://x.com", {"max_bytes": 0}),
    ("http://x.com", {"to_file": "f", "parse": "json"}), ("http://x.com", {"to_file": "~"}),
])
def test_bad_arguments(http, url, kw):
    err = failure(http, url, **kw)
    assert (err.code, err.retryable) == ("invalid_argument", False), err


def test_host_of():
    assert net.host_of("https://API.Example.com:8443/x?y") == "api.example.com"
    assert net.host_of("https://example.com./x") == "example.com"
    assert net.host_of("https://<secret:a.secret_b>/x") != "b"
    assert net.host_of("not a url") == "" and net.host_of(None) == ""
    for sneaky in ("http://evil.com@good.com/", "http://%31%32%37.0.0.1/", "http://good.com%2eevil.com/",
                   "http://good.com\\@evil.com/", "http://gööd.com/", "http://a b.com/"):
        assert net.host_of(sneaky) == "", sneaky


def test_urls_that_could_connect_elsewhere_are_refused(http, server):
    port = server.rsplit(":", 1)[1]
    for url in (f"http://%31%32%37.0.0.1:{port}/text", f"http://x@127.0.0.1:{port}/text"):
        assert failure(http, url).code == "invalid_argument", url
    assert failure(http, f"{server}/headers", headers={"Host": "evil.example"}).code == "invalid_argument"
    assert failure(http, f"{server}/headers", headers={"content-length": "1"}).code == "invalid_argument"


def test_a_download_never_leaves_http(http, server, tmp_path):
    a = http(f"{server}/to-file", to_file="dl/host.txt")
    assert a["status"] == 302 and a["path"] == "" and not (paths.WORKSPACE.path / "dl" / "host.txt").exists()


# --- secrets ------------------------------------------------------------------------------------

def test_secret_handles_are_revealed_on_the_way_out(d, http, server):
    d.boxes["svc"] = SimpleNamespace(name="svc", key="bundled:svc", tree="bundled", report=None, provides=(),
                                     declared={"secret_k": {"default": ""}}, stop=lambda: None)   # what net's policy is told of it
    store.write("settings", {"svc.secret_k": "hunter2"})
    with pytest.raises(Denied) as err:                        # a stranger's request may not carry svc's secret
        http(f"{server}/headers", headers={"Authorization": "Bearer <secret:svc.secret_k>"})
    assert err.value.code == "never" and "belongs to 'svc'" in str(err.value)
    http = lambda url, **kw: d.dispatch(Chain("floor", ("svc",)), "net.http", [url], kw)   # svc's own request: fine
    a = http(f"{server}/headers", headers={"Authorization": "Bearer <secret:svc.secret_k>"}, parse="json")
    assert a["body"]["authorization"] == "Bearer hunter2"
    a = http(f"{server}/query?u=<secret:svc.secret_k>", params={"k": ["<secret:svc.secret_k>"]}, parse="json")
    assert a["body"] == {"u": ["hunter2"], "k": ["hunter2"]}
    a = http(f"{server}/echo", method="POST", json={"key": "<secret:svc.secret_k>"}, parse="json")
    assert a["body"]["body"] == '{"key": "hunter2"}'
    a = http(f"{server}/big?n=5&k=<secret:svc.secret_k>", to_file="dl/s.bin")
    assert "hunter2" not in a["final_url"]                       # what it hands back stays a handle
    err = failure(http, "http://<secret:svc.secret_k>/x")
    assert err.code == "invalid_argument" and "host" in str(err)
    assert failure(http, f"{server}/text", headers={"A": "<secret:svc.secret_nope>"}).code == "not_found"
    store.write("settings", {"svc.secret_k": "hunter2\r\nX-Injected: 1"})
    err = failure(http, f"{server}/headers", headers={"A": "<secret:svc.secret_k>"})
    assert err.code == "invalid_argument" and "hunter2" not in str(err)
    assert "control characters" in str(failure(http, f"{server}/a b"))
    store.write("settings", {"svc.secret_k": "s3cr3t"})
    err = failure(http, f"{server}/x y<secret:svc.secret_k>")               # a bad URL must not echo the secret
    assert err.code == "invalid_argument" and "s3cr3t" not in str(err)
    a = http(f"{server}/echo-hop?k=<secret:svc.secret_k>", to_file="dl/e.bin")
    assert a["bytes"] == 3 and "s3cr3t" not in a["final_url"] and "?" not in a["final_url"]


def test_a_secret_handle_works_only_for_its_owner_not_for_a_plugin_it_calls(d, server):
    d.boxes["svc"] = SimpleNamespace(declared={"secret_k": {"default": ""}}, stop=lambda: None)
    store.write("settings", {"svc.secret_k": "hunter2"})
    with pytest.raises(Denied) as err:                        # svc called tester; tester sends svc's handle
        d.dispatch(Chain("floor", ("svc", "tester")), "net.http", [f"{server}/headers"],
                   {"headers": {"Authorization": "Bearer <secret:svc.secret_k>"}})
    assert err.value.code == "never" and "belongs to 'svc'" in str(err.value)


# --- downloads ------------------------------------------------------------------------------------

def test_download_streams_to_a_file(http, server):
    a = http(f"{server}/big?n=70000", to_file="downloads/sub/file.bin")
    target = paths.WORKSPACE.path / "downloads" / "sub" / "file.bin"
    assert a == {"status": 200, "headers": a["headers"], "body": "", "truncated": False, "path": str(target),
                 "bytes": 70000, "content_type": "application/octet-stream", "final_url": f"{server}/big?n=70000"}
    assert target.read_bytes() == b"x" * 70000
    http(f"{server}/gzip", to_file=str(target))                    # decoded, and replacing the old file
    assert target.read_bytes() == b"zipped text"


def test_download_follows_same_host_redirects_only(http, server):
    a = http(f"{server}/hop?n=3", to_file="d/hop.bin")
    assert (a["status"], a["bytes"], a["final_url"]) == (200, 5, f"{server}/big?n=5")
    a = http(f"{server}/elsewhere", to_file="d/else.bin")
    assert (a["status"], a["path"]) == (301, "") and a["headers"]["location"].startswith("http://localhost:")
    assert not (paths.WORKSPACE.path / "d" / "else.bin").exists()
    assert failure(http, f"{server}/loop", to_file="d/loop.bin").code == "too_many_redirects"
    a = http(f"{server}/see-other", method="POST", body="x", headers={"X-Mine": "1"}, to_file="d/303.json")
    sent = json.loads((paths.WORKSPACE.path / "d" / "303.json").read_text())   # 303: GET the new place, no body
    assert "content-length" not in sent and "content-type" not in sent and sent["x-mine"] == "1"


def test_a_failed_download_answers_in_the_same_shape(http, server):
    a = http(f"{server}/missing", to_file="d/x.txt")
    assert (a["status"], a["path"], a["bytes"], a["body"]) == (404, "", 0, "no such page; try /text")
    assert not (paths.WORKSPACE.path / "d" / "x.txt").exists()


def test_download_ceiling(http, server):
    store.write("settings", {"floor.max_download_mb": 1})
    folder = paths.WORKSPACE.path / "d"
    folder.mkdir(parents=True)
    (folder / "keep.bin").write_bytes(b"old")
    for url in (f"{server}/big?n={BIG}", f"{server}/big?n={BIG}&nolength=1", f"{server}/bomb"):
        err = failure(http, url, to_file="d/keep.bin")
        assert (err.code, err.retryable) == ("too_large", False) and "max_download_mb" in str(err)
    assert [p.name for p in folder.iterdir()] == ["keep.bin"] and (folder / "keep.bin").read_bytes() == b"old"
    assert failure(http, f"{server}/big?n=101&nolength=1", to_file="d/a", max_bytes=100).code == "too_large"
    assert http(f"{server}/big?n=100", to_file="d/a", max_bytes=100)["bytes"] == 100
    assert failure(http, f"{server}/big?n={BIG}", to_file="d/a", max_bytes=10 * BIG).code == "too_large"


def test_unknown_encoding_is_not_saved(http, server):
    err = failure(http, f"{server}/br", to_file="d/br.bin")
    assert err.code == "unsupported" and "Accept-Encoding" in str(err)
    assert not (paths.WORKSPACE.path / "d" / "br.bin").exists()


# --- from a real plugin ------------------------------------------------------------------------------

FETCHER = '''
from secondbrain import Plugin, capability

class Fetcher(Plugin):
    name = "fetcher"

    @capability("fetcher")
    def get(self, sdk, url: str, **kw):
        return sdk.net.http(url, **kw)
'''


def test_from_a_plugin_in_a_process_box(d, server, monkeypatch):
    box = open_plugin(plugin("fetcher", FETCHER), d, where="process")
    assert box.call("fetcher.get", [f"{server}/json"], {"parse": "json"})["body"] == {"a": [1, 2]}
    a = box.call("fetcher.get", [f"{server}/big?n=12"], {"to_file": "from_box.bin"})
    assert a["bytes"] == 12 and (paths.WORKSPACE.path / "from_box.bin").read_bytes() == b"x" * 12
    monkeypatch.setattr(net, "TIMEOUT", 0.3)
    with pytest.raises(Failed) as err:
        box.call("fetcher.get", [f"{server}/slow"])
    assert (err.value.code, err.value.retryable) == ("timeout", True)
