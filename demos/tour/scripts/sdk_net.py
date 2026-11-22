"""SDK tour, scene 3: the network — sdk.net.http, against a small web server
the tour's driver runs on this machine ('site' is its address)."""


def tour(sdk, rows, site):
    got = sdk.net.http(site + "/hello.json", parse="json")
    row(rows, "net.http", "GET a page of JSON, decoded with parse=\"json\"", [200, {"hello": "world", "n": 3}],
        [got["status"], got["body"]])
    got = sdk.net.http(site + "/hello.json")
    row(rows, "net.http", "the same page without parse: the body is text", [200, "application/json", False],
        [got["status"], got["headers"]["content-type"], isinstance(got["body"], dict)])

    got = sdk.net.http(site + "/echo", method="POST", json={"name": "Ann", "n": 2}, params={"page": 2, "tag": ["a", "b"]},
                       headers={"X-Tour": "hello"}, parse="json")
    row(rows, "net.http", "POST some JSON, with a query and a header; the server echoes what it received",
        ["POST", "page=2&tag=a&tag=b", "hello", "application/json", {"name": "Ann", "n": 2}],
        [got["body"]["method"], got["body"]["query"], got["body"]["headers"].get("x-tour"),
         got["body"]["headers"].get("content-type"), got["body"]["json"]])
    got = sdk.net.http(site + "/echo", method="PUT", body="plain text", parse="json")
    row(rows, "net.http", "PUT a plain-text body", ["PUT", "plain text"], [got["body"]["method"], got["body"]["body"]])

    got = sdk.net.http(site + "/missing")
    row(rows, "net.http", "asked for a page that is not there: a 404 is an answer, not an error", 404, got["status"])
    got = sdk.net.http(site + "/old-address")
    row(rows, "net.http", "a page that has moved: the redirect comes back as an answer", [302, "/hello.json"],
        [got["status"], got["headers"].get("location")])
    got = sdk.net.http(site + "/big.bin", max_bytes=1000)
    row(rows, "net.http", "asked for at most 1,000 bytes of a 50,000-byte page", [1000, True],
        [len(got["body"]), got["truncated"]])

    # --- a download goes straight into a file ---
    got = sdk.net.http(site + "/big.bin", to_file="tour_downloads/big.bin")
    row(rows, "net.http", "downloaded the 50,000-byte page into a file with to_file", [200, 50000, 50000],
        [got["status"], got["bytes"], sdk.fs.stat("tour_downloads/big.bin")["size"]])
    got = sdk.net.http(site + "/missing", to_file="tour_downloads/missing.bin")
    row(rows, "net.http", "a download of a page that is not there leaves no file behind", [404, False],
        [got["status"], sdk.fs.exists("tour_downloads/missing.bin")])

    # --- what is not a request, and what gets no reply ---
    row(rows, "net.http", "a URL that is not http(s): file:///etc/passwd", "invalid_argument",
        code_of(sdk, lambda: sdk.net.http("file:///etc/passwd")))
    row(rows, "net.http", "asked for JSON from a page that is not JSON", "bad_response",
        code_of(sdk, lambda: sdk.net.http(site + "/big.bin", parse="json", max_bytes=100)))
    row(rows, "net.http", "a server that is not there (nothing listens on port 9)", "unreachable",
        code_of(sdk, lambda: sdk.net.http("http://127.0.0.1:9/")))

    # --- a credential the script never sees ---
    # /login answers 200 only to the right token. The token is tour_vault's secret
    # setting: tour_vault sends a stand-in, and the floor swaps in the real value.
    row(rows, "net.http", "signed in without a token", 401, sdk.net.http(site + "/login", method="POST")["status"])
    stand_in = sdk.config.read("tour_vault.secret_token")
    row(rows, "net.http", "tour_vault signed in with its secret: it sent a stand-in, and the server received the real token", 200, sdk.tour_vault.sign_in(site + "/login"))
    row(rows, "net.http", "this script tried to send tour_vault's stand-in itself", "never",
        code_of(sdk, lambda: sdk.net.http(site + "/login", method="POST", headers={"Authorization": "Bearer " + stand_in})))


# --- the same few lines in every tour script (a script is one file; it cannot import a neighbour) ---

def main(sdk, **given):
    rows = []
    try:
        tour(sdk, rows, **given)
    except Exception as e:       # anything unexpected becomes a failed row; the rows so far are kept
        rows.append(["(the script)", "ran to its end", "no error", f"{type(e).__name__}: {e}", False])
    return rows


def row(rows, method, did, expected, actual, ok=None):
    """Note one check. Normally it holds when actual == expected; for answers that
    can't be known beforehand (a fresh path, a process id) 'expected' says in
    words what must hold and 'ok' whether it did."""
    rows.append([method, did, expected, actual, expected == actual if ok is None else bool(ok)])


def code_of(sdk, call):
    """Make a call that should be refused or fail; return the code it raised ("" if it went through)."""
    try:
        call()
    except sdk.Failed as e:
        return e.code
    return ""
