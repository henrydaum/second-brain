"""Push: notices that reach the person's phone and computer as system notifications, even with the web app closed.

The person turns it on once per device, in the web app (Home's Notifications row: Turn on): the shell's
push.js asks the browser's permission, subscribes it with this plugin's key (key) and hands the subscription here
(subscribe), and a first notification says it works. From then on, a notice marked "push": true reaches every
device subscribed: any notice, from any plugin (conversations.notify, which hands it to every front end's show,
this plugin's among them); or send(), called directly. A tap on one opens its "url" in the web app. Today only a
schedule's runs mark theirs (the subagents plugin); the rest stay in the web app's Notifications list.

A question waiting for the person (an approval, or a plugin's question) reaches the devices too, once it has gone
unanswered for the setting remind_after's minutes: someone at the web app answers it before then, since it blocks
the screen, so a notification means nobody was there. This plugin hears each question as a member of the kernel's
kind "dialog" (as the front ends that draw them do), but never answers one: once it has told the devices, it steps
aside (raises), and the web app, which keeps the question until a browser comes back to answer it, takes the answer.

Where to look when an iOS or Chrome update breaks it (docs/HTTP.md, "Push", says how to check a device):
  - message() below: the JSON sent. It is Declarative Web Push's shape (Safari 18.4 and later shows it by itself,
    without the service worker), which the service worker also reads on the other browsers.
  - the http shell's web/shell/push.js: permission, subscribing, and checking the subscription each time the app
    opens (iOS drops them without a word: after an update, a reinstall, long disuse).
  - the http shell's web/shell/push-sw.js: the service worker's side, showing what arrives and opening it when tapped.
  - SUBJECT: the contact the push services are given; Apple refuses one that is not a mailto: or https: address
    ("BadJwtToken").
webpush.py is the cryptography, of standards that do not change.

Sending reaches the push services over the internet (Apple's *.push.apple.com, Google's fcm.googleapis.com):
net.http, so the person is asked once per service. A schedule's run is in lockdown, where a question is refused:
the first notification on subscribing asks, from the person's own tap, and "Always" covers the runs from then on.
A service that answers 404 or 410 has dropped that subscription, and so does this plugin.

Kept in its storage folder: keys.json (the signing key: a new one would void every subscription) and devices.json
(the subscriptions, each with the device's name, its web app's address and how the last send went).
"""

import json
import time
from threading import Event, Lock
from urllib.parse import urlsplit

from kernel import Plugin, capability

from . import webpush

SUBJECT = "mailto:second-brain@example.com"     # a contact for the push services; generic, never the person's own
TTL = 24 * 3600                                 # seconds a push service keeps a message for a device that is off
TOKEN_LIFE = 12 * 3600                          # a signed token's life; Apple refuses more than a day
TOKEN_REUSE = 6 * 3600                          # how long one is reused (Apple asks for no new one within the hour)
TITLE = 120                                     # characters of a title sent
BODY = 1000                                     # characters of a body sent (a message may be 4 KB in all)
GONE = (404, 410)                               # the push service no longer has that subscription


class Push(Plugin):
    name = "push"
    description = "Notifications on the person's phone and computer (Web Push), for notices marked to push."
    requires = ["conversations"]
    storage = True
    settings = {
        "remind_after": {"type": "integer", "minimum": 0, "default": 2, "title": "Tell me about a waiting question after",
                         "description": "Minutes a question (an approval, or something the agent asks) waits unanswered "
                                        "before your devices are notified. 0: at once."},
    }

    def on_load(self, sdk):
        self._lock = Lock()
        self._tokens = {}                        # push service origin -> (Authorization header, made at)
        self._asked = {}                         # dialog id -> Event, set once it is answered (or withdrawn)
        folder = sdk.paths.get("storage")
        self._keys, self._devices = f"{folder}/keys.json", f"{folder}/devices.json"
        try:
            self._private = int.from_bytes(webpush.unb64(json.loads(sdk.fs.read(self._keys))["private"]), "big")
        except (sdk.Failed, ValueError, KeyError, TypeError):
            self._private = webpush.new_private()
            sdk.fs.write(self._keys, json.dumps({"private": webpush.b64(self._private.to_bytes(32, "big"))}))

    # --- for any plugin ---------------------------------------------------------------------------------

    @capability("push", label="send a notification to the person's devices")
    def send(self, sdk, title: str, body: str = "", url: str = "/") -> list:
        """Send a notification to every device the person turned them on for. Keep them for what the person
        would want to hear about with the app closed.

        Args:
            title: What it is about, in a few words.
            body: More, in a sentence or two; "" for none.
            url: What a tap opens: a page of the web app ("/chat?c=..."), or an https:// address.

        Returns:
            [{device, ok, status, text}]: how each send went ([] with no device subscribed).
        """
        return self._deliver(sdk, title, body, url)

    @capability("push", kind="frontend")
    def show(self, sdk, event: dict) -> None:
        """A notice for the person: one marked "push": true goes to the devices too (title, text, url), sent on a
        thread of its own so that whoever raised the notice does not wait for the internet."""
        if not isinstance(event, dict) or not event.get("push"):
            return
        title = str(event.get("title") or event.get("text") or "Second Brain")
        body = str(event.get("text") or "") if event.get("title") else ""
        sdk.threading.start("_deliver", {"title": title, "body": body, "url": str(event.get("url") or "/")})

    @capability("push", kind="dialog")
    def remind(self, sdk, dialog: dict) -> None:
        """A question for the person: if nobody has answered it after remind_after minutes, tell the devices (a tap
        opens the web app, where it waits). Never an answer: it raises once done, so the front ends answer."""
        if dialog.get("kind") == "cancel":                # answered elsewhere, or withdrawn
            with self._lock:
                asked = self._asked.pop(dialog.get("id"), None)
            if asked:
                asked.set()
            return None
        asked = Event()
        with self._lock:
            self._asked[dialog["id"]] = asked
            devices = self._read(sdk)
        try:
            if devices and not asked.wait(max(0, int(self.settings["remind_after"])) * 60):
                said = [str(dialog.get("title") or "").strip(), (str(dialog.get("body") or "").splitlines() or [""])[0].strip()]
                sdk.threading.start("_deliver", {                 # the request's first line: not who started it
                    "title": "Second Brain needs your OK" if dialog.get("kind") == "approval" else "Second Brain has a question",
                    "body": ": ".join(s for s in said if s), "url": "/"})
        finally:
            with self._lock:
                self._asked.pop(dialog["id"], None)
        raise sdk.Failed("push only tells the person about a question; the web app or the terminal takes the answer",
                         "unavailable")

    # --- for the web app (the shell's push.js and this plugin's page) ------------------------------------

    @capability("push", kind="page")
    def key(self, sdk) -> dict:
        """{key}: the public key a browser subscribes with (its applicationServerKey), base64url."""
        return {"key": webpush.b64(webpush.public(self._private))}

    @capability("push", kind="page")
    def subscribe(self, sdk, subscription: dict, device: str = "", origin: str = "") -> dict:
        """Keep a browser's subscription (the PushSubscription's JSON). A new one is sent a first notification: the
        one that asks to reach its push service, from the person's own tap. One already kept is updated quietly
        (the web app hands it over at every start, in case the server lost it).

        Args:
            subscription: {endpoint, keys: {p256dh, auth}}.
            device: The device's name, for the person ("Safari on iPhone").
            origin: The web app's address on that device (https://...), which a tap opens pages under.

        Returns:
            How the first notification went: {device, ok, status, text}; text "kept" for one already kept.
        """
        sub = subscription if isinstance(subscription, dict) else {}
        keys = sub.get("keys") if isinstance(sub.get("keys"), dict) else {}
        endpoint = str(sub.get("endpoint") or "")
        if urlsplit(endpoint).scheme != "https":
            raise sdk.Failed("a subscription's endpoint is an https:// address", "invalid_argument")
        try:
            webpush.point(webpush.unb64(keys.get("p256dh")))
            if len(webpush.unb64(keys.get("auth"))) != 16:
                raise ValueError("auth is 16 bytes")
        except (ValueError, TypeError) as exc:
            raise sdk.Failed(f"the subscription's keys are not usable: {exc}", "invalid_argument") from None
        entry = {"endpoint": endpoint, "p256dh": keys["p256dh"], "auth": keys["auth"],
                 "device": " ".join(str(device or "").split())[:80] or "a browser",
                 "origin": str(origin or "").rstrip("/"), "added": time.time(), "last": None}
        with self._lock:
            devices = self._read(sdk)
            was = next((d for d in devices if d["endpoint"] == endpoint), None)
            if was:
                entry.update(added=was["added"], last=was.get("last"))
            self._write(sdk, [d for d in devices if d["endpoint"] != endpoint] + [entry])
        if was and (was["p256dh"], was["auth"]) == (entry["p256dh"], entry["auth"]):
            return {"device": entry["device"], "ok": True, "status": 0, "text": "kept"}
        [result] = self._deliver(sdk, "Notifications are on",
                                 f"Second Brain will tell {entry['device']} here when a scheduled task reports "
                                 "or a question waits for you.",
                                 "/", only=endpoint) or [{"device": entry["device"], "ok": False, "status": 0,
                                                          "text": "the subscription was not kept"}]
        return result

    @capability("push", kind="page")
    def unsubscribe(self, sdk, endpoint: str) -> bool:
        """Forget a device's subscription (the browser's own unsubscribe is push.js's). True if it was kept."""
        with self._lock:
            devices = self._read(sdk)
            kept = [d for d in devices if d["endpoint"] != endpoint]
            self._write(sdk, kept)
        return len(kept) < len(devices)

    @capability("push", kind="page")
    def test(self, sdk, endpoint: str = "") -> list:
        """Send a test notification to one device (its endpoint), or to every one ("").

        Returns:
            [{device, ok, status, text}], one per device sent to.
        """
        return self._deliver(sdk, "A test from Second Brain", "Notifications reach this device.", "/",
                             only=str(endpoint or ""))

    @capability("push", kind="page")
    def devices(self, sdk) -> list:
        """The devices subscribed: [{endpoint, device, service, origin, added, last}]; service is the push service's
        host, last how the last send went ({at, ok, status, text}, or None before the first)."""
        return [{"endpoint": d["endpoint"], "device": d["device"], "service": urlsplit(d["endpoint"]).hostname or "",
                 "origin": d["origin"], "added": d["added"], "last": d.get("last")} for d in self._read(sdk)]

    # --- inside -------------------------------------------------------------------------------------------

    @staticmethod
    def message(title, body, navigate):
        """What a device is sent (the JSON, before encryption): Declarative Web Push's shape. Safari 18.4 and later
        shows it as it is, the service worker or not; on the others, push-sw.js reads the same fields."""
        note = {"title": " ".join(str(title).split())[:TITLE] or "Second Brain", "navigate": navigate, "silent": False}
        if body:
            note["body"] = str(body)[:BODY]
        return {"web_push": 8030, "notification": note}

    def _deliver(self, sdk, title, body, url, only=""):
        """Send one notification to the devices (one, with only=its endpoint); drop those the service no longer
        has. [{device, ok, status, text}]."""
        with self._lock:
            devices = [d for d in self._read(sdk) if not only or d["endpoint"] == only]
        results, gone = [], set()
        for d in devices:
            result = self._send_one(sdk, d, title, body, url)
            results.append({"device": d["device"], **result})
            if result["status"] in GONE:
                gone.add(d["endpoint"])
        if results:
            with self._lock:
                now, by = time.time(), {d["endpoint"]: r for d, r in zip(devices, results)}
                kept = []
                for d in self._read(sdk):
                    if d["endpoint"] in gone:
                        continue
                    if d["endpoint"] in by:
                        r = by[d["endpoint"]]
                        d["last"] = {"at": now, "ok": r["ok"], "status": r["status"], "text": r["text"]}
                    kept.append(d)
                self._write(sdk, kept)
        for r, d in zip(results, devices):
            if not r["ok"]:
                sdk.log.warning(f"push: {d['device']}: {r['text']}")
        return results

    def _send_one(self, sdk, device, title, body, url):
        """{ok, status, text}: one device's send, as the push service answered."""
        navigate = url if urlsplit(url).scheme in ("http", "https") else device["origin"] + "/" + url.lstrip("/")
        payload = json.dumps(self.message(title, body, navigate), separators=(",", ":")).encode()
        endpoint = device["endpoint"]
        try:
            data = webpush.encrypt(payload, webpush.unb64(device["p256dh"]), webpush.unb64(device["auth"]))
            answer = sdk.net.http(endpoint, method="POST", body=data, timeout=20, headers={
                "TTL": str(TTL), "Urgency": "normal", "Content-Encoding": "aes128gcm",
                "Content-Type": "application/octet-stream", "Authorization": self._token(endpoint)})
        except sdk.Denied as exc:
            return {"ok": False, "status": 0, "text": f"refused: {exc} (send a test from the device, and answer "
                                                      f"Always, so that runs nobody watches may send)"}
        except (sdk.Failed, ValueError) as exc:
            return {"ok": False, "status": 0, "text": str(exc)}
        status = answer["status"]
        if 200 <= status < 300:
            return {"ok": True, "status": status, "text": "sent"}
        why = str(answer.get("body") or "").strip()
        try:
            why = json.loads(why).get("reason") or why                       # Apple answers {"reason": "..."}
        except (ValueError, AttributeError):
            pass
        if status in GONE:
            why = "the push service no longer has this subscription: turn notifications on there again"
        return {"ok": False, "status": status, "text": f"HTTP {status}" + (f": {why[:300]}" if why else "")}

    def _token(self, endpoint):
        """The Authorization header for a push service, signed afresh every TOKEN_REUSE seconds."""
        split = urlsplit(endpoint)
        origin, now = f"{split.scheme}://{split.netloc}", time.time()
        with self._lock:
            held = self._tokens.get(origin)
            if not held or now - held[1] > TOKEN_REUSE:
                held = self._tokens[origin] = (webpush.vapid(endpoint, self._private, SUBJECT, now, TOKEN_LIFE), now)
            return held[0]

    def _read(self, sdk):
        try:
            devices = json.loads(sdk.fs.read(self._devices))
        except (sdk.Failed, ValueError):
            return []
        return [d for d in devices if isinstance(d, dict) and d.get("endpoint")] if isinstance(devices, list) else []

    def _write(self, sdk, devices):
        sdk.fs.write(self._devices, json.dumps(devices, indent=1))
