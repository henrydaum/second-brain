"""The bundled typesafe_compat backend: every server that speaks TypeSafe's System One API.

A member of the kind `decision_backend` (the decision plugin defines it; its answer), and of `model_backend`
for decision models (its servers, models and keys, the models plugin's kind). A decision model reads a
state (a JSON object, or text) and answers typed questions about it with probabilities; TypeSafe's Jev
answers at api.typesafe.ai, and Kev (github.com/jaredpalmer/kev) serves the same API from a computer of
your own with `python -m kev.serve`. Which server a request goes to is its "provider", a preset below,
and, when given, its "base_url". The API key is a secret setting per provider, sent as a bearer token.

The API: POST {base}/v1/systemone with {model, state, questions}; the answer is {model, answers, usage}.
GET {base}/v1/models lists the models.
"""

import time
from threading import Lock

from kernel import Plugin, capability, policy

CACHE_SECONDS = 3600                           # how long a models() listing is kept
WAIT = 8                                       # seconds to wait for an answer (one takes about 0.1): under the 10 that
                                               # auto_approve gives a judge, so the judge hears that none came
PRESETS = {
    "typesafe": {"label": "TypeSafe", "base_url": "https://api.typesafe.ai", "key_setting": "secret_typesafe_key",
                 "needs_key": True},
    "kev": {"label": "Kev (a server on this computer)", "base_url": "http://127.0.0.1:8008", "key_setting": "secret_kev_key",
            "needs_key": False},
    "custom": {"label": "Custom server", "base_url": "", "key_setting": "secret_custom_key", "needs_key": False},
}


class TypesafeCompat(Plugin):
    name = "typesafe_compat"
    description = "Talks to decision models over TypeSafe's API: TypeSafe's Jev, or Kev on a server of your own."
    settings = {
        "secret_typesafe_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for TypeSafe."},
        "secret_kev_key": {"type": "string", "writeOnly": True, "default": "",
                           "description": "The key a Kev server was started with (KEV_API_KEY), if it was; optional."},
        "secret_custom_key": {"type": "string", "writeOnly": True, "default": "", "description": "The key for the custom server (optional)."},
    }

    def on_load(self, sdk):
        self.lock = Lock()
        self.cache = {"at": 0.0, "rows": []}

    # --- helpers -----------------------------------------------------------------------------

    def _preset(self, sdk, provider):
        name = provider or "typesafe"
        if name not in PRESETS:
            raise sdk.Failed(f"no provider preset {name!r}; the presets are: {', '.join(PRESETS)}", "bad_request")
        return name, PRESETS[name]

    def _base_url(self, sdk, preset, override=""):
        url = override or preset["base_url"]
        if not url:
            raise sdk.Failed("the custom server needs an address: the profile's base_url", "bad_request")
        return url.rstrip("/")

    def _has_key(self, sdk, preset):
        return bool(sdk.config.read(preset["key_setting"]))     # an unset secret reads as empty

    def _headers(self, sdk, preset):
        headers = {"Content-Type": "application/json"}
        if self._has_key(sdk, preset):
            headers["Authorization"] = f"Bearer {sdk.config.read(preset['key_setting'])}"
        return headers

    def _to_list(self, sdk, servers):
        """(name, preset, base_url) for each server models() asks: each of the servers the router names (its
        profiles', at their addresses), and TypeSafe's own when its key is set and none is it; a local server
        no profile uses is never probed."""
        out, seen = [], set()
        for p in servers if isinstance(servers, list) else []:
            if not isinstance(p, dict) or (p.get("provider") or "typesafe") not in PRESETS:
                continue
            key = (p.get("provider") or "typesafe", str(p.get("base_url") or ""))
            if key not in seen and (key[1] or PRESETS[key[0]]["base_url"]):
                seen.add(key)
                out.append((key[0], PRESETS[key[0]], key[1]))
        if self._has_key(sdk, PRESETS["typesafe"]) and not any(k[0] == "typesafe" for k in seen):
            out.append(("typesafe", PRESETS["typesafe"], ""))
        return out

    # --- the backend -------------------------------------------------------------------------

    @capability("typesafe_compat", kind="decision_backend", display_name="TypeSafe-compatible",
                label="ask a decision model")
    def answer(self, sdk, request: dict) -> dict:
        """Send one request to a server that speaks TypeSafe's System One API.

        Args:
            request: {"model", "state", "questions", "provider", "base_url"} as the decision router sends it;
                provider is a preset name ("" means typesafe).

        Returns:
            {"answers", "usage", "model"} as the server gave them.
        """
        if not isinstance(request, dict) or not isinstance(request.get("questions"), dict):
            raise sdk.Failed("request must be {model, state, questions}", "bad_request")
        name, preset = self._preset(sdk, request.get("provider") or "")
        if preset["needs_key"] and not self._has_key(sdk, preset):
            raise sdk.Failed(f"no API key for {preset['label']}: set it on the Decision models page "
                             "(/models?kind=decision)", "auth")
        url = self._base_url(sdk, preset, request.get("base_url") or "") + "/v1/systemone"
        body = {"model": str(request.get("model") or ""), "state": request.get("state"), "questions": request["questions"]}
        for attempt in (1, 2):
            try:
                got = sdk.net.http(url, method="POST", headers=self._headers(sdk, preset), json=body, parse="json",
                                   timeout=WAIT)
            except sdk.Failed as exc:
                if exc.code in ("timeout", "unreachable"):
                    raise sdk.Failed(f"{preset['label']} did not answer ({exc})", exc.code, retryable=True) from None
                raise
            status = got.get("status", 0)
            if status in (429, 529) and attempt == 1:                # busy: once more, after the wait it asks for
                time.sleep(min(_seconds((got.get("headers") or {}).get("retry-after")), 2.0))
                continue
            break
        reply = got.get("body")
        if status == 200 and isinstance(reply, dict) and isinstance(reply.get("answers"), dict):
            return {"answers": reply["answers"], "usage": reply.get("usage") or {}, "model": str(reply.get("model") or body["model"])}
        said = _detail(reply) or f"HTTP {status}"
        code = {401: "auth", 403: "auth", 429: "rate_limited", 529: "rate_limited"}.get(
            status, "bad_request" if status in (400, 404, 413, 415, 422) else "unavailable")
        raise sdk.Failed(f"{preset['label']} answered {status}: {said}", code, retryable=code in ("rate_limited", "unavailable"))

    @capability("typesafe_compat", kind="model_backend", model_kind="decision", label="list decision models")
    def models(self, sdk, servers) -> list:
        """The models of TypeSafe (when its key is set) and of the local servers a profile uses, from each one's
        GET /v1/models, asked when called and kept for an hour; a server that fails is skipped with a note.

        Args:
            servers: [{"provider", "base_url"}] the decision plugin's profiles of this backend use.

        Returns:
            [{"id", "provider", "label"}].
        """
        with self.lock:
            asked = self._to_list(sdk, servers)
            if self.cache["rows"] and self.cache.get("asked") == asked and time.time() - self.cache["at"] < CACHE_SECONDS:
                return [dict(r) for r in self.cache["rows"]]
        rows = []
        for name, preset, base in asked:
            try:
                answer = sdk.net.http(self._base_url(sdk, preset, base) + "/v1/models", headers=self._headers(sdk, preset),
                                      parse="json", timeout=WAIT)
            except sdk.Failed as exc:
                sdk.log.info(f"typesafe_compat: skipped {preset['label']} in the model list ({exc})")
                continue
            listing = answer.get("body")
            if answer.get("status") != 200 or not isinstance(listing, dict):
                sdk.log.info(f"typesafe_compat: skipped {preset['label']} in the model list (HTTP {answer.get('status')})")
                continue
            for row in listing.get("data") or listing.get("models") or []:
                rid = row.get("id") if isinstance(row, dict) else row
                if isinstance(rid, str) and rid:
                    rows.append({"id": rid, "provider": name, "label": preset["label"]})
        with self.lock:
            self.cache = {"at": time.time(), "rows": rows, "asked": asked}
        return [dict(r) for r in rows]

    # --- the keys (this plugin's own secret settings) ----------------------------------------------

    @capability("typesafe_compat", kind="model_backend", model_kind="decision", label="list the decision model servers")
    def providers(self, sdk) -> list:
        """The server presets this backend knows, and whether each one's key is set.

        Returns:
            [{"provider", "label", "base_url", "needs_key": bool, "takes_key": True, "key": bool}]: each takes a key
            (Kev's and a custom server's are optional); "key" says whether one is stored, never what it is.
        """
        return [{"provider": name, "label": p["label"], "base_url": p["base_url"], "needs_key": p["needs_key"],
                 "takes_key": True, "key": self._has_key(sdk, p)} for name, p in PRESETS.items()]

    @capability("typesafe_compat", kind="model_backend", model_kind="decision", label="change a decision model API key")
    def set_key(self, sdk, provider: str, key: str) -> bool:
        """Store the key for a server preset (its secret setting).

        Args:
            provider: typesafe, kev or custom.
            key: The key: printable ASCII without spaces; spaces around it are dropped.

        Returns:
            True once it is stored.
        """
        if not isinstance(provider, str) or provider not in PRESETS:
            raise sdk.Failed(f"no provider {provider!r}; these take a key: {', '.join(PRESETS)}", "invalid_argument")
        if not isinstance(key, str) or not key.strip():
            raise sdk.Failed("that key was not stored: it is empty", "invalid_argument")
        if any(not (32 < ord(ch) < 127) for ch in key.strip()):
            raise sdk.Failed("that key was not stored: it has a space or a character that is not plain ASCII "
                             "(a pasted quote or line break?)", "invalid_argument")
        sdk.config.write(PRESETS[provider]["key_setting"], key.strip())
        with self.lock:
            self.cache = {"at": 0.0, "rows": []}          # the next listing asks again, with the new key
        return True

    @policy("typesafe_compat.set_key")
    def set_key_policy(self, sdk, request):
        """Free when the person types it on the Models page (models.key, from a page of http's); anything else asks,
        so nothing swaps keys unseen. Judged by the chain, which no caller can set, not by tags, which any can."""
        caller = request.get("caller") or {}
        if caller.get("tree") == "bundled" and caller.get("chain") == "user → http → models" \
                and not (request.get("context") or {}).get("agent_browser"):
            return None
        provider = str((request.get("args") or {}).get("provider") or "")
        label = PRESETS.get(provider, {}).get("label") or provider
        return sdk.ask(f"Change the key for {label}", "a new key replaces the one stored", always=False)

    @capability("typesafe_compat", kind="auto_policy", covers=["typesafe_compat.set_key"])
    def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
        """In the auto approval mode, a key stored by anyone but the person at their front end: let through when
        the person gave this key in the conversation, else asked. A key is never shown to a model."""
        key = str((question.get("args") or {}).get("key") or "").strip()
        said = [s for s in situation.get("person_said") or [] if not s.startswith("(")]   # not the agent's or a schedule's
        if len(key) >= 8 and any(key in s for s in said):                                 # 8: a key, not a word
            return {"answer": "allow", "why": "you gave this key in the conversation"}
        return {"answer": "ask", "why": "this key is not one you gave in the conversation"}


def _seconds(value):
    """A retry-after header as seconds (0 when it is missing or a date)."""
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _detail(reply):
    """What an error reply says, in one line: TypeSafe's {"detail": str | {...} | [{msg, loc}]}."""
    if not isinstance(reply, dict):
        return str(reply or "")[:300]
    detail = reply.get("detail", reply.get("error", ""))
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(str(x) for x in d.get('loc') or [])}: {d.get('msg')}" for d in detail
                         if isinstance(d, dict))[:300]
    return str(detail)[:300]
