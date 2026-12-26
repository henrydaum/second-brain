"""The bundled anthropic backend: Claude models through the Messages API.

A member of the kind `llm_backend` (its chat), and of `model_backend` for language models (its provider,
models and key). The API key is the secret setting
secret_api_key, sent in the x-api-key header. The system prompt
and the end of the conversation are marked for prompt caching, so a
conversation that grows step by step is mostly read from the cache.
"""

import time
from threading import Lock

from kernel import Plugin, capability, policy

from .wire import UNBOUND, Reader, StreamError, build_body, classify, drop_unbound, error_text

VERSION = "2023-06-01"
CACHE_SECONDS = 3600                           # how long a models() listing is kept
CONTEXT = 200000                               # a model the listing gives no window for (current ones say 1M)


class Anthropic(Plugin):
    name = "anthropic"
    description = "Talks to Anthropic's Claude models through the Messages API."
    settings = {
        "secret_api_key": {"type": "string", "writeOnly": True, "default": "", "description": "Your Anthropic API key."},
        "base_url": {"type": "string", "default": "https://api.anthropic.com", "description": "Where the Anthropic API lives."},
        "max_output_tokens": {"type": "integer", "default": 64000, "description": "max_tokens for a reply when the profile sets none (thinking counts in it)."},
        "timeout": {"type": "integer", "default": 120, "description": "Seconds to wait for a reply to start, and between streamed lines."},
    }

    def on_load(self, sdk):
        self.lock = Lock()
        self.cache = {"at": 0.0, "rows": []}
        self.unbound = set()      # models that refused earlier thinking: asked to drop what no longer fits, until a restart

    def _base(self, sdk, override=""):
        return (override or sdk.config.read("base_url") or "https://api.anthropic.com").rstrip("/")

    def _headers(self, sdk):
        key = sdk.config.read("secret_api_key")             # empty when no key is set
        if not key:
            raise sdk.Failed("no Anthropic API key: set anthropic.secret_api_key", "auth")
        return {"x-api-key": key, "anthropic-version": VERSION,
                "content-type": "application/json"}

    def _number(self, sdk, key, fallback):
        v = sdk.config.read(key)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else fallback

    @capability("anthropic", kind="llm_backend", display_name="Anthropic", label="ask a Claude model")
    def chat(self, sdk, request: dict):
        """Send one chat request to the Messages API; a stream of events.

        Args:
            request: {"model", "messages", "tools", "params", "provider", "base_url"} as the
                llm router sends it; messages are OpenAI-style and converted here.

        Returns:
            A stream of {"type": "text"|"reasoning"|"tool_call"|"done", ...} events.
        """
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise sdk.Failed("request must be {model, messages, tools, params}", "bad_request")
        url = self._base(sdk, request.get("base_url") or "") + "/v1/messages"
        body = build_body(request, int(self._number(sdk, "max_output_tokens", 64000)))
        headers = self._headers(sdk)
        model = str(request.get("model") or "")
        if model in self.unbound:
            drop_unbound(body, headers)
        while True:
            reader = Reader(model)
            status, rest, retry_after = 0, [], ""
            try:
                for item in sdk.net.http(url, method="POST", headers=headers, json=body,
                                         stream=True, timeout=self._number(sdk, "timeout", 120)):
                    if isinstance(item, dict):
                        status = item.get("status", 0)
                        retry_after = (item.get("headers") or {}).get("retry-after", "")
                    elif status != 200:
                        rest.append(item)
                    else:
                        yield from reader.line(item)
            except StreamError as exc:
                code, retry, msg = exc.args
                raise sdk.Failed(f"Anthropic: {msg}", code, retryable=retry) from None
            except sdk.Failed as exc:
                if exc.code in ("timeout", "unreachable"):
                    raise sdk.Failed(f"Anthropic did not answer ({exc})", exc.code, retryable=True) from None
                raise
            if status == 200:
                break
            msg = error_text(rest) or f"HTTP {status}"
            if status == 400 and UNBOUND in msg and "anthropic-beta" not in headers:     # nothing was said yet: ask again
                self.unbound.add(model)
                drop_unbound(body, headers)
                continue
            code, retry = classify(status, msg)
            if code == "rate_limited" and retry_after:
                msg += f" (try again in {retry_after} s)"
            raise sdk.Failed(f"Anthropic answered {status}: {msg}", code, retryable=retry)
        try:
            yield from reader.finish()
        except StreamError as exc:
            code, retry, msg = exc.args
            raise sdk.Failed(f"Anthropic: {msg}", code, retryable=retry) from None

    @capability("anthropic", kind="model_backend", model_kind="llm", label="list Claude models")
    def models(self, sdk, servers) -> list:
        """The Claude models the key can use, from GET /v1/models (every page), kept for an hour. servers (the
        profiles' [{provider, base_url}]) is not needed: there is one server.

        Returns:
            [{"id", "context", "provider": "anthropic", "label": display name}]; [] when no key is set.
        """
        if not sdk.config.read("secret_api_key"):
            return []
        with self.lock:
            if self.cache["rows"] and time.time() - self.cache["at"] < CACHE_SECONDS:
                return [dict(r) for r in self.cache["rows"]]
        rows, after = [], ""
        for _ in range(20):                                  # at most 20 pages
            params = {"limit": 100}
            if after:
                params["after_id"] = after
            answer = sdk.net.http(self._base(sdk) + "/v1/models", headers=self._headers(sdk),
                                  params=params, parse="json", timeout=10)
            page = answer.get("body")
            if answer.get("status") != 200 or not isinstance(page, dict):
                msg = error_text([page]) if isinstance(page, str) else f"HTTP {answer.get('status')}"
                code, retry = classify(answer.get("status", 500), msg)
                raise sdk.Failed(f"Anthropic's model list: {msg}", code, retryable=retry)
            for row in page.get("data") or []:
                if isinstance(row, dict) and row.get("id"):
                    ctx = row.get("max_input_tokens") if isinstance(row.get("max_input_tokens"), int) else CONTEXT
                    rows.append({"id": str(row["id"]), "context": ctx, "provider": "anthropic",
                                 "label": str(row.get("display_name") or row["id"])})
            after = page.get("last_id") or ""
            if not page.get("has_more") or not after:
                break
        with self.lock:
            self.cache = {"at": time.time(), "rows": rows}
        return [dict(r) for r in rows]


    # --- the key (this plugin's own secret setting) ------------------------------------------------

    @capability("anthropic", kind="model_backend", model_kind="llm", label="list the Anthropic provider")
    def providers(self, sdk) -> list:
        """The one provider this backend reaches, and whether its key is set.

        Returns:
            [{"provider": "anthropic", "label", "base_url", "needs_key": True, "key": bool}]; never the key itself.
        """
        return [{"provider": "anthropic", "label": "Anthropic", "base_url": self._base(sdk), "needs_key": True,
                 "key": bool(sdk.config.read("secret_api_key"))}]

    @capability("anthropic", kind="model_backend", model_kind="llm", label="change the Anthropic API key")
    def set_key(self, sdk, provider: str, key: str) -> bool:
        """Store the Anthropic API key (the secret_api_key setting).

        Args:
            provider: "anthropic" (or "", the same); the backend has no other provider.
            key: The API key: printable ASCII without spaces; spaces around it are dropped.

        Returns:
            True once it is stored.
        """
        if provider not in ("", "anthropic"):
            raise sdk.Failed(f"this backend only takes the key for anthropic, not {provider!r}", "invalid_argument")
        problem = key_problem(key)
        if problem:
            raise sdk.Failed(f"that API key for Anthropic was not stored: {problem}", "invalid_argument")
        sdk.config.write("secret_api_key", key.strip())
        with self.lock:
            self.cache = {"at": 0.0, "rows": []}          # the next listing asks again, with the new key
        return True

    @policy("anthropic.set_key")
    def set_key_policy(self, sdk, request):
        """Free when the person types it on the Models page (models.key, from a page of http's); anything else asks,
        so nothing swaps keys unseen. Judged by the chain, which no caller can set, not by tags, which any can."""
        caller = request.get("caller") or {}
        if caller.get("tree") == "bundled" and caller.get("chain") == "user → http → models" \
                and not (request.get("context") or {}).get("agent_browser"):
            return None
        return sdk.ask("Change the API key for Anthropic", "a new key replaces the one stored", always=False)

    @capability("anthropic", kind="auto_policy", covers=["anthropic.set_key"])
    def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
        """In the auto approval mode, a key stored by anyone but the person at their front end: let through when
        the person gave this key in the conversation, else asked. A key is never shown to a model."""
        key = str((question.get("args") or {}).get("key") or "").strip()
        said = [s for s in situation.get("person_said") or [] if not s.startswith("(")]   # not the agent's or a schedule's
        if len(key) >= 8 and any(key in s for s in said):                                 # 8: a key, not a word
            return {"answer": "allow", "why": "you gave this key in the conversation"}
        return {"answer": "ask", "why": "this key is not one you gave in the conversation"}


def key_problem(key):
    """What is wrong with an API key, in a few words; "" when nothing is. Never repeats the key.

    Args:
        key: The key as typed.

    Returns:
        "" for a usable key, else the reason.
    """
    if not isinstance(key, str) or not key.strip():
        return "it is empty"
    if any(not (32 < ord(ch) < 127) for ch in key.strip()):
        return "it has a space or a character that is not plain ASCII (a pasted quote or line break?)"
    return ""
