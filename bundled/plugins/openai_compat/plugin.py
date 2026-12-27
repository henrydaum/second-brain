"""The bundled openai_compat backend: every provider that speaks OpenAI's chat format.

A member of the kind `llm_backend` (its chat), and of `model_backend` for language models (its providers,
models and keys, which the Models page lists). Which provider a request goes to is its
"provider" (a preset name from presets.py: openai, deepseek, groq, openrouter,
mistral, xai, together, gemini, ollama, lmstudio, custom) and, when given, its
"base_url". The API key is a secret setting per provider (secret_openai_key,
...), sent in the Authorization header.
"""

import time
from threading import Lock

from kernel import Plugin, capability, policy

from .presets import CONTEXT, PRESETS
from .wire import Reader, StreamError, build_body, classify, context_of, error_text

CACHE_SECONDS = 3600                           # how long a models() listing is kept
LOCAL = ("ollama", "lmstudio", "custom")       # asked for models only when a profile uses them


class OpenaiCompat(Plugin):
    name = "openai_compat"
    description = "Talks to OpenAI and every provider that speaks its chat format (DeepSeek, Groq, OpenRouter, Ollama...)."
    settings = {
        "custom_base_url": {"type": "string", "default": "", "description": "The base URL of the 'custom' provider, e.g. http://my-server:8000/v1."},
        "timeout": {"type": "integer", "default": 120, "description": "Seconds to wait for a reply to start, and between streamed lines."},
        "secret_openai_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for OpenAI."},
        "secret_deepseek_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for DeepSeek."},
        "secret_groq_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for Groq."},
        "secret_openrouter_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for OpenRouter."},
        "secret_mistral_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for Mistral."},
        "secret_xai_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for xAI."},
        "secret_together_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for Together AI."},
        "secret_gemini_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for Google Gemini."},
        "secret_custom_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for the custom server (optional)."},
    }

    def on_load(self, sdk):
        self.lock = Lock()
        self.cache = {"at": 0.0, "rows": []}

    # --- helpers -----------------------------------------------------------------------------

    def _preset(self, sdk, provider):
        name = provider or "openai"
        if name not in PRESETS:
            raise sdk.Failed(f"no provider preset {name!r}; the presets are: {', '.join(PRESETS)}", "bad_request")
        return name, PRESETS[name]

    def _base_url(self, sdk, name, preset, override=""):
        url = override or (sdk.config.read("custom_base_url") if name == "custom" else "") or preset["base_url"]
        if not url:
            raise sdk.Failed("the 'custom' provider needs a base URL: set openai_compat.custom_base_url "
                             "or the profile's base_url", "bad_request")
        return url.rstrip("/")

    def _has_key(self, sdk, preset):
        key = preset["key_setting"]
        return bool(key) and bool(sdk.config.read(key))     # an unset secret reads as empty

    def _headers(self, sdk, preset):
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._has_key(sdk, preset):
            headers["Authorization"] = f"Bearer {sdk.config.read(preset['key_setting'])}"
        return headers

    def _timeout(self, sdk):
        t = sdk.config.read("timeout")
        return t if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 else 120

    def _to_list(self, sdk, servers):
        """(name, preset, base_url override) for each provider models() asks: every keyed
        preset with its key set, and the local ones (ollama, lmstudio, custom) only where one
        of the servers the router names (its profiles') is one (at its base_url, if it gives one)."""
        out = []
        for name, preset in PRESETS.items():
            if name not in LOCAL and self._has_key(sdk, preset):
                out.append((name, preset, ""))
        seen = set()
        for p in servers if isinstance(servers, list) else []:
            if not isinstance(p, dict) or p.get("provider") not in LOCAL:
                continue
            key = (p["provider"], str(p.get("base_url") or ""))
            if key in seen or (key == ("custom", "") and not sdk.config.read("custom_base_url")):
                continue
            seen.add(key)
            out.append((key[0], PRESETS[key[0]], key[1]))
        return out

    # --- the backend -------------------------------------------------------------------------

    @capability("openai_compat", kind="llm_backend", display_name="OpenAI-compatible",
                label="ask an OpenAI-compatible model")
    def chat(self, sdk, request: dict):
        """Send one chat request to an OpenAI-compatible provider; a stream of events.

        Args:
            request: {"model", "messages", "tools", "params", "provider", "base_url"} as the
                llm router sends it; provider is a preset name ("" means openai).

        Returns:
            A stream of {"type": "text"|"reasoning"|"tool_call"|"done", ...} events.
        """
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise sdk.Failed("request must be {model, messages, tools, params}", "bad_request")
        name, preset = self._preset(sdk, request.get("provider") or "")
        if preset["key_setting"] and name != "custom" and not self._has_key(sdk, preset):
            raise sdk.Failed(f"no API key for {preset['label']}: set openai_compat.{preset['key_setting']}", "auth")
        url = self._base_url(sdk, name, preset, request.get("base_url") or "") + "/chat/completions"
        body = build_body(request, name)
        reader = Reader(str(request.get("model") or ""), name)
        try:
            stream = sdk.net.http(url, method="POST", headers=self._headers(sdk, preset), json=body,
                                  stream=True, timeout=self._timeout(sdk))
            status, rest, retry_after = 0, [], ""
            for item in stream:
                if isinstance(item, dict):
                    status = item.get("status", 0)
                    retry_after = (item.get("headers") or {}).get("retry-after", "")
                    continue
                if status != 200:
                    rest.append(item)
                    continue
                yield from reader.line(item)
        except StreamError as exc:
            err = exc.args[0] if isinstance(exc.args[0], dict) else {"message": exc.args[0]}
            msg = str(err.get("message") or err)
            status = err.get("code") if isinstance(err.get("code"), int) else 500     # an error mid-stream
            code, retry = classify(status, msg)
            raise sdk.Failed(f"{preset['label']}: {msg}", code, retryable=retry) from None
        except sdk.Failed as exc:
            if exc.code in ("timeout", "unreachable"):
                raise sdk.Failed(f"{preset['label']} did not answer ({exc})", exc.code, retryable=True) from None
            raise
        if status != 200:
            msg = error_text(rest) or f"HTTP {status}"
            code, retry = classify(status, msg)
            if code == "rate_limited" and retry_after:
                msg += f" (try again in {retry_after} s)"
            raise sdk.Failed(f"{preset['label']} answered {status}: {msg}", code, retryable=retry)
        try:
            yield from reader.finish()
        except StreamError as exc:
            raise sdk.Failed(f"{preset['label']}: {exc.args[0]['message']}", "unavailable", retryable=True) from None

    @capability("openai_compat", kind="model_backend", model_kind="llm", label="list OpenAI-compatible models")
    def models(self, sdk, servers) -> list:
        """The models of every provider that has a key set, and of the local ones a profile uses.

        Each provider's GET {base_url}/models is asked live when models() is called (never
        on a timer) and the answer kept for an hour; a provider that fails is skipped with
        a note in the log. ollama, lmstudio and custom are asked only when servers names
        them, so no local server is probed unasked.

        Args:
            servers: [{"provider", "base_url"}] the llm plugin's profiles of this backend use.

        Returns:
            [{"id", "context", "provider", "label"}]; context is 0 when neither the listing
            nor the hand-kept table knows it.
        """
        with self.lock:
            asked = self._to_list(sdk, servers)
            if self.cache["rows"] and self.cache.get("asked") == asked and time.time() - self.cache["at"] < CACHE_SECONDS:
                return [dict(r) for r in self.cache["rows"]]
        rows = []
        for name, preset, base in asked:
            try:
                url = self._base_url(sdk, name, preset, base) + preset["models_path"]
                headers = self._headers(sdk, preset)
                headers.pop("Accept")
                answer = sdk.net.http(url, headers=headers, parse="json", timeout=10)
            except sdk.Failed as exc:
                sdk.log.info(f"openai_compat: skipped {preset['label']} in the model list ({exc})")
                continue
            listing = answer.get("body")
            if answer.get("status") != 200 or not isinstance(listing, dict):
                sdk.log.info(f"openai_compat: skipped {preset['label']} in the model list (HTTP {answer.get('status')})")
                continue
            for row in listing.get("data") or listing.get("models") or []:
                if isinstance(row, dict) and row.get("id"):
                    rid = str(row["id"])
                    rows.append({"id": rid, "context": context_of(row) or CONTEXT.get(rid, 0),
                                 "provider": name, "label": preset["label"]})
        with self.lock:
            self.cache = {"at": time.time(), "rows": rows, "asked": asked}
        return [dict(r) for r in rows]


    # --- the keys (this plugin's own secret settings) ----------------------------------------------

    @capability("openai_compat", kind="model_backend", model_kind="llm", label="list the OpenAI-compatible providers")
    def providers(self, sdk) -> list:
        """The provider presets this backend knows, and whether each one's key is set.

        Returns:
            [{"provider", "label", "base_url", "needs_key": bool, "takes_key": bool, "key": bool}] in the
            presets' order; takes_key says a key can be stored (the custom server's is optional), "key"
            whether one is, never what it is.
        """
        return [{"provider": name, "label": p["label"], "base_url": p["base_url"],
                 "needs_key": bool(p["key_setting"]) and name != "custom", "takes_key": bool(p["key_setting"]),
                 "key": self._has_key(sdk, p)}
                for name, p in PRESETS.items()]

    @capability("openai_compat", kind="model_backend", model_kind="llm", label="change an API key")
    def set_key(self, sdk, provider: str, key: str) -> bool:
        """Store the API key for a provider (its secret_<provider>_key setting).

        Args:
            provider: A preset that takes a key: openai, deepseek, groq, openrouter, mistral, xai,
                together, gemini or custom.
            key: The API key: printable ASCII without spaces; spaces around it are dropped.

        Returns:
            True once it is stored.
        """
        if not isinstance(provider, str) or not PRESETS.get(provider, {}).get("key_setting"):
            takes = ", ".join(n for n, p in PRESETS.items() if p["key_setting"])
            raise sdk.Failed(f"no provider {provider!r} takes a key here; these do: {takes}", "invalid_argument")
        problem = key_problem(key)
        if problem:
            raise sdk.Failed(f"that API key for {PRESETS[provider]['label']} was not stored: {problem}",
                             "invalid_argument")
        sdk.config.write(PRESETS[provider]["key_setting"], key.strip())
        with self.lock:
            self.cache = {"at": 0.0, "rows": []}          # the next listing asks again, with the new key
        return True

    @policy("openai_compat.set_key")
    def set_key_policy(self, sdk, request):
        """Free when the person types it on the Models page (models.key, from a page of http's); anything else asks,
        so nothing swaps keys unseen. Judged by the chain, which no caller can set, not by tags, which any can."""
        caller = request.get("caller") or {}
        if caller.get("tree") == "bundled" and caller.get("chain") == "user → http → models" \
                and not (request.get("context") or {}).get("agent_browser"):
            return None
        provider = str((request.get("args") or {}).get("provider") or "")
        label = PRESETS.get(provider, {}).get("label") or provider
        return sdk.ask(f"Change the API key for {label}", "a new key replaces the one stored", always=False)

    @capability("openai_compat", kind="auto_policy", covers=["openai_compat.set_key"])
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
