"""The bundled whisper_compat backend: every server that speaks OpenAI's speech-to-text API.

A member of the kind `voice_backend` (the voice plugin defines it; its transcribe), and of `model_backend` for voice
models (its servers, models and keys, the models plugin's kind). Which server a request goes to is its "provider",
a preset below, and, when given, its "base_url". The API key is a secret setting per provider, sent as a bearer
token. These keys are this plugin's own: a Groq key typed for a language model is typed here again.

The API: POST {base_url}/audio/transcriptions, a multipart form with the file, model, response_format=json, and
language and prompt when given; the answer is {text}, with language and duration from servers that add them.

whisper.cpp serves it from a computer of your own: `whisper-server -m <model.bin> --port 8080 --inference-path
/v1/audio/transcriptions --convert`. --convert lets it read what a browser records (webm, mp4), and needs ffmpeg.
It answers with the model it was started with, whatever a profile names. Speaches, LocalAI and other servers that
speak the same API are the custom preset, at their address.

The models each preset offers are kept by hand (MODELS): OpenAI's listing does not say which of its models
transcribe, and a whisper.cpp server lists none.
"""

import base64
import secrets
import time

from kernel import Plugin, capability, policy

WAIT = 120                                     # seconds to wait for a transcription: a long recording on a slow computer
PRESETS = {
    "whisper_cpp": {"label": "whisper.cpp (a server of yours)", "base_url": "http://127.0.0.1:8080/v1", "key_setting": None},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1", "key_setting": "secret_groq_key"},
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "key_setting": "secret_openai_key"},
    "custom": {"label": "Custom server", "base_url": "", "key_setting": "secret_custom_key"},
}
NEEDS_KEY = ("groq", "openai")
MODELS = {
    "whisper_cpp": [("whisper", "the model the server was started with")],
    "groq": [("whisper-large-v3-turbo", "Whisper large v3 turbo: fast, $0.04 an hour"),
             ("whisper-large-v3", "Whisper large v3: a little more accurate, $0.11 an hour")],
    "openai": [("gpt-4o-mini-transcribe", "GPT-4o mini Transcribe"), ("gpt-4o-transcribe", "GPT-4o Transcribe"),
               ("whisper-1", "Whisper")],
}


class WhisperCompat(Plugin):
    name = "whisper_compat"
    description = "Talks to speech-to-text models over OpenAI's transcription API: whisper.cpp, Groq, OpenAI."
    settings = {
        "secret_groq_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for Groq."},
        "secret_openai_key": {"type": "string", "writeOnly": True, "default": "", "description": "The API key for OpenAI."},
        "secret_custom_key": {"type": "string", "writeOnly": True, "default": "",
                              "description": "The key for the custom server (optional)."},
    }

    # --- the backend -------------------------------------------------------------------------

    @capability("whisper_compat", kind="voice_backend", display_name="Whisper-compatible", label="transcribe a recording")
    def transcribe(self, sdk, request: dict) -> dict:
        """Send one recording to a server that speaks OpenAI's transcription API.

        Args:
            request: {"model", "audio" (base64), "name", "media_type", "language", "prompt", "provider",
                "base_url"} as the voice router sends it; provider is a preset name ("" means whisper_cpp).

        Returns:
            {"text", "language", "duration", "model"}: language and duration when the server says them.
        """
        if not isinstance(request, dict) or not isinstance(request.get("audio"), str):
            raise sdk.Failed("request must be {model, audio, name, media_type, ...}", "bad_request")
        name, preset = self._preset(sdk, request.get("provider") or "")
        if name in NEEDS_KEY and not self._key(sdk, preset):
            raise sdk.Failed(f"no API key for {preset['label']}: set it on the Voice models page (/models?kind=voice)",
                             "auth")
        url = self._base_url(sdk, preset, request.get("base_url") or "") + "/audio/transcriptions"
        try:
            audio = base64.b64decode(request["audio"], validate=True)
        except ValueError:
            raise sdk.Failed("the recording (audio) is not base64", "bad_request") from None
        fields = {"model": str(request.get("model") or "whisper"), "response_format": "json"}
        for field in ("language", "prompt"):
            if request.get(field):
                fields[field] = str(request[field])
        boundary = "sb" + secrets.token_hex(12)
        body = _form(boundary, fields, str(request.get("name") or "recording.wav"),
                     str(request.get("media_type") or "application/octet-stream"), audio)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if self._key(sdk, preset):
            headers["Authorization"] = f"Bearer {self._key(sdk, preset)}"
        for attempt in (1, 2):
            try:
                got = sdk.net.http(url, method="POST", headers=headers, body=body, parse="json", timeout=WAIT)
            except sdk.Failed as exc:
                if exc.code in ("timeout", "unreachable"):
                    raise sdk.Failed(f"{preset['label']} did not answer ({exc})", exc.code, retryable=True) from None
                if exc.code == "bad_response":                       # a server's own words, not JSON
                    raise sdk.Failed(f"{preset['label']}: {exc}", "unavailable") from None
                raise
            status = got.get("status", 0)
            if status == 429 and attempt == 1:                       # busy: once more, after the wait it asks for
                time.sleep(min(_seconds((got.get("headers") or {}).get("retry-after")), 2.0))
                continue
            break
        reply = got.get("body")
        if status == 200 and isinstance(reply, dict) and isinstance(reply.get("text"), str):
            return {"text": reply["text"], "language": str(reply.get("language") or ""),
                    "duration": reply.get("duration") or 0, "model": fields["model"]}
        if status == 200:
            raise sdk.Failed(f"{preset['label']} answered without a text", "unavailable")
        said = _detail(reply) or f"HTTP {status}"
        code = {401: "auth", 403: "auth", 413: "too_large", 429: "rate_limited"}.get(
            status, "bad_request" if status in (400, 404, 415, 422) else "unavailable")
        raise sdk.Failed(f"{preset['label']} answered {status}: {said}", code, retryable=code in ("rate_limited", "unavailable"))

    @capability("whisper_compat", kind="model_backend", model_kind="voice", label="list speech-to-text models")
    def models(self, sdk, servers) -> list:
        """The models each preset offers, kept by hand (MODELS); a custom server's are its own, typed.

        Args:
            servers: [{"provider", "base_url"}] the voice profiles of this backend use (not asked: the lists are fixed).

        Returns:
            [{"id", "provider", "label"}].
        """
        return [{"id": mid, "provider": name, "label": label} for name, rows in MODELS.items() for mid, label in rows]

    # --- the keys (this plugin's own secret settings) ----------------------------------------------

    @capability("whisper_compat", kind="model_backend", model_kind="voice", label="list the speech-to-text servers")
    def providers(self, sdk) -> list:
        """The server presets this backend knows, and whether each one's key is set.

        Returns:
            [{"provider", "label", "base_url", "needs_key", "takes_key", "key"}]: "key" says whether one is
            stored, never what it is.
        """
        return [{"provider": name, "label": p["label"], "base_url": p["base_url"], "needs_key": name in NEEDS_KEY,
                 "takes_key": bool(p["key_setting"]), "key": bool(self._key(sdk, p))} for name, p in PRESETS.items()]

    @capability("whisper_compat", kind="model_backend", model_kind="voice", label="change a speech-to-text API key")
    def set_key(self, sdk, provider: str, key: str) -> bool:
        """Store the key for a server preset (its secret setting).

        Args:
            provider: groq, openai or custom.
            key: The key: printable ASCII without spaces; spaces around it are dropped.

        Returns:
            True once it is stored.
        """
        takes = [n for n, p in PRESETS.items() if p["key_setting"]]
        if not isinstance(provider, str) or provider not in takes:
            raise sdk.Failed(f"no provider {provider!r} takes a key here; these do: {', '.join(takes)}", "invalid_argument")
        if not isinstance(key, str) or not key.strip():
            raise sdk.Failed("that key was not stored: it is empty", "invalid_argument")
        if any(not (32 < ord(ch) < 127) for ch in key.strip()):
            raise sdk.Failed("that key was not stored: it has a space or a character that is not plain ASCII "
                             "(a pasted quote or line break?)", "invalid_argument")
        sdk.config.write(PRESETS[provider]["key_setting"], key.strip())
        return True

    @policy("whisper_compat.set_key")
    def set_key_policy(self, sdk, request):
        """Free when the person types it on the Models page (models.key, from a page of http's); anything else asks,
        so nothing swaps keys unseen. Judged by the chain, which no caller can set, not by tags, which any can."""
        caller = request.get("caller") or {}
        if caller.get("tree") == "bundled" and caller.get("chain") == "user → http → models" \
                and not (request.get("context") or {}).get("agent_browser"):
            return None
        provider = str((request.get("args") or {}).get("provider") or "")
        label = PRESETS.get(provider, {}).get("label") or provider
        return sdk.ask(f"Change the speech-to-text key for {label}", "a new key replaces the one stored", always=False)

    @capability("whisper_compat", kind="auto_policy", covers=["whisper_compat.set_key"])
    def judge(self, sdk, question: dict, caution: str, situation: dict) -> dict:
        """In the auto approval mode, a key stored by anyone but the person at their front end: let through when
        the person gave this key in the conversation, else asked. A key is never shown to a model."""
        key = str((question.get("args") or {}).get("key") or "").strip()
        said = [s for s in situation.get("person_said") or [] if not s.startswith("(")]   # not the agent's or a schedule's
        if len(key) >= 8 and any(key in s for s in said):                                 # 8: a key, not a word
            return {"answer": "allow", "why": "you gave this key in the conversation"}
        return {"answer": "ask", "why": "this key is not one you gave in the conversation"}

    # --- helpers -----------------------------------------------------------------------------

    def _preset(self, sdk, provider):
        name = provider or "whisper_cpp"
        if name not in PRESETS:
            raise sdk.Failed(f"no provider preset {name!r}; the presets are: {', '.join(PRESETS)}", "bad_request")
        return name, PRESETS[name]

    def _base_url(self, sdk, preset, override=""):
        url = override or preset["base_url"]
        if not url:
            raise sdk.Failed("the custom server needs an address: the profile's server address", "bad_request")
        return url.rstrip("/")

    def _key(self, sdk, preset):
        return sdk.config.read(preset["key_setting"]) if preset["key_setting"] else ""   # an unset secret reads as empty


def _form(boundary, fields, filename, media_type, data):
    """A multipart/form-data body: the text fields, then the file."""
    out = b""
    for key, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n").encode("utf-8")
    safe = filename.replace('"', "").replace("\r", "").replace("\n", "")
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{safe}\"\r\n"
            f"Content-Type: {media_type}\r\n\r\n").encode("utf-8")
    return out + data + f"\r\n--{boundary}--\r\n".encode("ascii")


def _seconds(value):
    """A retry-after header as seconds (0 when it is missing or a date)."""
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _detail(reply):
    """What an error reply says, in one line: OpenAI's {"error": {"message"}}, or a server's own words."""
    if isinstance(reply, dict):
        err = reply.get("error", reply.get("detail", ""))
        if isinstance(err, dict):
            err = err.get("message") or ""
        return str(err)[:300]
    return str(reply or "")[:300]
