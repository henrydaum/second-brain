"""The bundled voice plugin: one door to every speech-to-text model.

A voice model hears a recording and writes down what was said. As the llm plugin does for language models, this
one owns the kind `voice_backend`; a backend plugin (the bundled whisper_compat) is a member of it and talks to one
kind of server. Callers write `sdk.voice.transcribe(path)`; which model hears it is the person's settings. The
profiles (a name -> which backend, which server preset, which model, its language) are the models plugin's: voice is
its kind "voice" (a member of model_kind), and a backend's servers, models and keys are members of models' kind
model_backend. The chat's microphone button is the first caller: what the person says goes into the message box.

The Models page sets up profiles and keys, at /models?kind=voice. Its Try it (sample, here) sends sample.wav, a
short sentence spoken by a speech synthesizer, through a profile as the person's own request, so the "Reach a site"
question for the model's server comes to them there.
"""

import base64
import posixpath

from kernel import Plugin, capability

MAX_BYTES = 10 * 1024 * 1024          # a recording at most: as base64 it still fits one message to a backend in a box
MEDIA = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".mpga": "audio/mpeg", ".mpeg": "audio/mpeg", ".m4a": "audio/mp4",
         ".mp4": "audio/mp4", ".webm": "audio/webm", ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg",
         ".flac": "audio/flac"}
SAMPLE = "Second Brain can hear you."  # what sample.wav says


class Voice(Plugin):
    name = "voice"
    description = "Routes recordings to the speech-to-text model a profile names (Whisper, on a server or a provider)."
    requires = ["models"]
    kinds = {
        "voice_backend": {
            "description": (
                "Talks to one kind of speech-to-text server. transcribe(request): request is {model, audio (the "
                "recording, base64), name (its file name), media_type, language (ISO 639-1, as 'en'; '' to let the "
                "model tell), prompt (words to expect: names, terms; may be ''), provider, base_url}; it returns "
                "{text, language?, duration? (seconds), model?}. Errors are sdk.Failed with code auth, rate_limited, "
                "bad_request, too_large, unreachable, timeout or unavailable. Its servers, models and keys are "
                "members of the kind model_backend (the models plugin's), with model_kind=\"voice\"."
            ),
            "methods": {"transcribe": ["request"]},
            "required": ["transcribe"],
            "meta": {"display_name": ""},
        },
    }

    @capability("voice", label="transcribe a recording")
    def transcribe(self, sdk, path: str, language: str = "", prompt: str = "", profile: str = "") -> dict:
        """Write down what is said in a recording.

        Args:
            path: The recording: wav, mp3, m4a, mp4, webm, ogg, opus or flac, 10 MB at most.
            language: What is spoken, as ISO 639-1 ("en", "es"); "" for the profile's, else the model tells.
            prompt: Words to expect, so the model spells them right (names, terms); "" for none.
            profile: The profile to use; "" for the default.

        Returns:
            {"text", "language" ("" when the model did not say), "duration" (seconds, 0 when it did not say),
            "model", "profile"}.
        """
        name = posixpath.basename(str(path).replace("\\", "/"))
        media = MEDIA.get(posixpath.splitext(name)[1].lower())
        if not media:
            raise sdk.Failed(f"{name or path!r} is not a recording a voice model reads: "
                             f"{', '.join(sorted(m.lstrip('.') for m in MEDIA))}", "invalid_argument")
        st = sdk.fs.stat(path)
        if not st["is_file"]:
            raise sdk.Failed(f"{path!r} is not a file", "invalid_argument")
        if st["size"] > MAX_BYTES:
            raise sdk.Failed(f"{name} is {st['size'] / 1e6:.1f} MB; a recording is {MAX_BYTES // (1024 * 1024)} MB at most",
                             "too_large")
        prof = sdk.models.pick("voice", profile)
        member = f"{prof['backend']}.transcribe"
        if member not in {m["name"] for m in sdk.kinds.list("voice_backend")}:
            raise sdk.Failed(f"profile {prof['name']!r} uses the backend {prof['backend']!r}, which is not running",
                             "unavailable", retryable=True)
        request = {"model": prof["model"], "audio": base64.b64encode(sdk.fs.read_bytes(path)).decode("ascii"),
                   "name": name, "media_type": media, "language": language or str(prof["params"].get("language") or ""),
                   "prompt": prompt, "provider": prof["provider"], "base_url": prof["base_url"]}
        got = sdk.kinds.call("voice_backend", member, {"request": request})
        if not isinstance(got, dict) or not isinstance(got.get("text"), str):
            raise sdk.Failed(f"{prof['backend']} answered without the text", "unavailable")
        duration = got.get("duration")
        return {"text": got["text"].strip(), "language": str(got.get("language") or ""),
                "duration": float(duration) if isinstance(duration, (int, float)) and not isinstance(duration, bool) else 0.0,
                "model": str(got.get("model") or prof["model"]), "profile": prof["name"]}

    # --- the kind of model "voice", on the Models page (the models plugin's, at /models?kind=voice) ----------

    @capability("voice", kind="model_kind", label="try a voice model", title="Voice models",
                about=("Models that write down what you say, for the chat's microphone button. A Whisper server on a "
                       "computer of yours (whisper.cpp), or a provider (Groq, OpenAI)."),
                empty="Add one, such as Groq's whisper-large-v3-turbo, or whisper.cpp's server on a computer of yours.",
                order=30,
                params=[{"name": "language", "label": "Language", "type": "text",
                         "hint": "What you speak, as en or es. Empty: the model tells."}])
    def sample(self, sdk, profile: str) -> dict:
        """Send sample.wav through a profile, for the page's Try it: {model, said}."""
        got = self.transcribe(sdk, posixpath.join(sdk.paths.get("self"), "sample.wav"), "en", "", profile)
        return {"model": got["model"], "said": f'heard "{got["text"]}" (it says "{SAMPLE}")'}

    @capability("voice", kind="model_kind")
    def check(self, sdk, params: dict) -> dict:
        """A profile's parameters as they are kept: language, two or three letters ("en"); a value None removes it."""
        out = {}
        for key, value in params.items():
            if value is None:
                continue
            if key != "language":
                raise sdk.Failed(f"a voice profile has no parameter {key!r}; it has language", "invalid_argument")
            if not isinstance(value, str) or not (value.strip().isalpha() and 2 <= len(value.strip()) <= 3):
                raise sdk.Failed("language is two or three letters, as en or es", "invalid_argument")
            out[key] = value.strip().lower()
        return out
