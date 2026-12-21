"""The bundled codex backend: OpenAI's Codex models, paid for by a ChatGPT plan instead of an API key.

A member of the kind `llm_backend` (its chat), and of `model_backend` for language models (its provider,
models and sign-in). The person signs in once, with a code they type on OpenAI's page from any
device (signin.py has the steps): the Sign in button on the Models page (/models?kind=llm), or /codex sign-in on
the terminal. The tokens are kept in the secret setting secret_signin and renewed by themselves before they
run out. Requests go to ChatGPT's private Codex endpoint, which speaks the Responses API (wire.py), so a
model's reasoning is shown as it streams and sent back across tool calls. The conversation is the prompt
cache's key, so a conversation that grows step by step is mostly read from the cache.

The endpoint, the client id and the model listing are OpenAI's private ones, as the Codex CLI uses them:
they may change without notice (KNOWN_ISSUES.md).
"""

import time
from threading import Lock

from kernel import Plugin, capability

from . import signin
from .wire import Reader, StreamError, build_body, catalog_rows, clock, error_of, failure, usage_lines

BASE = "https://chatgpt.com/backend-api/codex"
USAGE = "https://chatgpt.com/backend-api/wham/usage"
CLIENT_VERSION = "1.0.0"          # the model listing hides models newer than the client asking; 1.0.0 is past every CLI so far
STREAM_WAIT = 300                 # seconds to wait for a reply to start, and between streamed lines (high effort thinks long)
CACHE_SECONDS = 3600              # how long a models() listing is kept
SIGN_IN_WAIT = 270                # seconds the person has to type the code: under the 300 a call into the llm plugin may take
QUICK = 30                        # seconds for a sign-in step or a listing
NOT_SIGNED_IN = "not signed in to ChatGPT: sign in on the Models page (/models?kind=llm), or with /codex sign-in"


class Codex(Plugin):
    name = "codex"
    description = "Talks to OpenAI's Codex models through a ChatGPT plan: sign in once, no API key."
    pre_approve = {"net.http": ["auth.openai.com", "chatgpt.com"]}
    settings = {
        "secret_signin": {"type": "object", "writeOnly": True, "default": {},
                          "description": "Kept by the plugin: what signing in to ChatGPT gave (its tokens). "
                                         "/codex sign-out forgets it."},
    }

    def on_load(self, sdk):
        self.lock = Lock()                      # one renewal at a time: OpenAI may replace the refresh token
        self.cache = {"at": 0.0, "rows": []}

    # --- the backend --------------------------------------------------------------------------------

    @capability("codex", kind="llm_backend", display_name="ChatGPT plan (Codex)", label="ask a Codex model")
    def chat(self, sdk, request: dict):
        """Send one chat request to the Codex endpoint; a stream of events.

        temperature, top_p, max_output_tokens and stop are left out: the endpoint refuses them. reasoning_effort
        is sent, and so is extra, as it is.

        Args:
            request: {"model", "messages", "tools", "params", "provider", "base_url"} as the llm router sends it;
                messages are OpenAI-style and converted here.

        Returns:
            A stream of {"type": "text"|"reasoning"|"tool_call"|"done", ...} events.
        """
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise sdk.Failed("request must be {model, messages, tools, params}", "bad_request")
        url = (request.get("base_url") or BASE).rstrip("/") + "/responses"
        body = build_body(request, str(sdk.context.get("conversation") or ""))
        renew = False
        while True:
            state = self._signed_in(sdk, renew)
            reader = Reader(str(request.get("model") or ""))
            status, rest, retry_after = 0, [], ""
            try:
                for item in sdk.net.http(url, method="POST", headers=self._headers(state, "text/event-stream"),
                                         json=body, stream=True, timeout=STREAM_WAIT):
                    if isinstance(item, dict):
                        status = item.get("status", 0)
                        retry_after = (item.get("headers") or {}).get("retry-after", "")
                    elif status != 200:
                        rest.append(item)
                    else:
                        yield from reader.line(item)
            except StreamError as exc:
                code, retry, msg = exc.args
                raise sdk.Failed(f"Codex: {msg}", code, retryable=retry) from None
            except sdk.Failed as exc:
                if exc.code in ("timeout", "unreachable"):
                    raise sdk.Failed(f"Codex did not answer ({exc})", exc.code, retryable=True) from None
                raise
            if status == 401 and not renew:              # refused before a word: renewed once, then sent again
                renew = True
                continue
            if status != 200:
                code, retry, msg = failure(status, error_of(rest), retry_after)
                if code == "auth":
                    msg += f" ({NOT_SIGNED_IN.split(': ', 1)[1]})"
                raise sdk.Failed(f"Codex answered {status}: {msg}", code, retryable=retry)
            break
        try:
            yield from reader.finish()
        except StreamError as exc:
            code, retry, msg = exc.args
            raise sdk.Failed(f"Codex: {msg}", code, retryable=retry) from None

    @capability("codex", kind="model_backend", model_kind="llm", label="list the Codex models")
    def models(self, sdk, servers) -> list:
        """The models the signed-in ChatGPT account may use, from the endpoint's listing, kept for an hour.

        Args:
            servers: The profiles' [{provider, base_url}]; a base_url there (a test server) is asked instead.

        Returns:
            [{"id", "context", "provider": "codex", "label"}]; [] when nobody is signed in.
        """
        if not self._state().get("access_token"):
            return []
        with self.lock:
            if self.cache["rows"] and time.time() - self.cache["at"] < CACHE_SECONDS:
                return [dict(r) for r in self.cache["rows"]]
        state = self._signed_in(sdk)
        base = next((s.get("base_url") for s in servers or [] if isinstance(s, dict) and s.get("base_url")), "") or BASE
        answer = sdk.net.http(base.rstrip("/") + "/models", params={"client_version": CLIENT_VERSION},
                              headers=self._headers(state), parse="json", timeout=QUICK)
        if answer.get("status") != 200:
            code, retry, msg = failure(answer.get("status", 500), answer.get("body") if isinstance(answer.get("body"), dict)
                                       else {"message": f"HTTP {answer.get('status')}"})
            raise sdk.Failed(f"Codex's model list: {msg}", code, retryable=retry)
        rows = catalog_rows(answer.get("body"))
        with self.lock:
            self.cache = {"at": time.time(), "rows": rows}
        return [dict(r) for r in rows]

    @capability("codex", kind="model_backend", model_kind="llm", label="list the Codex provider")
    def providers(self, sdk) -> list:
        """The one provider this backend reaches: signed in to, not keyed.

        Returns:
            [{"provider": "codex", "label", "base_url", "needs_key": False, "signs_in": True, "key": bool}]; key says
            whether someone is signed in.
        """
        return [{"provider": "codex", "label": "ChatGPT plan (Codex)", "base_url": BASE, "needs_key": False,
                 "signs_in": True, "key": bool(self._state().get("access_token"))}]

    @capability("codex", kind="model_backend", model_kind="llm", label="sign in to ChatGPT for Codex")
    def sign_in(self, sdk, provider: str) -> str:
        """Sign in to ChatGPT: a question shows a code to type on OpenAI's page, from any device, and closes by
        itself once the person has. The first time, the person is asked to always allow the two sites
        (auth.openai.com and chatgpt.com), so the waiting and every later request ask nothing.

        Args:
            provider: "codex" (or "", the same); the backend has no other.

        Returns:
            Who is signed in, for people to read.
        """
        if provider not in ("", "codex"):
            raise sdk.Failed(f"this backend only signs in to codex, not {provider!r}", "invalid_argument")
        sdk.approvals.pre_approve({"net.http": list(signin.HOSTS)}, asked_for="the codex plugin, to sign in to ChatGPT")
        asked = self._post(sdk, signin.USER_CODE, {"client_id": signin.CLIENT_ID})
        if asked.get("status") != 200 or not isinstance(asked.get("body"), dict) \
                or not asked["body"].get("user_code") or not asked["body"].get("device_auth_id"):
            raise sdk.Failed(f"OpenAI gave no sign-in code (HTTP {asked.get('status')})",
                             "rate_limited" if asked.get("status") == 429 else "unavailable", retryable=True)
        code, device = str(asked["body"]["user_code"]), str(asked["body"]["device_auth_id"])
        interval = max(3, int(asked["body"].get("interval") or 5))
        shown = sdk.threading.start("_show_code", {"code": code})
        showing, got = True, None
        try:
            deadline = time.monotonic() + SIGN_IN_WAIT
            while got is None:
                if time.monotonic() > deadline:
                    raise sdk.Failed(f"nobody typed the code within {SIGN_IN_WAIT // 60} minutes: sign in again",
                                     "timeout")
                try:
                    closed = sdk.threading.join([shown], interval)  # the wait between polls, cut short by a close
                except sdk.Failed as exc:                           # the question could not be put (unattended)
                    showing = False
                    raise sdk.Failed(f"the sign-in code could not be shown ({exc})", "cancelled") from None
                if closed is not None:
                    showing = False
                    raise sdk.Failed("the sign-in was cancelled", "cancelled")
                try:
                    poll = self._post(sdk, signin.POLL, {"device_auth_id": device, "user_code": code})
                except sdk.Failed as exc:
                    if exc.retryable and not isinstance(exc, sdk.Denied):
                        continue                                    # a lost poll: the next one asks again
                    raise
                if poll.get("status") == 200 and isinstance(poll.get("body"), dict):
                    got = poll["body"]
                elif poll.get("status") not in (403, 404):                     # 403 and 404: not typed yet
                    raise sdk.Failed(f"OpenAI refused the sign-in (HTTP {poll.get('status')})", "auth")
        finally:
            if showing:
                try:
                    sdk.threading.cancel(shown)                     # takes the question down, on every screen
                    sdk.threading.join([shown], 5)                  # and its end is collected, not logged as a failure
                except sdk.Failed:
                    pass                                            # it ended so, as asked (or had ended just then)
        if not got.get("authorization_code") or not got.get("code_verifier"):
            raise sdk.Failed("OpenAI's answer to the sign-in was incomplete: sign in again", "auth")
        answer = sdk.net.http(signin.TOKEN, method="POST", parse="json", timeout=QUICK,
                              headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                              body=signin.form({"grant_type": "authorization_code", "code": got["authorization_code"],
                                                "redirect_uri": signin.REDIRECT, "client_id": signin.CLIENT_ID,
                                                "code_verifier": got["code_verifier"]}))
        body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
        if answer.get("status") != 200 or not body.get("access_token") or not body.get("refresh_token"):
            raise sdk.Failed(f"OpenAI gave no tokens for the sign-in (HTTP {answer.get('status')}): sign in again", "auth")
        state = signin.kept(body, {}, time.time())
        with self.lock:
            sdk.config.write("secret_signin", state)
            self.cache = {"at": 0.0, "rows": []}
        email, plan = signin.who(state)
        return "Signed in to ChatGPT" + (f" as {email}" if email else "") + (f" ({plan} plan)" if plan else "") + "."

    def _show_code(self, sdk, code):
        """The question that shows the code, on a thread of its own: sign_in takes it down once the code is typed.
        Any answer, or closing it, cancels the sign-in. Taken down, it ends quietly: the kernel logs a thread that
        fails, even one cancelled on purpose."""
        try:
            return self._ask_code(sdk, code)
        except sdk.Failed as exc:
            if exc.code == "cancelled":
                return None
            raise

    def _ask_code(self, sdk, code):
        return sdk.dialog.ask(
            "Sign in to ChatGPT for Codex",
            f"On any device, open {signin.DEVICE_PAGE} and enter the code {code}. This closes by itself once you "
            f"have signed in (within {SIGN_IN_WAIT // 60} minutes). Close it to cancel.\n\nIf OpenAI's page says device codes are off, "
            "turn on device code sign-in for Codex in ChatGPT's settings, under Security, and sign in again.",
            schema={"type": "string", "oneOf": [{"const": "cancel", "title": "Cancel the sign-in"}]})

    # --- the person's command ------------------------------------------------------------------------

    @capability("codex", kind="command", usage="[sign-in|sign-out]")
    def codex(self, sdk, args):
        """Whether you are signed in to ChatGPT for Codex, and your plan's limits now; 'sign-in' signs in (with a
        code you type on OpenAI's page), 'sign-out' forgets the sign-in and keeps the profiles."""
        word = args.strip().lower()
        if word in ("sign-in", "signin", "login"):
            return self.sign_in(sdk, "codex") + " Its Codex models are on the Models page (/models?kind=llm)."
        if word in ("sign-out", "signout", "logout"):
            with self.lock:
                sdk.config.write("secret_signin", {})
                self.cache = {"at": 0.0, "rows": []}
            return "Signed out of ChatGPT. The Codex profiles are kept, and work again once you sign in."
        if word:
            return "/codex takes sign-in, sign-out, or nothing (whether you are signed in, and your plan's limits)."
        if not self._state().get("access_token"):
            return "Not signed in to ChatGPT. /codex sign-in signs in, as does Sign in on the Models page (/models?kind=llm)."
        try:
            state = self._signed_in(sdk)
        except sdk.Failed as exc:
            return f"The ChatGPT sign-in no longer works ({exc}). /codex sign-in signs in again."
        email, plan, ends = *signin.who(state), signin.expires_at(state)
        lines = ["Signed in to ChatGPT" + (f" as {email}" if email else "") + (f" ({plan} plan)" if plan else "")
                 + ". The sign-in renews itself" + (f" (the current one lasts until {clock(ends)[3:]})" if ends else "")
                 + "."]
        try:
            answer = sdk.net.http(USAGE, headers=self._headers(state), parse="json", timeout=QUICK)
            if answer.get("status") == 200 and isinstance(answer.get("body"), dict):
                lines += usage_lines(answer["body"])
            else:
                lines.append(f"The plan's limits are not available now (HTTP {answer.get('status')}).")
        except sdk.Failed as exc:
            lines.append(f"The plan's limits are not available now ({exc}).")
        return "\n".join(lines)

    # --- the tokens ----------------------------------------------------------------------------------

    def _state(self):
        held = self.settings.get("secret_signin")
        return dict(held) if isinstance(held, dict) else {}

    def _signed_in(self, sdk, renew=False):
        """The kept tokens, renewed first when the access token runs out within two minutes, or when renew says
        the endpoint refused it. sdk.Failed (auth) when nobody is signed in or the sign-in has lapsed."""
        with self.lock:
            state = self._state()
            if not state.get("access_token"):
                raise sdk.Failed(NOT_SIGNED_IN, "auth")
            if not renew and not signin.expiring(state, time.time()):
                return state
            if not state.get("refresh_token"):
                raise sdk.Failed("the ChatGPT sign-in has run out: sign in again on the Models page (/models?kind=llm), "
                                 "or with /codex sign-in", "auth")
            answer = sdk.net.http(signin.TOKEN, method="POST", parse="json", timeout=QUICK,
                                  headers={"Content-Type": "application/x-www-form-urlencoded",
                                           "Accept": "application/json"},
                                  body=signin.form({"grant_type": "refresh_token", "client_id": signin.CLIENT_ID,
                                                    "refresh_token": state["refresh_token"]}))
            body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
            status = answer.get("status", 0)
            if status == 200 and body.get("access_token"):
                state = signin.kept(body, state, time.time())
                sdk.config.write("secret_signin", state)
                return state
            if status == 429 or status >= 500:
                raise sdk.Failed(f"OpenAI could not renew the ChatGPT sign-in now (HTTP {status})", "unavailable",
                                 retryable=True)
            raise sdk.Failed(f"the ChatGPT sign-in has lapsed (HTTP {status}): sign in again on the Models page "
                             "(/models?kind=llm), or with /codex sign-in", "auth")

    @staticmethod
    def _headers(state, accept="application/json"):
        headers = {"Authorization": f"Bearer {state.get('access_token') or ''}", "Accept": accept,
                   "Content-Type": "application/json", "OpenAI-Beta": "responses=experimental",
                   "originator": "second-brain"}
        account = signin.account(state)
        if account:
            headers["ChatGPT-Account-ID"] = account
        return headers

    def _post(self, sdk, url, fields):
        """One JSON step of the sign-in."""
        return sdk.net.http(url, method="POST", json=fields, parse="json", timeout=QUICK,
                            headers={"Accept": "application/json"})
