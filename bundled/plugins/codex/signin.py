"""Signing in to ChatGPT for Codex: the addresses, and the pure helpers.

Pure: no SDK. The sign-in is OpenAI's device code, as the Codex CLI does it (codex login --device-auth):

  1. POST USER_CODE {client_id}: a user_code to show the person, a device_auth_id and a polling interval.
  2. The person opens DEVICE_PAGE, anywhere they like, and types the code.
  3. POST POLL {device_auth_id, user_code} every interval: 403 or 404 until they have, then
     {authorization_code, code_verifier}.
  4. POST TOKEN (a form): grant_type authorization_code, with REDIRECT and the code_verifier, gives
     {access_token, refresh_token, id_token, expires_in}.

The access token is renewed with grant_type refresh_token at TOKEN. OpenAI may send a new refresh token
then: the old one stops working, so two renewals must never run at once.

The client id is the Codex CLI's own, and every address here is OpenAI's private one: none is documented,
and any may change (KNOWN_ISSUES.md).
"""

import base64
import json
import urllib.parse

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
ISSUER = "https://auth.openai.com"
USER_CODE = f"{ISSUER}/api/accounts/deviceauth/usercode"
POLL = f"{ISSUER}/api/accounts/deviceauth/token"
TOKEN = f"{ISSUER}/oauth/token"
REDIRECT = f"{ISSUER}/deviceauth/callback"
DEVICE_PAGE = f"{ISSUER}/codex/device"
HOSTS = ["auth.openai.com", "chatgpt.com"]        # every site the plugin reaches
RENEW_EARLY = 120                                  # seconds before the access token runs out that it is renewed
AUTH_CLAIM = "https://api.openai.com/auth"         # where the tokens keep the account and the plan
PROFILE_CLAIM = "https://api.openai.com/profile"   # ...and the email


def claims(token):
    """The claims of a JWT, read without checking its signature (only OpenAI's servers need to); {} when it is
    not one."""
    try:
        part = str(token).split(".")[1]
        value = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def form(values):
    """A form body (application/x-www-form-urlencoded) of the values that are set."""
    return urllib.parse.urlencode({k: v for k, v in values.items() if v not in (None, "")})


def expires_at(state):
    """When the access token runs out, in seconds since 1970: its own exp, else what the token answer said;
    0 when neither is known."""
    exp = claims(state.get("access_token") or "").get("exp")
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        return float(exp)
    at = state.get("expires_at")
    return float(at) if isinstance(at, (int, float)) and not isinstance(at, bool) else 0.0


def expiring(state, now):
    """Whether the access token should be renewed before it is used: it runs out within RENEW_EARLY seconds, or
    nobody knows when it does."""
    at = expires_at(state)
    return not at or at <= now + RENEW_EARLY


def account(state):
    """The ChatGPT account the tokens belong to, for the ChatGPT-Account-ID header; "" when they name none."""
    for token in (state.get("access_token"), state.get("id_token")):
        found = (claims(token or "").get(AUTH_CLAIM) or {}).get("chatgpt_account_id")
        if isinstance(found, str) and found:
            return found
    return ""


def who(state):
    """(email, plan) of the person signed in, for people to read; either "" when the tokens do not say."""
    email = plan = ""
    for token in (state.get("id_token"), state.get("access_token")):
        c = claims(token or "")
        email = email or str(c.get("email") or (c.get(PROFILE_CLAIM) or {}).get("email") or "")
        plan = plan or str((c.get(AUTH_CLAIM) or {}).get("chatgpt_plan_type") or "")
    return email, plan.replace("_", " ").title()


def kept(answer, before, now):
    """The state to keep from a token answer: its tokens, with the refresh and id tokens from before where the
    answer sends none.

    Args:
        answer: The token endpoint's JSON body.
        before: The state kept until now ({} at a first sign-in).
        now: The time, in seconds since 1970.

    Returns:
        {"access_token", "refresh_token", "id_token", "expires_at", "renewed"}.
    """
    expires = answer.get("expires_in")
    return {"access_token": str(answer.get("access_token") or ""),
            "refresh_token": str(answer.get("refresh_token") or before.get("refresh_token") or ""),
            "id_token": str(answer.get("id_token") or before.get("id_token") or ""),
            "expires_at": now + float(expires) if isinstance(expires, (int, float)) and not isinstance(expires, bool)
            else 0.0,
            "renewed": now}
