"""Signing in to an MCP server with OAuth, as MCP's authorization spec has it. Pure: no SDK; plugin.py makes the
requests and keeps what they give.

The steps, each a function here:
  1. Where the server says its sign-in is: the resource_metadata address in its 401's WWW-Authenticate header,
     or the protected-resource document at the well-known address (RFC 9728); that names the authorization
     server, whose own document (RFC 8414, or OpenID's) names its endpoints.
  2. A client: one the person uploaded (a provider's credentials file, Google's {"installed": {...}} as it is),
     or one registered on the spot, when the server allows that (RFC 7591).
  3. The sign-in link, with PKCE (S256) and a random state; the browser comes back to the redirect address with
     ?code=...&state=..., or the person pastes that address.
  4. The code, and later the refresh token, traded for an access token at the token endpoint.
"""

import base64
import hashlib
import re
import secrets
import urllib.parse

GOOGLE = "accounts.google.com"       # Google's sign-in: asked for offline access, or it gives no refresh token


def pkce():
    """A PKCE pair: (verifier, its S256 challenge)."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def challenge(header, name):
    """One parameter of a 401's WWW-Authenticate header (resource_metadata, scope), or ""."""
    found = re.search(name + r'="([^"]*)"', header or "")
    return found.group(1) if found else ""


def well_known(url, name):
    """Where a document about url lives: /.well-known/<name> put before url's path, then at the root alone."""
    parts = urllib.parse.urlsplit(url)
    root, path = f"{parts.scheme}://{parts.netloc}", parts.path.rstrip("/")
    return [f"{root}/.well-known/{name}{path}"] + ([f"{root}/.well-known/{name}"] if path else [])


def client_of(value):
    """An uploaded OAuth client as {client_id, client_secret, auth_uri, token_uri}: a provider's credentials file
    ({"installed": {...}} or {"web": {...}}), or those fields themselves. None when there is no client_id."""
    if isinstance(value, dict) and "client_id" not in value and len(value) == 1:
        value = next(iter(value.values()))
    if not isinstance(value, dict) or not value.get("client_id"):
        return None
    return {k: str(value.get(k) or "") for k in ("client_id", "client_secret", "auth_uri", "token_uri")}


def scopes_of(value):
    """Scopes as a list, from a list or one space-separated string."""
    if isinstance(value, str):
        return value.split()
    return [str(s) for s in value] if isinstance(value, list) else []


def sign_in_url(endpoint, client_id, redirect, state, code_challenge, scopes, resource):
    """The address the person opens to sign in."""
    query = {"response_type": "code", "client_id": client_id, "redirect_uri": redirect, "state": state,
             "code_challenge": code_challenge, "code_challenge_method": "S256"}
    if scopes:
        query["scope"] = " ".join(scopes)
    if urllib.parse.urlsplit(endpoint).hostname == GOOGLE:
        query.update(access_type="offline", prompt="consent")    # a refresh token, every time
    if resource:
        query["resource"] = resource                              # RFC 8707 (never for Google's: plugin.py)
    return endpoint + ("&" if "?" in endpoint else "?") + urllib.parse.urlencode(query)


def answer_of(address):
    """What the sign-in came back with, from the address the browser reached (pasted whole, or only its
    ?code=...&state=... part): {code, state} or {error, error_description}, as the query has them."""
    text = str(address or "").strip()
    query = urllib.parse.urlsplit(text).query if "://" in text else text.partition("?")[2] or text
    return {k: v[0] for k, v in urllib.parse.parse_qs(query).items()}


def form(fields):
    """A form body for the token endpoint, empty fields left out."""
    return urllib.parse.urlencode({k: v for k, v in fields.items() if v})
