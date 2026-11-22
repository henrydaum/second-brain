"""For the SDK tour: a plugin with settings of its own, one of them a secret.

A setting whose name starts with 'secret_' is a credential. Only this plugin
may see its real value; everyone else sees a stand-in ("<secret:...>").
"""
from secondbrain import Plugin, capability


class TourVault(Plugin):
    name = "tour_vault"
    description = "Owns a greeting and a secret token, for the SDK tour."
    settings = {
        "greeting": {"default": "hello", "description": "A setting anyone may read."},
        "secret_token": {"default": "", "description": "A credential: only tour_vault may see its value."},
    }

    @capability("tour_vault")
    def everything(self, sdk) -> dict:
        """All of this plugin's own settings, as the SDK shows them to it."""
        return sdk.config.read()

    @capability("tour_vault")
    def greet(self, sdk, greeting: str) -> str:
        """Change this plugin's own setting, and read it back."""
        sdk.config.write("greeting", greeting)
        return sdk.config.read("greeting")

    @capability("tour_vault")
    def token_is(self, sdk, guess: str) -> bool:
        """Reveal the secret to itself and say whether 'guess' is right (the value never leaves)."""
        return sdk.secrets.reveal("secret_token") == guess

    @capability("tour_vault")
    def sign_in(self, sdk, url: str) -> int:
        """Send the secret's stand-in in a header; the floor swaps in the real
        value on the way out. Answers the server's status (200: it accepted the token)."""
        token = sdk.config.read("secret_token")
        return sdk.net.http(url, method="POST", headers={"Authorization": "Bearer " + token})["status"]

    @capability("tour_vault")
    def looks_at(self, sdk, thing: object) -> str:
        """What kind of thing was handed over — used to show that another plugin's
        handle arrives here as a reference, never as the object itself."""
        return type(thing).__name__
