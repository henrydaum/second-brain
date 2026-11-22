"""Uses a library from outside the standard library, so the floor can't see
everything this code does: loading it, and every call another plugin makes
into it, needs approval — the plain method as much as the one using the library."""
from packaging.version import Version

from secondbrain import Plugin, capability


class Fancy(Plugin):
    name = "fancy"
    description = "Compares version numbers with the 'packaging' library."

    @capability("fancy")
    def newer(self, sdk, a: str, b: str) -> str:
        """The newer of two version strings ('1.10' beats '1.2')."""
        return a if Version(a) >= Version(b) else b

    @capability("fancy")
    def shout(self, sdk, text: str) -> str:
        """The text in capitals. Uses no library at all."""
        return text.upper() + "!"
