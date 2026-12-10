"""Generative art: each piece is a page of this plugin (pages/<piece>/), and save() keeps a picture a page drew."""

import base64
import re

from kernel import Plugin, capability


class Art(Plugin):
    name = "art"
    description = "Generative art pieces, each a page; a piece's saved pictures go to art/ in the workspace."

    @capability("art", kind="page")
    def save(self, sdk, name: str, png: str) -> str:
        """Save a picture a page drew (a PNG's data: address, from canvas.toDataURL()) as art/<name>.png in the
        workspace, and answer its path."""
        head, _, data = png.partition(",")
        if head != "data:image/png;base64" or not data:
            raise sdk.Failed("png must be a PNG's data: address, from canvas.toDataURL()", "invalid_argument")
        path = "art/" + (re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-") or "piece") + ".png"
        sdk.fs.write_bytes(path, base64.b64decode(data))
        return path
