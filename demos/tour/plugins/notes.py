"""A plugin with a policy of its own: the floor runs delete_policy before
delete, in this plugin, read-only, and treats its answer like a built-in's."""
from secondbrain import Plugin, capability, policy


class Notes(Plugin):
    name = "notes"
    description = "Keeps notes; deleting one is judged by the plugin's own policy."

    @capability("notes", label="delete a note")
    def delete(self, sdk, path: str) -> str:
        """Delete a note (pretend)."""
        return f"deleted {path}"

    @policy("notes.delete")
    def delete_policy(self, sdk, request):
        """Drafts go freely; other notes ask, folder by folder; .keep files never.
        request["standing"] is what you always allow or always deny for
        notes.delete ({"allow": [...], "deny": [...]}): a folder always allowed
        goes freely (the floor itself refuses a folder always denied)."""
        path = request["args"]["path"]
        if path.endswith(".keep"):
            return sdk.never("notes ending in .keep are never deleted")
        folder = path.rsplit("/", 1)[0] if "/" in path else "."
        if folder == "drafts" or folder in request["standing"]["allow"]:
            return None
        return sdk.ask("Delete a note", f"{path} is not a draft", grant=[folder])
