"""Offers the approval mode "auto": it says yes, no, or leaves it to the person."""
from secondbrain import Plugin, approval_mode


class Automode(Plugin):
    name = "automode"
    description = "An approval mode that decides the easy cases itself."

    @approval_mode("auto")
    def auto(self, sdk, question: dict):
        """Yes to writing in an 'outbox' folder; no to 'secret' and to rm; ask about the rest."""
        words = str(question.get("args", {})) + " " + str(question.get("detail", ""))
        if "secret" in words:
            return False
        argv = question.get("args", {}).get("argv", "")
        if question.get("capability") == "proc" and "rm" in (argv if isinstance(argv, list) else str(argv).split()):
            return False
        if question.get("call") == "fs.write" and "/outbox/" in str(question["args"].get("path", "")):
            return True
        return None
