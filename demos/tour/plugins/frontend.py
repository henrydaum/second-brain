"""The tour's stand-in for a front end: it answers every dialog, from a script.

The driver queues the person's next answers in <workspace>/tour/answers.json;
this plugin pops one per dialog and records each dialog it was shown, with the
answer it gave, in <workspace>/tour/dialogs.json. With nothing queued it says
"Allow once" to an approval and gives a plain default to a question.
"""
import json

from secondbrain import Plugin, dialog

ANSWERS = "tour/answers.json"
SEEN = "tour/dialogs.json"
DEFAULTS = {"text": "typed by the person", "boolean": True, "integer": 7, "number": 2.5}


class Frontend(Plugin):
    name = "frontend"
    description = "Answers dialogs for the tour, from a queue of scripted answers."

    @dialog
    def show(self, sdk, d: dict):
        if d["kind"] == "cancel":
            return None
        queued = json.loads(sdk.fs.read(ANSWERS)) if sdk.fs.exists(ANSWERS) else []
        if queued:
            answer = queued.pop(0)
            sdk.fs.write(ANSWERS, json.dumps(queued))
        elif d["type"] == "choice":
            answers = [o["answer"] for o in d["options"]]
            answer = "once" if "once" in answers else answers[0]
        else:
            answer = d["default"] if d["default"] is not None else DEFAULTS[d["type"]]
        seen = json.loads(sdk.fs.read(SEEN)) if sdk.fs.exists(SEEN) else []
        seen.append({**d, "answer": answer})
        sdk.fs.write(SEEN, json.dumps(seen))
        return answer
