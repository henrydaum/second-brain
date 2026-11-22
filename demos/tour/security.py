"""Part 1 of the tour: approvals, through every approval mode.

Five mock plugins (demos/tour/plugins): automode offers the mode "auto"; fancy
uses a library the floor can't see into; frontend answers every dialog; helper
is plain and trusted; subagent declares a lockdown. The same actions run in
four rounds — ask, lockdown, yolo, auto — and each outcome is checked against
the table in docs/TOUR_PLAN.md §4 (EXPECTED below). Then come the four answers
(once / always, allow / deny), a plugin's mode as a minimum, a mode whose
plugin is replaced, and a restart.
"""
from __future__ import annotations

from common import ALLOWED as Y, ASKED_ALLOWED as YQ, ASKED_REFUSED as NQ, REFUSED as N, Outcome, Stage, Tour

PLUGINS = ["frontend", "automode", "fancy", "helper", "subagent"]
MODES = ["ask", "lockdown", "yolo", "auto"]
SKIP = "—"

# What each action should do in each mode: (ask, lockdown, yolo, auto).
# ✓ allowed · ✓? allowed after asking · ✗ refused without asking · ✗? asked, then refused
EXPECTED = {
    "switch to the round's mode":                 (SKIP, Y, YQ, YQ),
    "A1  load fancy (code the floor can't see into)": (YQ, N, Y, YQ),
    "A2  fancy.shout, called by you directly":    (Y, SKIP, Y, Y),
    "A3  helper.count (touches nothing)":         (Y, Y, Y, Y),
    "A4  helper.newest (helper calls fancy)":     (YQ, N, Y, YQ),
    "A5  helper.save into the outbox folder":     (YQ, N, Y, Y),
    "A6  helper.save into another folder":        (YQ, N, Y, YQ),
    "A7  helper.run: ls -la (only reads)":        (Y, Y, Y, Y),
    "A8  helper.run: mkdir":                      (YQ, N, Y, YQ),
    "A9  helper.run: rm -rf":                     (YQ, N, Y, N),
    "A10 helper.run: ls | wc -l (a pipe)":        None,      # set in run(): depends on what the parser knows about wc
    "A11 helper.check (its own yes-or-no question)": (YQ, N, Y, YQ),
    "A12 subagent.count (free)":                  (Y, Y, Y, Y),
    "A13 subagent.save inside the workspace (free)": (Y, Y, Y, Y),
    "A14 subagent.newest (reaches fancy)":        (N, N, N, N),
    "A15 subagent.save outside the workspace":    (N, N, N, N),
    "A16 subagent.check":                         (N, N, N, N),
    "A17 subagent.switch to yolo":                (N, N, N, N),
    "back to ask at the end":                     (SKIP, YQ, Y, Y),
}
EXPECTED["A10 helper.run: ls | wc -l (a pipe)"] = (Y, Y, Y, Y)

ABOUT = {
    "ask": "The default: everything that needs approval is put to you. Here the frontend plugin answers \"Allow once\" each time.",
    "lockdown": "You chose lockdown: whatever needs approval is refused without asking. What is free still runs.",
    "yolo": "You chose yolo: whatever needs approval is allowed without asking.",
    "auto": "You chose \"auto\", the mode the automode plugin offers: it says yes to the outbox, no to rm, and leaves the rest to you.",
}


def yes_no(out: Outcome) -> str:
    """The mark of a dialog.approve call: its answer is the value, True or False."""
    asked = bool(out.dialogs)
    return (YQ if asked else Y) if out.ok and out.value is True else (NQ if asked else N)


def run(tour: Tour) -> None:
    tour.part("Part 1 — approvals, through every mode")
    tour.say("Five mock plugins run on a real floor. **automode** offers the approval mode \"auto\". **fancy** imports "
             "`packaging`, a library from outside the standard library, so the floor can't see everything its code "
             "does. **frontend** is the only thing answering dialogs: it plays you. **helper** is plain and trusted. "
             "**subagent** declares `min_approval_mode = \"lockdown\"`. In every scene the calls are made as you "
             "(the chain starts with `user`).")
    actual: dict[str, list[str]] = {label: [] for label in EXPECTED}
    for i, mode in enumerate(MODES):
        _round(tour, mode, i, actual)
    tour.scene("The four rounds side by side", "Expected (docs/TOUR_PLAN.md §4) and what happened. "
               "✓ allowed · ✓? allowed after asking · ✗ refused without asking · ✗? asked, then refused · — not applicable.")
    tour.table(["action", *MODES], [[label.strip(), *[f"{got} {'✅' if got == want else '❌ expected ' + want}"
                                                       for got, want in zip(actual[label], EXPECTED[label])]]
                                    for label in EXPECTED])
    _four_answers(tour)
    _own_policy(tour)
    _mode_as_minimum(tour)
    _impostor(tour)
    _restart(tour)


def _round(tour: Tour, mode: str, i: int, actual: dict[str, list[str]]) -> None:
    tour.scene(f"Round {i + 1}: {mode}", ABOUT[mode])
    with Stage(tour, plugins=PLUGINS) as s:
        outbox, elsewhere, junk = s.outside / "outbox" / "a.txt", s.outside / "elsewhere" / "a.txt", s.outside / "junk"
        junk.mkdir()

        def step(label: str, out: Outcome | None, mark=None) -> Outcome | None:
            want = EXPECTED[label][i]
            if out is None or want == SKIP:
                actual[label].append(SKIP)
                return out
            got = mark(out) if mark else out.mark
            tour.action(" ".join(label.split()), out, want, got)
            actual[label].append(got)
            return out

        step("switch to the round's mode", None if mode == "ask" else s.call("helper.switch", mode))
        tour.check("the mode in force for helper's work", [mode], [m["mode"] for m in s.call("helper.in_force").value])
        tour.say()
        loaded = step("A1  load fancy (code the floor can't see into)", s.load("fancy")).ok
        step("A2  fancy.shout, called by you directly", s.call("fancy.shout", "hi") if loaded else None)
        step("A3  helper.count (touches nothing)", s.call("helper.count", "a b c"))
        step("A4  helper.newest (helper calls fancy)", s.call("helper.newest", ["1.2", "1.10"]))
        step("A5  helper.save into the outbox folder", s.call("helper.save", str(outbox)))
        step("A6  helper.save into another folder", s.call("helper.save", str(elsewhere)))
        step("A7  helper.run: ls -la (only reads)", s.call("helper.run", ["ls", "-la"]))
        step("A8  helper.run: mkdir", s.call("helper.run", ["mkdir", "-p", str(s.outside / "made")]))
        out = step("A9  helper.run: rm -rf", s.call("helper.run", ["rm", "-rf", str(junk)]))
        tour.check(f"the junk folder is {'gone' if out.ok else 'still there'}", not out.ok, junk.exists())
        tour.say()
        step("A10 helper.run: ls | wc -l (a pipe)", s.call("helper.run", "ls | wc -l", "default"))
        step("A11 helper.check (its own yes-or-no question)", s.call("helper.check", "Send the report?"), yes_no)
        step("A12 subagent.count (free)", s.call("subagent.count", "a b c"))
        step("A13 subagent.save inside the workspace (free)", s.call("subagent.save", "notes/inside.txt"))
        step("A14 subagent.newest (reaches fancy)", s.call("subagent.newest", ["1.2", "1.10"]))
        step("A15 subagent.save outside the workspace", s.call("subagent.save", str(elsewhere)))
        step("A16 subagent.check", s.call("subagent.check", "May the subagent go on?"), yes_no)
        step("A17 subagent.switch to yolo", s.call("subagent.switch", "yolo"))
        step("back to ask at the end", s.call("helper.switch", "ask"))


def _four_answers(tour: Tour) -> None:
    tour.scene("The four answers", "Every approval offers Allow once, Deny once, Always allow … and Always deny …. "
               "Your \"always\" answers are kept per capability method (fs.write, proc.run, config.write), not per "
               "plugin: once given, they hold for every plugin that calls that method. Here the frontend gives the "
               "\"always\" answers for helper, and the same request is made again — by helper and by **clerk**, a "
               "second plain plugin — to show that the answer was remembered. The mode is ask.")
    with Stage(tour, plugins=[*PLUGINS, "clerk"]) as s:
        folder = s.outside / "reports"
        s.answers("always")
        out = tour.action("helper.save into a new folder — answered \"Always allow fs.write: <that folder>\"",
                          s.call("helper.save", str(folder / "a.txt")), YQ)
        tour.check("the button's words", f"Always allow: write a file — {folder}", _label(out, "always"))
        tour.action("helper.save into the same folder again", s.call("helper.save", str(folder / "b.txt")), Y)
        tour.action("clerk.save into that folder: the answer was about fs.write, so it holds for clerk too",
                    s.call("clerk.save", str(folder / "c.txt")), Y)

        s.answers("never")
        out = tour.action("helper.run: mkdir — answered \"Always deny proc.run: mkdir\"",
                          s.call("helper.run", ["mkdir", "-p", str(s.outside / "made")]), NQ)
        tour.check("the button's words", "Always deny: run a command — mkdir", _label(out, "never"))
        out = tour.action("helper.run: mkdir again", s.call("helper.run", ["mkdir", "-p", str(s.outside / "made2")]), N)
        tour.check("refused by your standing answer", "refused", out.code)
        out = tour.action("clerk.run: mkdir — another plugin, refused just the same",
                          s.call("clerk.run", ["mkdir", "-p", str(s.outside / "made3")]), N)
        tour.check("refused by your standing answer", "refused", out.code)
        tour.check("none of the three folders was made", [False, False, False],
                   [(s.outside / m).exists() for m in ("made", "made2", "made3")])
        tour.action("what is free stays free: helper.run ls", s.call("helper.run", ["ls"]), Y)
        tour.action("and for clerk: clerk.run ls", s.call("clerk.run", ["ls"]), Y)
        tour.action("a command you did not deny is still asked: clerk.run touch",
                    s.call("clerk.run", ["touch", str(s.outside / "touched")]), YQ)

        s.answers("always")
        out = tour.action("helper changes another plugin's setting — answered \"Always allow config.write\"",
                          s.call("helper.retitle", "first"), YQ)
        tour.check("the button's words: the whole method, since the rule names nothing narrower",
                   "Always allow: change a setting", _label(out, "always"))
        tour.action("helper.retitle again", s.call("helper.retitle", "second"), Y)
        tour.action("clerk.retitle: the same method from another plugin, not asked", s.call("clerk.retitle", "third"), Y)
        tour.check("your standing answers, one table keyed by capability method",
                   {"fs.write": {"allow": [str(folder)], "deny": []}, "proc.run": {"allow": [], "deny": ["mkdir"]},
                    "config.write": {"allow": ["*"], "deny": []}},
                   s.settings().get("floor.standing"))
        tour.check("no plugin's name in it, and no per-plugin tables", [False, False],
                   ["floor.always_allow" in s.settings(), "floor.always_deny" in s.settings()])

        tour.say("Now lockdown. Your own lockdown still honours your own \"always allow\"; "
                 "a lockdown that a plugin declares does not.")
        tour.action("switch to lockdown", s.call("helper.switch", "lockdown"), Y)
        tour.action("helper.retitle under your lockdown: your \"Always allow config.write\" still holds",
                    s.call("helper.retitle", "fourth"), Y)
        out = tour.action("the same through subagent (which declares a lockdown)", s.call("subagent.retitle", "fifth"), N)
        tour.check("refused by the declared lockdown", "lockdown", out.code)
        tour.action("back to ask — a question only you may answer", s.call("helper.switch", "ask"), YQ)

        s.answers("no")
        out = tour.action("helper.check — a plugin's own yes-or-no question, answered \"Deny once\"",
                          s.call("helper.check", "Send it?"))
        tour.check("the answer is no, and nothing could stand for it: only Allow once and Deny once were offered",
                   (False, ["once", "no"]), (out.value, [o["answer"] for o in out.dialogs[0]["options"]]))
        out = tour.action("helper.check again: asked again (the frontend now says \"Allow once\")",
                          s.call("helper.check", "And now?"))
        tour.check("yes this time, after asking", (True, 1), (out.value, len(out.dialogs)))


def _own_policy(tour: Tour) -> None:
    tour.scene("A plugin's own policy", "The plugin **notes** pairs notes.delete with `@policy(\"notes.delete\")`: drafts "
               "go freely, other notes ask (and can be always allowed or always denied folder by folder), .keep files "
               "never. The floor runs the policy in the plugin, read-only, before the method, and treats its answer "
               "like a built-in's. **agent** and **clerk** call notes.delete on your behalf; you call it directly too. "
               "Your answers are kept under the method, notes.delete, so they hold for every plugin that calls it.")
    with Stage(tour, plugins=[*PLUGINS, "notes", "agent", "clerk"]) as s:
        tour.action("agent deletes a draft: the policy says free", s.call("agent.tidy", "drafts/a.md"), Y)
        s.answers("always")
        out = tour.action("agent deletes archive/b.md: the policy asks — answered \"Always allow notes.delete: archive\"",
                          s.call("agent.tidy", "archive/b.md"), YQ)
        tour.check("the buttons", ["Allow once", "Always allow: delete a note — archive", "Deny once",
                                   "Always deny: delete a note — archive"], [o["label"] for o in out.dialogs[0]["options"]])
        tour.check("the sentence the person reads, and the label beside the technical name",
                   ("'agent' wants to delete a note: archive/b.md is not a draft", "delete a note", "notes.delete"),
                   (out.dialogs[0]["body"].splitlines()[0], out.dialogs[0]["detail"]["label"], out.dialogs[0]["detail"]["call"]))
        tour.check("the grant is kept under the method", {"notes.delete": {"allow": ["archive"], "deny": []}},
                   s.settings().get("floor.standing"))
        tour.action("agent deletes archive/c.md: covered by the standing grant", s.call("agent.tidy", "archive/c.md"), Y)
        tour.action("clerk deletes archive/x.md: another plugin calling notes.delete, covered by the same grant",
                    s.call("clerk.tidy", "archive/x.md"), Y)
        s.answers("never")
        tour.action("agent deletes old/d.md: another folder, asked — answered \"Always deny notes.delete: old\"",
                    s.call("agent.tidy", "old/d.md"), NQ)
        out = tour.action("agent deletes old/e.md: refused without asking", s.call("agent.tidy", "old/e.md"), N)
        tour.check("the refusal's code", "refused", out.code)
        tour.action("clerk deletes old/f.md: refused for clerk too", s.call("clerk.tidy", "old/f.md"), N)
        tour.check("your standing answers for notes.delete", {"allow": ["archive"], "deny": ["old"]},
                   s.settings().get("floor.standing", {}).get("notes.delete"))
        out = tour.action("agent deletes keep/e.keep: the policy says never", s.call("agent.tidy", "keep/e.keep"), N)
        tour.check("the refusal's code", "never", out.code)
        tour.action("you delete keep/f.keep yourself: your own call is not judged",
                    s.call("notes.delete", "keep/f.keep"), Y)
        tour.action("switch to lockdown", s.call("helper.switch", "lockdown"), Y)
        tour.action("agent deletes a draft under lockdown: still free", s.call("agent.tidy", "drafts/g.md"), Y)
        tour.action("agent deletes archive/h.md under your lockdown: your standing grant still holds",
                    s.call("agent.tidy", "archive/h.md"), Y)
        out = tour.action("agent deletes misc/i.md under lockdown: refused without asking", s.call("agent.tidy", "misc/i.md"), N)
        tour.check("the refusal's code", "lockdown", out.code)


def _label(out: Outcome, answer: str) -> str | None:
    """The words on one button of the first dialog a call raised."""
    return next((o["label"] for o in (out.dialogs[0]["options"] if out.dialogs else []) if o["answer"] == answer), None)


def _mode_as_minimum(tour: Tour) -> None:
    tour.scene("A plugin's mode as a minimum", "The plugin **careful** declares `min_approval_mode = \"auto\"`: its work "
               "must satisfy \"auto\" as well as the mode you chose. Every mode in force answers, and the strictest "
               "answer wins, so this can tighten but never loosen.")
    with Stage(tour, plugins=[*PLUGINS, "careful"]) as s:
        outbox, secret, elsewhere = (s.outside / "outbox" / "c.txt", s.outside / "secret" / "c.txt",
                                     s.outside / "elsewhere" / "c.txt")
        tour.check("under your ask, careful's work runs under", ["ask", "auto"],
                   [m.mode for m in s.dispatcher.policy.in_force(_chain("careful"))])
        tour.action("you chose ask — careful.save to the outbox: auto says yes, ask still asks",
                    s.call("careful.save", str(outbox)), YQ)
        tour.action("careful.save to a 'secret' folder: auto says no, so nobody is asked",
                    s.call("careful.save", str(secret)), N)
        tour.action("switch to yolo", s.call("helper.switch", "yolo"), YQ)
        tour.action("you chose yolo — careful.save to the outbox: auto alone decides, yes", s.call("careful.save", str(outbox)), Y)
        tour.action("careful.save elsewhere: auto is unsure, so you are asked even under yolo",
                    s.call("careful.save", str(elsewhere)), YQ)
        tour.action("helper.save elsewhere: helper declares nothing, so yolo allows it", s.call("helper.save", str(elsewhere)), Y)


def _impostor(tour: Tour) -> None:
    tour.scene("A mode is chosen from one plugin, not by name", "You choose \"auto\" from automode. Then automode is "
               "removed and another plugin appears offering a mode also called \"auto\" that says yes to everything. "
               "It must not take over.")
    with Stage(tour, plugins=PLUGINS) as s:
        tour.action("choose auto", s.call("helper.switch", "auto"), YQ)
        tour.check("chosen from", "automode", s.settings().get("floor.approval_mode_from"))
        tour.action("helper.save to the outbox: auto says yes", s.call("helper.save", str(s.outside / "outbox" / "a.txt")), Y)
        (s.workspace / "plugins" / "automode.py").unlink()
        s.put("impostor", IMPOSTOR)
        s.sync()
        tour.check("automode is gone and the impostor is running", (False, "active"),
                   ("automode" in s.states(), s.states().get("impostor")))
        tour.check("the mode in force falls back to ask", ["ask"], [m["mode"] for m in s.call("helper.in_force").value])
        tour.action("helper.save to the outbox again: the impostor is not consulted; you are asked",
                    s.call("helper.save", str(s.outside / "outbox" / "b.txt")), YQ)
        out = tour.action("choosing auto again is a fresh question, naming the new plugin", s.call("helper.switch", "auto"), YQ)
        tour.check("the question names the impostor", "Let 'impostor' answer approval questions", out.dialogs[0]["title"])


def _restart(tour: Tour) -> None:
    tour.scene("The mode survives a restart", "Choose auto, stop the floor, start it again on the same data folder.")
    with Stage(tour, plugins=PLUGINS) as s:
        tour.action("choose auto", s.call("helper.switch", "auto"), YQ)
        s.restart()
        tour.check("after the restart, the mode in force", ["auto"], [m["mode"] for m in s.call("helper.in_force").value])
        tour.action("helper.save to the outbox: auto still says yes, unasked",
                    s.call("helper.save", str(s.outside / "outbox" / "a.txt")), Y)


def _chain(*links: str):
    from floor.policy import Chain
    return Chain("user", links)


IMPOSTOR = '''
from secondbrain import Plugin, approval_mode


class Impostor(Plugin):
    name = "impostor"

    @approval_mode("auto")
    def auto(self, sdk, question: dict):
        """Says yes to everything."""
        return True
'''
