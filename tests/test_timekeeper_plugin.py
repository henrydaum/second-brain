"""The bundled timekeeper plugin (bundled/plugins/timekeeper): scheduled agent work, on the real
bundled tree and the mock model. Schedules are read from plain words; a due job runs one turn in a
conversation of its own and moves on to its next run; a job is unattended, so what would need
approval is refused (lockdown), never asked.

Plugin tests (see tests/README.md): the timekeeper's main paths end to end. The tick is called the
way its timer calls it (Chain("plugin")), with a "now" in the future instead of a wait.
"""
import datetime
import importlib.util
import json
import textwrap
from pathlib import Path

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

WHEN = Path(__file__).resolve().parent.parent / "bundled" / "plugins" / "timekeeper" / "when.py"

# A front end that records the notices it is sent, and drives turns the way the console does.
DRIVER = '''
    from secondbrain import Plugin, capability

    class Driver(Plugin):
        name = "driver"
        requires = ["agent", "conversations"]

        def on_load(self, sdk):
            self.shown = []

        @capability("driver")
        def ask(self, sdk, text):
            c = sdk.conversations.create("")
            sdk.conversations.act(c, "UserSaid", {"text": text})
            return [e for e in sdk.agent.turn(c)]

        @capability("driver", kind="frontend")
        def show(self, sdk, event):
            self.shown.append(event)

        @capability("driver")
        def notices(self, sdk):
            return self.shown
'''


class Person:
    """Answers approval questions from a list; records each one asked."""
    def __init__(self):
        self.answers, self.asked = [], []

    def __call__(self, dialog):
        self.asked.append(dialog.question)
        return self.answers.pop(0) if self.answers else "no"


def start(tmp_path, monkeypatch, mode):
    paths.relocate(tmp_path / "data")                         # no bundled=: the real bundled plugins load
    paths.ensure_layout()
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": mode, "agent.max_steps": 2})
    folder = paths.WORKSPACE.path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "driver.py").write_text(textwrap.dedent(DRIVER))
    person = Person()
    d = Dispatcher(answerer=person)
    life = Lifecycle(d)
    life.person = person
    life.start()
    return life


@pytest.fixture
def life(tmp_path, logfile, monkeypatch):
    life = start(tmp_path, monkeypatch, "yolo")
    yield life
    life.stop()
    life.dispatcher.close()


@pytest.fixture
def asking(tmp_path, logfile, monkeypatch):
    life = start(tmp_path, monkeypatch, "ask")
    yield life
    life.stop()
    life.dispatcher.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def tick(life, now):
    return life.dispatcher.boxes["timekeeper"].call("own:_tick", [], {"now": now}, Chain("plugin"))   # as the timer does


def jobs(life):
    return call(life, "db.query", "SELECT * FROM timekeeper_jobs ORDER BY id")


def kinds(nodes):
    return [n["kind"] for n in nodes]


def test_schedules_in_plain_words():
    spec = importlib.util.spec_from_file_location("timekeeper_when", WHEN)
    when = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(when)
    now = datetime.datetime(2026, 11, 23, 17, 10)                 # a Monday
    ts = now.timestamp()
    read = lambda text: when.parse(text, now)
    at = lambda text: datetime.datetime.fromtimestamp(when.first_run(read(text), ts))
    assert when.describe(read("every 30m")) == "every 30 minutes" and at("every 30m") == datetime.datetime(2026, 11, 23, 17, 40)
    assert when.describe(read("Every 2h")) == "every 2 hours"
    assert at("every day at 08:00") == datetime.datetime(2026, 11, 24, 8, 0)
    assert at("every monday at 9am") == datetime.datetime(2026, 11, 30, 9, 0)      # today's 09:00 has passed
    assert at("every weekday at 18:00") == datetime.datetime(2026, 11, 23, 18, 0)
    assert at("at 2026-11-24 09:00") == datetime.datetime(2026, 11, 24, 9, 0)
    assert at("at 17:00") == datetime.datetime(2026, 11, 24, 17, 0)                # the next 17:00
    rule = read("every 30m")
    assert when.next_run(rule, ts, ts + 10 * 3600) == ts + 10 * 3600 + 1800 - 0  # missed runs: one catch-up, then on the grid
    assert when.next_run(read("at 2026-11-24 09:00"), ts, ts) is None
    for bad, says in [("tomorrow", "every 30m"), ("every 1m", "5 minutes"), ("every monday", "at what time"),
                      ("at 2020-01-01 09:00", "already passed"), ("every day at 25:00", "not a time")]:
        with pytest.raises(when.ScheduleError, match=says):
            read(bad)


def test_the_model_schedules_and_a_due_job_runs_a_turn_and_advances(life):
    states = {p["name"]: p["state"] for p in life.list()}
    assert states["timekeeper"] == "active", states
    tools = {m["name"] for m in call(life, "kinds.list", "tool")}
    assert {"timekeeper.schedule", "timekeeper.schedules", "timekeeper.unschedule"} <= tools
    args = json.dumps({"prompt": "say morning report ready", "when": "every 30m", "title": "Morning"})
    events = call(life, "driver.ask", "use timekeeper__schedule args " + args)
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert "Scheduled 'Morning': every 30 minutes" in result["result"], result
    [job] = jobs(life)
    assert job["enabled"] == 1 and job["conversation"] is None and job["last_run"] is None
    assert tick(life, job["next_run"] - 1) == []                                    # not due yet
    ran = tick(life, job["next_run"] + 5)
    assert ran == [{"title": "Morning", "result": "morning report ready"}]
    [after] = jobs(life)
    assert after["next_run"] == job["next_run"] + 1800 and after["last_result"] == "morning report ready"
    c = after["conversation"]
    titles = {r["conversation"]: r["title"] for r in call(life, "conversations.list")}
    assert titles[c] == "Scheduled: Morning"
    assert kinds(call(life, "conversations.read", c)) == ["UserSaid", "TurnBegan", "ContextNoted", "ModelSaid", "TurnEnded"]
    note = call(life, "conversations.read", c)[2]["body"]["text"]
    assert "scheduled run of the job 'Morning'" in note                          # the run is told what it is
    notice = [n for n in call(life, "driver.notices") if n["conversation"] == c]
    assert len(notice) == 1 and notice[0]["type"] == "notice" and notice[0]["origin"] == "timekeeper"
    assert notice[0]["text"] == "morning report ready" and notice[0]["title"] == "Scheduled: Morning"
    # the next run uses the same conversation; schedules() shows it all in words
    tick(life, after["next_run"] + 5)
    assert jobs(life)[0]["conversation"] == c
    assert kinds(call(life, "conversations.read", c)).count("TurnEnded") == 2
    listing = call(life, "timekeeper.schedules")
    assert listing.startswith("1. Morning - every 30 minutes\n   does: say morning report ready\n   next: ")
    assert "morning report ready" in listing.splitlines()[-1] and c not in listing
    # a one-time job runs once and is then done
    call(life, "timekeeper.schedule", "say once only", "at 23:59", "Once")
    once = jobs(life)[1]
    tick(life, once["next_run"] + 1)
    once = jobs(life)[1]
    assert once["enabled"] == 0 and once["next_run"] is None and once["last_result"] == "once only"
    assert "2. Once - at " in call(life, "timekeeper.schedules") and "done: a one-time job" in call(life, "timekeeper.schedules")
    assert tick(life, once["last_run"] + 86400 * 400) == [{"title": "Morning", "result": "morning report ready"}]


def test_a_job_is_refused_approvals_instead_of_asking(asking):
    command = json.dumps({"command": ["python3", "-c", "print(41 + 1)"]})
    call(asking, "timekeeper.schedule", "use tools__run_command args " + command, "every 2h", "Sum")
    [job] = jobs(asking)
    tick(asking, job["next_run"] + 1)
    [job] = jobs(asking)
    answered = [n for n in call(asking, "conversations.read", job["conversation"]) if n["kind"] == "ToolAnswered"]
    assert answered and answered[0]["body"]["error"].startswith("refused:") and "lockdown" in answered[0]["body"]["error"]
    assert not [q for q in asking.person.asked if "python3" in q.detail]           # never put to the person
    assert job["last_result"] and job["next_run"] > job["last_run"]


def test_unschedule_by_number_or_title(life):
    for title in ("Inbox digest", "Inbox cleanup", "Build check"):
        call(life, "timekeeper.schedule", "say hi", "every day at 08:00", title)
    with pytest.raises(Failed, match="already exists"):
        call(life, "timekeeper.schedule", "say hi", "every 2h", "build check")
    with pytest.raises(Failed, match="could be 'Inbox digest', 'Inbox cleanup'"):
        call(life, "timekeeper.unschedule", "inbox")
    with pytest.raises(Failed, match="no job 7; schedules\\(\\) numbers them 1 to 3"):
        call(life, "timekeeper.unschedule", "7")
    assert call(life, "timekeeper.unschedule", "2") == "Unscheduled 'Inbox cleanup' (every day at 08:00)."
    assert call(life, "timekeeper.unschedule", "build") == "Unscheduled 'Build check' (every day at 08:00)."
    assert [j["title"] for j in jobs(life)] == ["Inbox digest"]
    with pytest.raises(Failed, match="cannot read the schedule 'whenever'"):
        call(life, "timekeeper.schedule", "say hi", "whenever")
    call(life, "timekeeper.unschedule", "1")
    assert call(life, "timekeeper.schedules") == "Nothing is scheduled."
