"""Schedules in plain words: parse them, say them back, and work out when they next fall due.

Pure: no SDK, no clock of its own - the caller hands in "now". Times are the computer's local time.

    every 30m, every 2h, every 90 minutes, every hour, every 3 days
    every day at 08:00, every weekday at 9am, every monday at 09:00
    at 2026-11-24 09:00   (once)
    at 17:30              (once: the next time the clock shows 17:30)
"""

import datetime
import re

MIN_MINUTES = 5                      # the shortest interval: an unattended model call more often than this is a mistake
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
UNITS = {"m": 1, "min": 1, "mins": 1, "minute": 1, "minutes": 1,
         "h": 60, "hr": 60, "hrs": 60, "hour": 60, "hours": 60,
         "d": 1440, "day": 1440, "days": 1440}
ACCEPTED = ('"every 30m", "every 2h", "every day at 08:00", "every weekday at 09:00", '
            '"every monday at 09:00", "at 2026-11-24 09:00" (once) or "at 17:30" (once, the next 17:30)')

EVERY = re.compile(r"^every\s+(?:(\d+)\s*)?([a-z]+)$")
AT_DAY = re.compile(r"^every\s+([a-z]+)\s+at\s+(.+)$")
AT_DATE = re.compile(r"^at\s+(\d{4})-(\d{1,2})-(\d{1,2})(?:\s+|t)(.+)$")
AT_TIME = re.compile(r"^at\s+(.+)$")
CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$")


class ScheduleError(ValueError):
    """A schedule that cannot be read; the message says what is accepted."""


def parse(text, now):
    """A schedule's words as a rule dict.

    Args:
        text: The words, e.g. "every day at 08:00".
        now: The local datetime to resolve "at 17:30" against.

    Returns:
        {"kind": "every", "minutes"} | {"kind": "daily", "days": [0..6], "hour", "minute"} |
        {"kind": "once", "at": epoch seconds}. Raises ScheduleError.
    """
    words = " ".join(str(text or "").lower().replace(",", " ").split())
    if not words:
        raise ScheduleError("say when it should run: " + ACCEPTED)
    m = AT_DAY.match(words)
    if m:
        days = _days(m.group(1))
        if days is None:
            raise ScheduleError(f"{m.group(1)!r} is not a day; write every day, every weekday or a day's name "
                                f"(every monday at 09:00)")
        hour, minute = _clock(m.group(2))
        return {"kind": "daily", "days": days, "hour": hour, "minute": minute}
    m = EVERY.match(words)
    if m:
        count = int(m.group(1) or 1)
        if m.group(2) not in UNITS:
            if _days(m.group(2)) is not None:
                raise ScheduleError(f"say at what time: every {m.group(2)} at 09:00")
            raise ScheduleError(f"{m.group(2)!r} is not a unit; write minutes (m), hours (h) or days: every 30m, every 2h")
        minutes = count * UNITS[m.group(2)]
        if minutes < MIN_MINUTES:
            raise ScheduleError(f"the shortest interval is {MIN_MINUTES} minutes")
        return {"kind": "every", "minutes": minutes}
    m = AT_DATE.match(words)
    if m:
        hour, minute = _clock(m.group(4))
        try:
            when = datetime.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), hour, minute)
        except ValueError:
            raise ScheduleError(f"there is no date {m.group(1)}-{m.group(2)}-{m.group(3)}") from None
        if when <= now:
            raise ScheduleError(f"{when:%Y-%m-%d %H:%M} has already passed (it is now {now:%Y-%m-%d %H:%M})")
        return {"kind": "once", "at": when.timestamp()}
    m = AT_TIME.match(words)
    if m and CLOCK.match(m.group(1)):
        hour, minute = _clock(m.group(1))
        when = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if when <= now:
            when += datetime.timedelta(days=1)
        return {"kind": "once", "at": when.timestamp()}
    raise ScheduleError(f"cannot read the schedule {text!r}; write one of " + ACCEPTED)


def describe(rule):
    """A rule in the words it is shown with: "every 30 minutes", "every day at 08:00", "at 2026-11-24 09:00"."""
    if rule["kind"] == "every":
        n = rule["minutes"]
        for unit, size in (("day", 1440), ("hour", 60), ("minute", 1)):
            if n % size == 0:
                k = n // size
                return f"every {unit}" if k == 1 else f"every {k} {unit}s"
    if rule["kind"] == "daily":
        days = rule["days"]
        clock = f"{rule['hour']:02d}:{rule['minute']:02d}"
        if len(days) == 7:
            return f"every day at {clock}"
        if days == [0, 1, 2, 3, 4]:
            return f"every weekday at {clock}"
        return f"every {DAYS[days[0]]} at {clock}"
    return "at " + datetime.datetime.fromtimestamp(rule["at"]).strftime("%Y-%m-%d %H:%M")


def first_run(rule, now):
    """When a new job first falls due (epoch seconds). 'now' is epoch seconds."""
    if rule["kind"] == "every":
        return now + rule["minutes"] * 60
    if rule["kind"] == "daily":
        return _next_daily(rule, now)
    return rule["at"]


def next_run(rule, due, now):
    """When a job that fell due at 'due' runs next, skipping any runs missed before 'now'; None for a one-time job."""
    if rule["kind"] == "every":
        step = rule["minutes"] * 60
        later = due + step
        if later <= now:                              # missed runs (the app was closed): one catch-up, not a pile
            later += ((now - later) // step + 1) * step
        return later
    if rule["kind"] == "daily":
        return _next_daily(rule, max(due, now))
    return None


def _next_daily(rule, after):
    """The first time strictly after 'after' (epoch seconds) on one of the rule's days at its clock time."""
    start = datetime.datetime.fromtimestamp(after)
    for add in range(8):
        day = start.date() + datetime.timedelta(days=add)
        if day.weekday() not in rule["days"]:
            continue
        when = datetime.datetime(day.year, day.month, day.day, rule["hour"], rule["minute"]).timestamp()
        if when > after:
            return when
    raise ScheduleError("no day matches")             # cannot happen: days is never empty


def _days(word):
    if word in ("day", "daily"):
        return list(range(7))
    if word == "weekday":
        return [0, 1, 2, 3, 4]
    for i, name in enumerate(DAYS):
        if word == name or (len(word) >= 3 and name.startswith(word)) or word == name + "s":
            return [i]
    return None


def _clock(text):
    m = CLOCK.match(text.strip())
    if not m or (m.group(2) is None and m.group(3) is None):
        raise ScheduleError(f"cannot read the time {text.strip()!r}; write it as 08:00, 17:30 or 9am")
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3):
        if not 1 <= hour <= 12:
            raise ScheduleError(f"{text.strip()!r}: with am or pm the hour is 1 to 12")
        hour = hour % 12 + (12 if m.group(3) == "pm" else 0)
    if hour > 23 or minute > 59:
        raise ScheduleError(f"{text.strip()!r} is not a time of day")
    return hour, minute
