description: Set up work that runs by itself later or on a schedule - turn the person's words into a schedule, write a brief a fresh task can follow alone, try it once while they are here, then schedule it.

# Schedule a job

Use this when the person wants something done later or again and again: "every morning, sum up
my inbox", "remind me at 17:00 to call Ann", "check the build every 2 hours". A job is a brief and
a schedule. At each run a task starts fresh under the main chat, with nobody watching: it knows
only the brief, and its report is shown to the person in the main chat (it does not come back to
you).

## 1. The schedule

Turn their words into one of the forms schedule() takes:

    every 30m, every 2h, every 3 days          at least 5 minutes apart
    every day at 08:00, every weekday at 9am, every monday at 09:00
    at 2026-12-24 09:00                        once
    at 17:30                                   once, the next time the clock shows 17:30

- Relative words become dates: "tomorrow at noon" is "at <tomorrow's date> 12:00". The context
  note has today's date; work it out from there.
- Times are the local time of the computer Second Brain runs on, which may not be where the
  person is. If they name a time zone, say which time you scheduled.
- If the words are unclear ("regularly", "in the mornings"), ask once, offering a concrete
  choice: "Every weekday at 08:00?"

## 2. The brief

Write it for someone who has not seen this conversation and cannot ask anything:

- What to do, step by step, with every path, name and address written out.
- What to report, and how short: the report lands in the main chat each time, so a daily job
  that says three lines is welcome, and one that says thirty is not. Lead with what matters;
  say "nothing new" when there is nothing.
- When to stay quiet or stop: "If nothing is due, report only 'Nothing due.'"
- A reminder is a brief too: "Remind the person to call Ann about the lease. One line."

## 3. Try it once, now

During a run nobody is there, so anything that needs approval and that the approval mode does
not allow by itself (yolo, or auto when it is sure) is refused: writing outside the workspace, a
site not visited before, most commands. The person's "Always allow" answers still hold. So before scheduling, run the brief once as a task while they are here:

    start_task(title="Try: inbox summary", prompt=<the brief, word for word>, fork=False)

- Each approval it needs comes up now. Tell the person: answer "Always" to what the job needs
  every time, or the scheduled runs will be refused it.
- Read its report as the person will read it each morning. Too long, wrong, or missing
  something: change the brief and try again.
- If tasks are set to run unattended (the subagents setting), the try is refused the same
  things a run would be: its report says what, and the person can allow those for good instead.
- A job that only reads workspace files or answers from the brief needs no try.

## 4. Schedule it, and check

    schedule(prompt=<the brief>, when="every weekday at 08:00", title="Inbox summary")

- Titles are unique and are how the job is named later; pick a short plain one.
- schedules() lists the jobs with their next runs: check that the first run is when the person
  expects.
- Tell the person what will happen, in one or two lines: what, when, the first run, and that
  reports appear in the main chat. reschedule() changes the time, the brief or the title;
  unschedule() removes the job.

## Traps

- A once job ("at 17:30") that is already past today runs tomorrow at 17:30.
- A job's run is a fresh task each time: it remembers nothing from its last run. Work that
  builds on the last run should keep its state in a file, named in the brief ("append today's
  figure to reports/build.csv, then compare with the last line").
- A job asked for from a side chat still reports in the main chat.

## A script instead of a brief

When the work is the same every time and code can do all of it (file the new email by its
labels, tidy a folder, fetch a figure), schedule a script rather than a brief: no model runs,
so each run is quick and costs nothing.

    schedule(script="label_email.py", when="every 30m", notify=False)

- The script lives in the workspace's scripts folder and has a main(sdk); a run calls it with
  nothing else. It may use the whole SDK: sdk.decision for judgments (the use-decision-models
  skill), sdk.llm.ask when it needs words.
- Try it once by hand first, scripts.run("label_email.py"), while the person is here: the same
  approvals as for a brief's try (step 3) come up, and they answer "Always" to what it needs.
- Better, when you write the script: list what it needs at its top, pre_approve =
  {"mcp.mcp_call": ["gmail/get_thread", "gmail/label_thread"]} (the methods it calls, each entry
  as the "Always allow" button names it). Scheduling it then asks the person for all of it in one
  question, and runs are refused before they start until they allow it. validate("scripts/x.py")
  shows what is not allowed yet.
- What main returns is the notification, so return a line the person wants to read ("Labelled 4:
  3 bills, 1 newsletter"), or nothing much and notify=False. An error is a notification too.
- A run still going when the next falls due makes the next wait until it ends.
