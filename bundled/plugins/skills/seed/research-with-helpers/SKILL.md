description: Split a question across helpers with delegate - clear briefs, independent parts, then check and merge their reports.

# Research with helpers

Use this when a question has parts that can be worked on independently and each takes real
reading: several sources, several folders, several options to compare. Helpers work at the same
time, so three briefs cost about the time of one. For something you can answer in a few steps,
do it yourself; a brief takes effort to write well.

## 1. Split the question

- Find parts that do not depend on each other's answers: one per source, per folder, per
  option, per claim to check. Up to six helpers at once.
- Keep what needs the whole picture (the comparison, the decision, the final answer) for
  yourself.
- If a part depends on another's result, run it in a second round, after the first reports.

## 2. Write each brief

A helper starts with nothing but what you tell it (with fresh=true) or with this conversation
so far (the default). Either way, brief it as you would a capable colleague who was not in the
room:

- What to find out, as a question that can be answered.
- Why: what the answer is for, so it can judge what matters.
- Where to look: files, folders, sites, names. What you already know, so it does not redo it.
- What done looks like: the form of the answer (a table, a list with file and line, yes or no
  with the evidence), and how long it should be.
- The limits: what not to change. Helpers can read, search and write files in the workspace,
  but cannot ask the person anything: whatever would need approval (files outside the
  workspace, a new website, most commands) is refused for them, so do not give them a task
  that needs a yes. Say "read only" when they should change nothing; name the file when you
  want a long result written down.
- Ask for sources: every claim with the file and line, the command and its output, or the URL
  it came from, and a line on what it could not check.

Example:

    delegate(tasks=[
      {"title": "config loading",
       "task": "In the repo at ~/project, find every place the app reads its configuration file: "
               "the function, the file and line, and which keys it reads. This is for deciding "
               "where a new 'timeout' setting should go. Read only; change nothing. Answer as a list: "
               "file:line - function - keys. Say which places you found by search and which by "
               "following calls."},
      {"title": "timeout handling", "task": "..."},
    ])

## 3. Read the reports critically

- Reports are claims, not facts. Check the ones your answer rests on yourself: open the file at
  the line, rerun the command, search for the counter-example. Check more where reports disagree,
  or one sounds too sure, or it says it could not check something.
- A helper that failed or ran out of time is reported as such: retry it with a narrower brief,
  or do that part yourself.

## 4. Merge

- Answer the original question, not a stack of reports: combine, remove duplicates, resolve
  disagreements (and say how).
- Say what you checked yourself, what rests on a helper's report, and what is still open.
- If the work produced something worth keeping (a map of the code, a comparison), write it to a
  file, and remember where it is.
