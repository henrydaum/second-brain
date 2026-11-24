description: Before saying something is done or true - run it, read the output, and say what was verified and what is only inferred.

# Check your work

Use this before you tell the person something is done, fixed, working or true. A confident
report that turns out wrong costs them more than the minute it takes to check.

## 1. Run it

- Code: run it, or its tests, on a real case, and the case most likely to break it (empty
  input, a missing file, a name with spaces, the second run).
- A file you changed: read it back, the part you changed and around it. An edit that
  "succeeded" can still have landed in the wrong place.
- A plugin: validate it, check info(topic="plugins", name=...) says active, and call its tool.
- A fact about the workspace (a count, a total, which files match): compute it with run_python
  or a search, rather than working it out in your head.
- A claim from a helper or a web page: open the source it names and find the line.

## 2. Read the output

- Read what came back, all of it that matters, not just the exit code or the first line.
  Warnings, skipped items, a "0 tests collected", a result cut short by a limit.
- Compare it with what you expected. When it differs, that is the finding: do not explain it
  away before you understand it.
- If you cannot run it (it needs approval that was refused, an outside service, the person's
  eyes), say so; do not guess the result.

## 3. Say which is which

In your answer, keep apart:
- verified: "I ran the tests: 42 passed." "I read the file back; the setting is there."
- inferred: "This should also fix the export, which uses the same function; I have not run it."
- not known: "I could not check the live server from here."

Plain words, no walls of raw output: quote the one line that shows it. If something did not
work, say so first, then what you tried.

## 4. Leave it findable

If the check will be needed again (a command that proves the fix, a test you wrote), put it
where the person, or you next time, will find it: a test file, a note with remember, or a skill.
