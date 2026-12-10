description: Write or improve a skill: when one is worth writing, a description line that gets it used, the procedure, scripts beside it, and a test on a fresh helper.

# Write a skill

Use this when a task took real working out and will come up again, when the person asks for a
skill, or when a skill you followed turned out wrong or incomplete. A skill is read only when its
one-line description matches the task in front of you, so that line decides whether the skill is
ever used. The rest decides whether it helps.

## 1. Decide it should be a skill

A skill is a procedure: the steps in order, the traps, and how to check the result. Write one when
the work will recur and doing it well needs something the tools' own descriptions do not say.

It is not a skill when it is:
- a fact about the person or their things: remember it.
- a one-off: just do the work.
- a rule for every reply: a skill is read only when a task calls for it. Tell the person instead.
- already covered: the context note lists every skill. Improve that one rather than adding a
  second that overlaps it.

Write it from a run that worked, not from memory or from what should work. The commands that ran,
the error you hit and how you got past it: those are what the next reader needs.

## 2. The description line

It is the only part anyone sees until they read the skill.

- Start with the task, in the words a request would use: "Make a web page", "Edit, tighten or
  write prose". Not a topic ("Web pages", "Prose style").
- After a colon, say what it covers, so it is told apart from its neighbours.
- One line, under 160 characters: the list cuts it there.
- Read the whole list as a newcomer would. Would the request you have in mind bring this skill to
  mind, and only this one?

## 3. The procedure

Follow the shape of the shipped skills:

    description: <one line>

    # <Title>

    Use this when <when, and what goes wrong without it>.

    ## 1. <first step>

    ## Mistakes to avoid

- Steps in the order they are done. Each says what to do and how to tell it worked.
- Concrete: real tool names, real calls, a short example that runs. A worked example teaches more
  than a rule.
- Say why, when the reason is not obvious. A reader who knows why handles the case the skill did
  not foresee. A rule in capitals with no reason does not.
- Write for a reader who has not seen this conversation: no "as above", no "the file we made".
  Keep the person's names, paths and secrets out of it.
- Short. Cut what a capable reader would do anyway. A few hundred words is typical, and use_skill
  stops at 30,000 characters.
- Plain prose: the edit-prose skill applies to skills too.

## 4. Scripts and templates beside it

When a step can be checked by code (a list of things to look for, a format to validate), write a
script instead of a rule: it is right every time, and the procedure gets shorter. When the result
has a fixed shape (a page, a plugin, a report), give a template to copy rather than describing it.

- Put them in the skill's folder, beside SKILL.md, and name them in the text. use_skill lists them
  and names the folder.
- Run a script there by its full path. It defines `main(sdk, ...)` like any script and uses
  the standard library and sdk only. A script that needs helpers is a folder holding main.py:

      sdk.scripts.run(folder + "/check.py", path="draft.md")["value"]

- Make the script's answer a short report, a finding per line, with the fix for each.

## 5. Save it

save_skill(name, description, text) writes skills/<name>/SKILL.md in the workspace. The name is
lowercase words joined by "-", starting with a verb, like the others: write-a-page,
check-your-work. Write the scripts and templates next with write_file, to skills/<name>/.

To change a skill a plugin ships, read it with use_skill, keep what still holds, and save it under
the same name: your copy is used instead. Copy its scripts and templates into skills/<name>/ too,
because the procedure will look for them in your copy's folder.

## 6. Test it on a fresh reader

Your own context makes any skill look clear. Test it on a helper who has only the skill:

1. Write two or three real requests it should handle, one of them awkward.
2. For each, start_task(title, prompt, fork=False) with the request alone, as the person would put
   it. Do not name the skill: whether the helper reads it by itself tests the description.
3. Read the reports. Did it read the skill? Where did it guess, stall, or do what the skill warned
   against? Each is a gap in the skill. Fix it and run the request again.
4. For a skill that should change the result (a style, a checklist), run one request without the
   skill too ("do not use skills" in the brief) and compare. If the two are the same, the skill
   adds nothing yet.

A few runs are enough. Each costs a helper's whole turn.

## Mistakes to avoid

- A description that names a topic, not a task. The skill is never read.
- Repeating a tool's own description. Say what it leaves out.
- Steps with no check. The reader cannot tell when a step worked.
- Two skills that overlap. Merge them, or say in each description where one ends.
- Leaving a skill wrong after it failed you. Fix it in the same turn, while you know what broke.
