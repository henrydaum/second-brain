description: Clean up the workspace when asked: survey it, sort what to keep, move or archive, find what removed plugins left behind, propose a plan, then act and report.

# Clean up the workspace

Use this when the person asks to tidy, sort out or clean up the workspace or a folder in it, when
it has grown hard to find things in, or when a plugin was removed and they want what it left
behind gone. The plan is theirs to approve. Nothing moves before they say yes.

## 1. Know what not to touch

- **plugins/**: each file or folder there is a plugin. Moving or deleting one uninstalls it: its
  settings, its stored data and its tables go with it. Only when the person names it.
- **skills/, memory/, scripts/**: your skills, your notes, and scripts that scheduled jobs may run
  (`schedules` lists the jobs: read their briefs before moving a script).
- **uploads/**: what the person attached. Ask before anything there.
- **Files a plugin reads**: plugins may keep data anywhere in the workspace. Before moving a file,
  search for its name in plugins/ and scripts/ (search_files). A hit means it stays, or the code
  changes with it.
- Anything changed in the last few days, unless it is plainly scratch.

## 2. Survey

Look before proposing. In run_python, one pass gives sizes, dates and counts:

    from collections import Counter
    import time
    found = sdk.fs.list(".", recursive=True, files_only=True, details=True, limit=20000)
    files = found["entries"]
    print(len(files), "files,", sum(f.get("size") or 0 for f in files) // 1_000_000, "MB")
    top = Counter(f["path"].replace(found["root"], "").strip("/\\").replace("\\", "/").split("/")[0] for f in files)
    print(top.most_common(20))
    old = [f["path"] for f in files if (f.get("mtime") or 0) / 1e9 < time.time() - 90 * 86400]   # mtime is in ns

Then look for:
- **Scratch**: test_*.py, tmp*, out.txt, *.bak, "copy", "(2)", output files from a past run.
- **Versions**: report_v1, report_v2, report_final, report_final2. Usually only the last matters.
- **Duplicates**: files of the same size with the same hash (hashlib over sdk.fs.read_bytes).
- **Empty folders**, and big files nobody has opened in months.
- **Where a file came from**, when it is unclear: which chat made it (the find-in-past-chats skill,
  "Which chat changed a file"), and when it last changed.

## 3. What removed plugins left behind

Uninstalling a plugin cleans up after it: its on_uninstall runs, its settings go, its storage folder
and the Python packages it installed are deleted. So the usual way to remove a plugin is
`sdk.plugins.uninstall(name)` (it asks the person), or deleting its files, which uninstalls it. Look
for leftovers only when that did not run or did not finish:

- **A plugin the kernel kept installed.** When a plugin's files vanish and the kernel cannot be sure
  it was meant (its folder moved, or is missing), it keeps it installed and says so in the log.
  Search the log for those:

      import re
      log = sdk.fs.read(sdk.paths.get("data") + "/logs/second-brain.log")
      sorted(set(re.findall(r"keeping '([^']+)' installed", log)))

  For each the person confirms is gone for good, `sdk.plugins.uninstall("<name>")` finishes the
  job, on_uninstall included.
- **Tables.** A plugin's tables are named after it (notes owns notes_items). With sql_query, list
  them (`SELECT name FROM sqlite_master WHERE type = 'table'`) and compare with the plugins there
  are (info(topic="plugins")). Only a table's own plugin can drop it, so an orphan is reported, not
  dropped. Leftover tables are harmless.
- **Storage folders.** `<data>/storage/<name>` for a plugin that no longer exists. Uninstall
  deletes it if the plugin is still installed. Otherwise deleting it is outside the workspace, so
  the person is asked.
- **In the workspace.** Data files the plugin wrote there (its name in the file or folder name),
  scheduled jobs whose briefs use its tools, your skills that describe its tools. Propose each.

## 4. Propose a plan

Group it by action, with sizes and a reason for each line, and summarise long lists by pattern
("14 scratch scripts from the budget chat in early December"):

- **Keep where it is.**
- **Move**: to a folder named for what the person does (projects/, receipts/, writing/), not for
  the file's type. Keep the names they already use.
- **Archive**: probably not needed. It goes to archive/<today's date>/, kept as it was.
- **Delete**: only plain junk: empty folders, exact duplicates, scratch output nobody needs.
- **Leftovers of removed plugins**, from step 3.

Ask with ask_question, and do only what they approve. A small change ("move these three files")
can go in one question. A big one is shown in full first.

## 5. Do it

- **Move rather than delete.** Deleting in the workspace never asks and is permanent. The
  Backups page (/backups) can put a file back, but backups leave out databases, files over 10 MB
  and folders like node_modules, so those are gone for good once deleted. When automatic backups
  are off (the backups plugin's setting "automatic"), ask the person to press Back up now first.
- Move with `sdk.fs.move(src, dst)` in one run_python, printing each move. Stop at the first
  failure and report where it stopped.
- Fix what pointed at a moved file: links in Markdown notes, paths in scripts and in scheduled
  briefs. Search for the old path first.
- Delete only what they approved, by exact path, never by a pattern you did not list to them.

## 6. Report

Say what moved where, what was archived and deleted, the space freed, what you left alone and why,
and what you could not do (a table only its plugin can drop). Link the result:
/explorer/browse?path=archive. Mention that /backups can put back a file deleted by mistake.
