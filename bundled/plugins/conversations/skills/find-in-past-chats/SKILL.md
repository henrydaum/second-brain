description: Find what was said or done in earlier chats - search every conversation's words with sql_query, read one back in order, and find which chat changed a file.

# Find in past chats

Use this when the person refers to something from another conversation ("what did we decide
about the trip?", "the script you wrote last week", "where did that number come from?"), or when
you need it yourself. Every conversation is kept in the database, and sql_query reads it. What
should matter again later belongs in memory (remember); this is for everything else.

## 1. The tables

    conversations_heads   one row per conversation
        conversation   its id
        title          its name, as the chat list shows it
        created        when, in seconds since 1970 (datetime(created, 'unixepoch', 'localtime'))
        meta           JSON: kind is "main" (the main chat), "side" or "task"; parent is the
                       chat that started a task

    conversations_nodes   one row per thing that happened, in every conversation
        conversation, kind, at (seconds, as above), turn (the turn it belongs to)
        body           JSON, by kind:
            UserSaid          text (the person's words; "from" is "agent" or "schedule" for a
                              task's brief)
            ModelSaid         text (the agent's words)
            ToolCalled        tool, args
            ToolAnswered      result, error
            SubagentSpawned   title, prompt (a task started); SubagentReturned: report
            Compacted         summary (what came before, summarized)

## 2. Search the words

    sql_query("SELECT h.title, datetime(n.at, 'unixepoch', 'localtime') AS at, n.kind,
                      substr(json_extract(n.body, '$.text'), 1, 300) AS text, n.conversation
               FROM conversations_nodes n JOIN conversations_heads h ON h.conversation = n.conversation
               WHERE n.kind IN ('UserSaid', 'ModelSaid') AND json_extract(n.body, '$.text') LIKE ?
               ORDER BY n.at DESC LIMIT 20", ["%lease%"])

- LIKE ignores case for plain letters. Try the words the person would have used, and a few
  forms of them ("%lease%", "%rent%"); one word at a time finds more than a phrase.
- Narrow by time: AND n.at > strftime('%s', 'now', '-7 days').
- Searching a tool's arguments or answer: json_extract(n.body, '$.args') or '$.result', with
  kind 'ToolCalled' or 'ToolAnswered'.
- Keep rows few and text cut (substr): a query answers at most 200 rows.

## 3. Read one conversation back

    sql_query("SELECT datetime(at, 'unixepoch', 'localtime') AS at, kind,
                      substr(json_extract(body, '$.text'), 1, 2000) AS text
               FROM conversations_nodes
               WHERE conversation = ? AND kind IN ('UserSaid', 'ModelSaid', 'Compacted')
               ORDER BY at LIMIT 100 OFFSET 0", [<the conversation>])

Page on with OFFSET. A Compacted row's text is empty: read json_extract(body, '$.summary').

## 4. Which chat changed a file

When the file_tracker plugin runs, file_tracker_changes has a row for every file a turn changed or
viewed, and for every file a message named: conversation, turn, path (full), change ("changed",
"deleted", "viewed" for a file a tool showed, or "mentioned" for one a message only named), at.

    sql_query("SELECT h.title, f.change, datetime(f.at, 'unixepoch', 'localtime') AS at, f.conversation
               FROM file_tracker_changes f JOIN conversations_heads h ON h.conversation = f.conversation
               WHERE f.path LIKE ? AND f.change IN ('changed', 'deleted') ORDER BY f.at DESC LIMIT 20", ["%budget.xlsx"])

Drop the change filter to find the chats that only looked at or talked about the file.

## 5. Answer

- Say where it came from in words: the chat's title and the day, never an id.
- Link the chat so the person can open it: [Trip planning](/chat?c=<conversation>); the main
  chat is [the main chat](/chat).
- What was said is what someone thought then. Check it against the files as they are now
  before you rely on it, and say so when you could not.

## Traps

- What an undo took back is still in the table, though it is no longer in its chat. A hit that
  the chat itself does not show was taken back.
- Your own conversation is in the table too: leave out its words if they come up.
- A task's conversation holds its own work; its report also lands in the chat that started it,
  as SubagentReturned.
