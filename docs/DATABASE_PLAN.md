# The database plugin — plan

*2026-11-22. Background: the old database, read closely, is summarised in ~/research/db/old-db.md. Henry's decisions on reading it: build it, without `drop_mine` and without orphan tracking — a plugin that creates a table in `on_install` drops it in `on_uninstall`, or keeps it if the data is worth keeping; that is the plugin's business, not the database's. Built 2026-11-22: bundled/plugins/database/ (plugin.py, engine.py), tests in tests/test_database_plugin.py. It runs in its own process, because the validator treats \`sqlite3\` as a module that touches files directly; the bundled tree trusts it, so nobody is asked.*

## What the old one was

One SQLite file, one shared connection behind a lock, WAL. Three SDK calls: `db.query(sql, params, max_rows)` (read only, at most 500 rows), `db.write(sql, params)` (one statement), `db.define(ddl)`. Reads were checked twice — by the statement's first word and by a SQLite *authorizer*, a callback SQLite asks before touching each table. Writes refused PRAGMA, ATTACH, VACUUM and `sqlite_master`. The only custom SQL function was `vec_cosine`. The general engine is about 350 lines; the other 1,900 of `database.py` were the kernel's own tables (conversations, tasks, users, ledger), which in the new app belong to the plugins that own them.

Two weaknesses: **nothing recorded who owned a table**, so any plugin could write to or drop another's; and **migrations** were `ALTER TABLE` in a try/except on every start, with no version.

## The new one

A bundled folder plugin, `bundled/plugins/database/`, providing the capability `db`. Bundled means it runs inside the floor's process and may use `sqlite3` and a lock without asking. It requires nothing. The file lives at `<data>/database.db` (`sdk.paths.get("data")`).

**Copied almost as is:** the connection and pragmas, the read check and the authorizer with its messages, the write checks, the 500-row cap, the statement splitter (it knows about semicolons inside triggers), rows as dicts, `vec_cosine`. Bytes cross the box wall, so BLOBs need nothing special.

**The surface** (five methods; the first three are the old ones):

| method | what it does |
|---|---|
| `db.query(sql, params=None, max_rows=500)` | a read; a list of dicts. Any table. |
| `db.write(sql, params=None)` | one INSERT / UPDATE / DELETE on **your own** tables; answers `{rows, last_id}` |
| `db.define(ddl)` | CREATE / ALTER / DROP of **your own** tables, indexes, triggers (several statements allowed) |
| `db.version()` / `db.set_version(n)` | your schema's version, so `on_load` can migrate once instead of trying every start |
| `db.drop_mine()` | drop every table you own — for `on_uninstall` |

**Ownership by name.** A plugin's tables start with its name and an underscore: the plugin `notes` creates `notes_items`, `notes_tags`. The authorizer reports the real table behind every statement, so the check holds against tricks; `sdk.caller` says who is asking, and it cannot be forged. Reads stay open to every table, as before. A plugin that wants others to change its data offers a capability (`sdk.conversations.append(...)`), which is where the rules about that data belong anyway.

I prefer the prefix to an owners table: it needs no bookkeeping, and a model reading SQL sees at once whose table it is. Its cost: a renamed plugin's tables keep the old prefix. `db.define` can take an `ALTER TABLE old_x RENAME TO new_x` when the old owner no longer exists — a small rule, if renames matter.

**Uninstall.** The floor runs only the removed plugin's own `on_uninstall`; the database is not told. So: plugins call `sdk.db.drop_mine()` there. For plugins that don't, the database logs *orphans* at start — tables whose prefix matches no installed plugin — but never drops them by itself: a false positive would lose data. Dropping one is a single statement for the person.

**Size:** about 450 lines of plugin code, none in the kernel. Kernel changes needed: none.

## Why it comes first, and what follows

I agree the database is the root: it depends on nothing, and nothing about it depends on how the agent loop turns out. I would build it now.

I also agree the rest is one design problem. The agent loop, the conversation state machine, tools, front ends and commands are all answers to one question: **what is a turn?** A person types into a front end; the front end tags the work (`with sdk.scope(conversation=..., by="user")`) and hands the text to the conversation; the agent loop reads the conversation, calls the model, calls tools, appends results; the front end shows what was appended as it arrives; a command is a turn that skips the model. Each boundary in that sentence is a kind or a capability, and they must be designed together or each will assume something the next does not provide.

So the proposed order:

1. **Build the database** (this plan).
2. **Write one design for the turn**: the conversation as an append-only log with a parent pointer per message (the DAG; forks are free); the agent loop's steps; the kinds `tool`, `command`, `frontend` and the hooks; the LLM router and the `llm_backend` kind; how a front end receives events as they happen (a long-lived stream). One document, for your review, before any of it is built.
3. **Build in dependency order**: conversations → LLM router with a mock backend → agent loop → a handful of basic tools → a console front end (the REPL).
