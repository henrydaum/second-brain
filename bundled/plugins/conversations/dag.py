"""The conversations plugin's tables: nodes (append-only) and heads.

Every function takes the SDK as its first argument and goes through sdk.db.
A conversation is a head plus everything reachable from it by `parent`; a
fork's child shares the parent's nodes by reference, so a path is walked by
node id, never by the `conversation` column (which only says who appended).
"""

import json
import secrets
import time

ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"
PAGE = 500                       # db.query hands back at most this many rows; paths are paged

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations_nodes (
    id TEXT PRIMARY KEY, conversation TEXT NOT NULL, parent TEXT, kind TEXT NOT NULL,
    body TEXT NOT NULL, by TEXT NOT NULL, at REAL NOT NULL, turn TEXT);
CREATE INDEX IF NOT EXISTS conversations_nodes_by_parent ON conversations_nodes (parent);
CREATE INDEX IF NOT EXISTS conversations_nodes_by_conversation ON conversations_nodes (conversation);
CREATE TABLE IF NOT EXISTS conversations_heads (
    conversation TEXT PRIMARY KEY, head TEXT, title TEXT NOT NULL DEFAULT '', created REAL NOT NULL,
    parent_conversation TEXT, forked_at TEXT);
CREATE TABLE IF NOT EXISTS conversations_redo (conversation TEXT NOT NULL, head TEXT NOT NULL, undone_to TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS conversations_redo_by_conversation ON conversations_redo (conversation)
"""

DROP = """
DROP INDEX IF EXISTS conversations_redo_by_conversation;
DROP TABLE IF EXISTS conversations_redo;
DROP INDEX IF EXISTS conversations_nodes_by_parent;
DROP INDEX IF EXISTS conversations_nodes_by_conversation;
DROP TABLE IF EXISTS conversations_nodes;
DROP TABLE IF EXISTS conversations_heads
"""

PATH_SQL = """
WITH RECURSIVE up(id, parent, depth) AS (
    SELECT id, parent, 0 FROM conversations_nodes WHERE id = ?
    UNION ALL
    SELECT n.id, n.parent, up.depth + 1 FROM conversations_nodes n JOIN up ON n.id = up.parent
    WHERE up.depth < ?
)
SELECT n.id, n.conversation, n.parent, n.kind, n.body, n.by, n.at, n.turn
FROM up JOIN conversations_nodes n ON n.id = up.id ORDER BY up.depth
"""


def new_id(prefix):
    """A short random id, e.g. "c-k3x9p2mq"."""
    return prefix + "-" + "".join(secrets.choice(ALPHABET) for _ in range(8))


def install(sdk):
    """Create the tables (idempotent)."""
    sdk.db.define(SCHEMA)


def uninstall(sdk):
    """Drop the tables."""
    sdk.db.define(DROP)


def _row(r):
    node = dict(r)
    node["body"] = json.loads(node["body"])
    return node


def head_row(sdk, conversation):
    """The conversations_heads row as a dict, or None."""
    rows = sdk.db.query("SELECT conversation, head, title, created, parent_conversation, forked_at "
                        "FROM conversations_heads WHERE conversation = ?", params=[conversation], max_rows=1)
    return rows[0] if rows else None


def create(sdk, conversation, title, head=None, parent_conversation=None, forked_at=None):
    """Insert a heads row."""
    sdk.db.write("INSERT INTO conversations_heads (conversation, head, title, created, parent_conversation, forked_at) "
                 "VALUES (?, ?, ?, ?, ?, ?)",
                 params=[conversation, head, title, time.time(), parent_conversation, forked_at])


def set_head(sdk, conversation, head):
    sdk.db.write("UPDATE conversations_heads SET head = ? WHERE conversation = ?", params=[head, conversation])


def push_redo(sdk, conversation, head, undone_to):
    """Remember where an undo came from ('head') and went to, newest last."""
    sdk.db.write("INSERT INTO conversations_redo (conversation, head, undone_to) VALUES (?, ?, ?)",
                 params=[conversation, head, undone_to])


def pop_redo(sdk, conversation):
    """The newest undo's {head, undone_to}, forgotten as it is handed back; None when there is none."""
    rows = sdk.db.query("SELECT rowid, head, undone_to FROM conversations_redo WHERE conversation = ? "
                        "ORDER BY rowid DESC LIMIT 1", params=[conversation], max_rows=1)
    if not rows:
        return None
    sdk.db.write("DELETE FROM conversations_redo WHERE rowid = ?", params=[rows[0]["rowid"]])
    return rows[0]


def clear_redo(sdk, conversation):
    sdk.db.write("DELETE FROM conversations_redo WHERE conversation = ?", params=[conversation])


def set_title(sdk, conversation, title):
    sdk.db.write("UPDATE conversations_heads SET title = ? WHERE conversation = ?", params=[title, conversation])


def list_heads(sdk):
    return sdk.db.query("SELECT conversation, title, head, created, parent_conversation FROM conversations_heads "
                        "ORDER BY created", max_rows=PAGE)


def node(sdk, node_id):
    """One node as a dict, or None."""
    rows = sdk.db.query("SELECT id, conversation, parent, kind, body, by, at, turn FROM conversations_nodes "
                        "WHERE id = ?", params=[node_id], max_rows=1)
    return _row(rows[0]) if rows else None


def append(sdk, node_id, conversation, parent, kind, body, by, turn):
    """Insert one node and return it as a dict."""
    row = {"id": node_id, "conversation": conversation, "parent": parent, "kind": kind,
           "body": body, "by": by, "at": time.time(), "turn": turn}
    sdk.db.write("INSERT INTO conversations_nodes (id, conversation, parent, kind, body, by, at, turn) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 params=[row["id"], conversation, parent, kind, json.dumps(body), by, row["at"], turn])
    return row


def path(sdk, head):
    """The nodes from the root down to `head`, in order; [] when head is None.

    db.query returns at most PAGE rows, so a long path is walked in pages,
    each starting where the last one ended.
    """
    out = []
    cursor = head
    while cursor is not None:
        rows = sdk.db.query(PATH_SQL, params=[cursor, PAGE - 1], max_rows=PAGE)
        if not rows:
            break                                   # a dangling parent: stop at what there is
        page = [_row(r) for r in rows]              # nearest first
        out.extend(page)
        cursor = page[-1]["parent"] if len(page) == PAGE else None
    out.reverse()
    return out
