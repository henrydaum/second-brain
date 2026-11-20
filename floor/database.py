"""The SQLite database: one file, opened once, schema created on first use.

Tables grow with the checkpoints. For now: 'plugins' (what the floor has seen
and where) and 'settings' (values of plugin-declared settings, keyed
'<plugin>.<setting>').
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS plugins (
    name        TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    digest      TEXT NOT NULL,
    requires    TEXT NOT NULL,   -- JSON list of capability names
    provides    TEXT NOT NULL,   -- JSON list of capability names
    grants      TEXT NOT NULL,   -- JSON list of "capability.method" the code calls (approval scope)
    seen_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY, -- '<plugin>.<setting>'
    value       TEXT NOT NULL     -- JSON
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn
