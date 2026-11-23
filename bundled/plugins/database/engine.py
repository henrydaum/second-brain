"""The SQLite engine behind the `db` capability.

One shared connection behind one lock; the read guard and the ownership
guard are SQLite *authorizers* — a callback SQLite asks before it touches any
table, so the check sees the real object behind a statement, not its text.
Copied from the old app's pipeline/database.py and sandbox/users.py, with
per-plugin ownership in place of the kernel's table list.
"""

import math
import re
import sqlite3
import struct
from contextlib import contextmanager
from threading import Lock

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LEADING = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/|\s)*([A-Za-z_]+)", re.DOTALL)
_READ_PRAGMA = re.compile(
    r"^\s*pragma\s+(?:main\.)?table_info\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)\s*;?\s*$",
    re.IGNORECASE)
READ_PREFIXES = ("select", "explain", "with")
FILE_LEVEL = frozenset({"ATTACH", "DETACH", "VACUUM"})
TRANSACTION_WORDS = frozenset({"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"})
TEMP_NAMES = frozenset({"temp", "temporary"})

_ACTIONS = {  # authorizer action -> words for a refusal message
    sqlite3.SQLITE_CREATE_INDEX: "create index",
    sqlite3.SQLITE_CREATE_TABLE: "create table",
    sqlite3.SQLITE_CREATE_TEMP_INDEX: "create temp index",
    sqlite3.SQLITE_CREATE_TEMP_TABLE: "create temp table",
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER: "create temp trigger",
    sqlite3.SQLITE_CREATE_TEMP_VIEW: "create temp view",
    sqlite3.SQLITE_CREATE_TRIGGER: "create trigger",
    sqlite3.SQLITE_CREATE_VIEW: "create view",
    sqlite3.SQLITE_DELETE: "delete",
    sqlite3.SQLITE_DROP_INDEX: "drop index",
    sqlite3.SQLITE_DROP_TABLE: "drop table",
    sqlite3.SQLITE_DROP_TEMP_INDEX: "drop temp index",
    sqlite3.SQLITE_DROP_TEMP_TABLE: "drop temp table",
    sqlite3.SQLITE_DROP_TEMP_TRIGGER: "drop temp trigger",
    sqlite3.SQLITE_DROP_TEMP_VIEW: "drop temp view",
    sqlite3.SQLITE_DROP_TRIGGER: "drop trigger",
    sqlite3.SQLITE_DROP_VIEW: "drop view",
    sqlite3.SQLITE_INSERT: "insert",
    sqlite3.SQLITE_PRAGMA: "pragma",
    sqlite3.SQLITE_READ: "read",
    sqlite3.SQLITE_SELECT: "select",
    sqlite3.SQLITE_TRANSACTION: "transaction",
    sqlite3.SQLITE_UPDATE: "update",
    sqlite3.SQLITE_ATTACH: "attach",
    sqlite3.SQLITE_DETACH: "detach",
    sqlite3.SQLITE_ALTER_TABLE: "alter table",
    sqlite3.SQLITE_REINDEX: "reindex",
    sqlite3.SQLITE_ANALYZE: "analyze",
    sqlite3.SQLITE_CREATE_VTABLE: "create vtable",
    sqlite3.SQLITE_DROP_VTABLE: "drop vtable",
    sqlite3.SQLITE_FUNCTION: "function",
    sqlite3.SQLITE_SAVEPOINT: "savepoint",
    sqlite3.SQLITE_RECURSIVE: "recursive",
}

READ_OK = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE})
# Write actions, with which argument names the object whose owner matters:
# (arg1, arg2) positions that must carry the caller's prefix.
_OWNED = {
    sqlite3.SQLITE_INSERT: (0,), sqlite3.SQLITE_UPDATE: (0,), sqlite3.SQLITE_DELETE: (0,),
    sqlite3.SQLITE_CREATE_TABLE: (0,), sqlite3.SQLITE_DROP_TABLE: (0,),
    sqlite3.SQLITE_CREATE_INDEX: (0, 1), sqlite3.SQLITE_DROP_INDEX: (0, 1),
    sqlite3.SQLITE_CREATE_TRIGGER: (0, 1), sqlite3.SQLITE_DROP_TRIGGER: (0, 1),
    sqlite3.SQLITE_CREATE_VIEW: (0,), sqlite3.SQLITE_DROP_VIEW: (0,),
    sqlite3.SQLITE_CREATE_VTABLE: (0,), sqlite3.SQLITE_DROP_VTABLE: (0,),
    sqlite3.SQLITE_ALTER_TABLE: (1,), sqlite3.SQLITE_REINDEX: (0,), sqlite3.SQLITE_ANALYZE: (0,),
}
# Actions a write needs besides the ones above: the implicit transaction, and
# what SQLite does to its own bookkeeping tables (sqlite_sequence, sqlite_stat1).
_WRITE_OK = READ_OK | {sqlite3.SQLITE_TRANSACTION}


class Refused(ValueError):
    """A statement the engine will not run; the message says what to do instead."""


def leading_keyword(sql):
    """The statement's first bare word, uppercased, or ""; comments skipped."""
    m = _LEADING.match(sql or "")
    return m.group(1).upper() if m else ""


def describe(action, arg1, arg2):
    """One refused authorizer action, in words a person can act on."""
    name = _ACTIONS.get(action, f"perform action {action}")
    target = " ".join(str(a) for a in (arg1, arg2) if a)
    return f"{name} {target}".strip()


def split_statements(script):
    """Statements of a script, one by one; semicolons inside trigger bodies stay put."""
    parts = [s.strip() for s in (script or "").split(";") if s.strip()]
    out, current = [], None
    for part in parts:
        if current is not None:
            current += ";" + part
            if part.strip().upper() == "END":
                out.append(current)
                current = None
        elif " ".join(part.lower().split()).startswith(("create trigger", "create temp trigger")):
            current = part
        else:
            out.append(part)
    if current is not None:
        out.append(current)
    return out


# --- vec_cosine (old pipeline/sql_functions.py) -------------------------------------

def _vector_bytes(value):
    if not isinstance(value, (bytes, bytearray, memoryview)):
        return None
    raw = bytes(value)
    return raw if raw and len(raw) % 4 == 0 else None


def _decode(blob):
    values = struct.unpack(f"<{len(blob) // 4}f", blob)
    return values, math.sqrt(sum(v * v for v in values))


def make_vec_cosine():
    """Cosine similarity of two float32 little-endian BLOBs, or NULL.

    The right-hand vector is usually the same blob for every row of a scan,
    so its decode is remembered (one slot, not a growing cache)."""
    last = [None, None]

    def vec_cosine(left, right):
        mine, other = _vector_bytes(left), _vector_bytes(right)
        if mine is None or other is None or len(mine) != len(other):
            return None
        if last[0] != other:
            last[0], last[1] = other, _decode(other)
        theirs, norm_theirs = last[1]
        values, norm_mine = _decode(mine)
        product = norm_theirs * norm_mine
        if not product:
            return None
        return sum(a * b for a, b in zip(values, theirs)) / product
    return vec_cosine


# --- the engine -----------------------------------------------------------------------

class Engine:
    """One SQLite file, one connection, one lock; every call holds the lock."""

    MAX_ROWS = 500

    def __init__(self, path):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.create_function("vec_cosine", 2, make_vec_cosine(), deterministic=True)
        self.lock = Lock()
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA cache_size=-50000")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("CREATE TABLE IF NOT EXISTS database_versions (owner TEXT PRIMARY KEY, version INTEGER NOT NULL)")
        self.conn.commit()

    def close(self):
        with self.lock:
            self.conn.close()

    # --- reads ---

    @staticmethod
    def check_read(sql):
        normalized = " ".join((sql or "").strip().split()).lower()
        if normalized.startswith(READ_PREFIXES) or _READ_PRAGMA.fullmatch(sql or ""):
            return
        if normalized.startswith("pragma"):
            raise Refused(
                "Only PRAGMA table_info(<table>) is available through a read; other PRAGMAs can "
                "change database state. For schema questions use ordinary SQL: SELECT name, sql "
                "FROM sqlite_master, or SELECT * FROM pragma_table_info('<table>').")
        raise Refused(
            "Only SELECT / EXPLAIN / WITH statements and read-only PRAGMA table_info(<table>) are "
            "allowed; use db.write for a change and db.define for a table. SELECT against "
            "sqlite_master and pragma_table_info('<table>') both work here.")

    @staticmethod
    def _read_authorizer(action, arg1, arg2, db, trigger):
        if action in READ_OK:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            name = str(arg1 or "").lower()
            if name == "data_version" and not arg2:      # FTS5 asks for it itself
                return sqlite3.SQLITE_OK
            if name == "table_info" and _IDENT.fullmatch(str(arg2 or "")):
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    @contextmanager
    def _guarded(self, verdict, explain):
        """Install an authorizer for one statement, holding the lock; turn SQLite's bare
        'not authorized' into a message naming what was refused and what to do."""
        refused = []

        def authorize(action, arg1, arg2, db, trigger):
            answer = verdict(action, arg1, arg2, db, trigger)
            if answer != sqlite3.SQLITE_OK:
                refused.append((action, arg1, arg2))
            return answer

        with self.lock:
            self.conn.set_authorizer(authorize)
            try:
                yield
            except sqlite3.DatabaseError as exc:
                if refused and "not authorized" in str(exc).lower():
                    raise Refused(explain(*refused[0])) from exc
                raise
            finally:
                self.conn.set_authorizer(None)

    def query(self, sql, params=None, max_rows=MAX_ROWS):
        self.check_read(sql)
        max_rows = max(1, min(int(max_rows or self.MAX_ROWS), self.MAX_ROWS))

        def explain(action, a1, a2):
            return (f"this read tried to {describe(action, a1, a2)}. A read may use SELECT, EXPLAIN or "
                    f"WITH — including SELECT against sqlite_master and pragma_table_info('<table>') "
                    f"for schema questions. Anything that changes data needs db.write.")
        with self._guarded(self._read_authorizer, explain):
            cur = self.conn.execute(sql, tuple(params or ()))
            rows = cur.fetchmany(max_rows)
        return [dict(r) for r in rows]

    # --- writes ---

    @staticmethod
    def check_write(sql):
        keyword = leading_keyword(sql)
        if keyword == "PRAGMA":
            raise Refused("PRAGMA is not available through a write: it configures the database itself, "
                          "and one setting (writable_schema) turns an ordinary UPDATE into a schema change")
        if keyword in TRANSACTION_WORDS:
            raise Refused(f"{keyword} is not needed: every db.write and db.define is its own transaction")
        if keyword in FILE_LEVEL:
            raise Refused(f"{keyword} acts on the database file rather than on its rows and is not "
                          f"available; reach files with sdk.fs")
        for name in re.findall(r"\bsqlite_\w+", sql or "", re.IGNORECASE):
            raise Refused(f"{name} is SQLite's own bookkeeping and is never writable; use db.define to "
                          f"create tables of your own")

    @staticmethod
    def _write_authorizer(owner):
        prefix = f"{owner}_"

        def verdict(action, arg1, arg2, db, trigger):
            if action in _WRITE_OK:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_PRAGMA:
                return sqlite3.SQLITE_DENY
            slots = _OWNED.get(action)
            if slots is None:
                return sqlite3.SQLITE_DENY
            if str(db or "main").lower() in TEMP_NAMES:
                return sqlite3.SQLITE_DENY
            for name in (str((arg1, arg2)[i] or "") for i in slots):
                if name.startswith("sqlite_"):            # sqlite_sequence etc., SQLite's own doing
                    continue
                if not name.startswith(prefix):
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        return verdict

    def _explain_write(self, owner):
        def explain(action, a1, a2):
            what = describe(action, a1, a2)
            named = [str((a1, a2)[i] or "") for i in _OWNED.get(action, ())]
            target = next((n for n in named if not n.startswith(f"{owner}_")), None)
            if target is not None and target.startswith("sqlite_"):
                return f"'{owner}' may not {what}: temporary tables and SQLite's own tables are not available"
            if target is not None:
                return (f"'{owner}' may not write to '{target}': a plugin writes only to tables "
                        f"named '{owner}_...' (tried to {what}). Reads are open to every table; to "
                        f"change another plugin's data, call a capability it offers.")
            return f"'{owner}' may not {what}: a write may only INSERT, UPDATE, DELETE, CREATE, ALTER or DROP its own tables"
        return explain

    def write(self, owner, sql, params=None):
        self.check_write(sql)
        with self._guarded(self._write_authorizer(owner), self._explain_write(owner)):
            try:
                cur = self.conn.execute(sql, tuple(params or ()))
                self.conn.commit()
            except sqlite3.ProgrammingError as exc:
                self.conn.rollback()
                if "one statement" in str(exc):
                    raise Refused("db.write runs one statement at a time; use db.define for several DDL statements") from exc
                raise
            except Exception:
                self.conn.rollback()
                raise
        inserted = leading_keyword(sql) in ("INSERT", "REPLACE")
        return {"rows": cur.rowcount if cur.rowcount >= 0 else 0, "last_id": cur.lastrowid if inserted else None}

    def define(self, owner, ddl):
        statements = split_statements(ddl)
        if not statements:
            raise Refused("db.define needs at least one statement")
        for s in statements:
            self.check_write(s)
        with self._guarded(self._write_authorizer(owner), self._explain_write(owner)):
            try:
                self.conn.execute("BEGIN")          # DDL alone would not open one
                for s in statements:
                    self.conn.execute(s)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return len(statements)

    # --- versions ---

    def version(self, owner):
        with self.lock:
            row = self.conn.execute("SELECT version FROM database_versions WHERE owner = ?", (owner,)).fetchone()
        return int(row[0]) if row else 0

    def set_version(self, owner, n):
        with self.lock:
            self.conn.execute("INSERT INTO database_versions (owner, version) VALUES (?, ?) "
                              "ON CONFLICT(owner) DO UPDATE SET version = excluded.version", (owner, int(n)))
            self.conn.commit()
