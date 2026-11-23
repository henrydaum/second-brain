"""The bundled database plugin (bundled/plugins/database): reads open to all, writes to your own tables."""
import shutil
import struct
import textwrap
import threading
from pathlib import Path

import pytest

from floor import installs, paths, store
from floor.dispatch import Dispatcher
from floor.lifecycle import Lifecycle
from floor.policy import Chain
from secondbrain import Failed

SOURCE = Path(__file__).resolve().parent.parent / "bundled" / "plugins" / "database"

# A plugin that hands its caller's SQL to the database; written twice, as 'notes' and 'todo'.
CLIENT = '''
    from secondbrain import Plugin, capability

    class P(Plugin):
        name = "{name}"
        requires = ["db"]

        @capability("{name}")
        def q(self, sdk, sql, params=None, max_rows=500):
            return sdk.db.query(sql, params=params, max_rows=max_rows)

        @capability("{name}")
        def w(self, sdk, sql, params=None):
            return sdk.db.write(sql, params=params)

        @capability("{name}")
        def d(self, sdk, ddl):
            return sdk.db.define(ddl)

        @capability("{name}")
        def v(self, sdk):
            return sdk.db.version()

        @capability("{name}")
        def sv(self, sdk, n):
            return sdk.db.set_version(n)
'''

INSTALLER = '''
    from secondbrain import Plugin, capability

    class P(Plugin):
        name = "diary"
        requires = ["db"]

        def on_install(self, sdk):
            sdk.db.define("CREATE TABLE diary_entries (id INTEGER PRIMARY KEY, text TEXT)")

        def on_uninstall(self, sdk):
            sdk.db.define("DROP TABLE IF EXISTS diary_entries")

        @capability("diary")
        def add(self, sdk, text):
            return sdk.db.write("INSERT INTO diary_entries (text) VALUES (?)", params=[text])
'''


def put(name, text, tree="workspace"):
    folder = paths.tree(tree).path / "plugins"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(textwrap.dedent(text))
    return path


@pytest.fixture
def life(logfile, monkeypatch):
    paths.ensure_layout()
    shutil.copytree(SOURCE, paths.BUNDLED.path / "plugins" / "database")
    monkeypatch.setattr(installs, "PIP", lambda args: (0, ""))
    store.write("settings", {"floor.approval_mode": "yolo"})
    put("notes", CLIENT.format(name="notes"))
    put("todo", CLIENT.format(name="todo"))
    d = Dispatcher()
    life = Lifecycle(d)
    life.start()
    yield life
    life.stop()
    d.close()


def call(life, method, *args, **kwargs):
    return life.dispatcher.dispatch(Chain("user"), method, list(args), kwargs)


def refused(life, method, *args, **kwargs):
    with pytest.raises(Failed) as info:
        call(life, method, *args, **kwargs)
    return str(info.value)


def states(life):
    return {p["name"]: p["state"] for p in life.list()}


# --- the surface ---------------------------------------------------------------------

def test_loads_as_bundled_and_provides_db(life):
    assert states(life)["database"] == "active" and states(life)["notes"] == "active"
    assert (paths.DATA_DIR / "database.db").is_file()


def test_define_write_query_round_trip(life):
    assert call(life, "notes.d", "CREATE TABLE notes_items (id INTEGER PRIMARY KEY, text TEXT, blob BLOB)") == 1
    out = call(life, "notes.w", "INSERT INTO notes_items (text, blob) VALUES (?, ?)", ["hello", b"\x00\xff"])
    assert out == {"rows": 1, "last_id": 1}
    rows = call(life, "notes.q", "SELECT * FROM notes_items")
    assert rows == [{"id": 1, "text": "hello", "blob": b"\x00\xff"}]            # dicts; bytes pass through
    assert call(life, "notes.w", "UPDATE notes_items SET text = ?", ["bye"]) == {"rows": 1, "last_id": None}
    assert call(life, "notes.w", "DELETE FROM notes_items") == {"rows": 1, "last_id": None}
    assert call(life, "todo.q", "SELECT count(*) AS n FROM notes_items") == [{"n": 0}]   # reads are open


def test_version_per_plugin(life):
    assert call(life, "notes.v") == 0
    call(life, "notes.sv", 3)
    assert call(life, "notes.v") == 3 and call(life, "todo.v") == 0
    call(life, "notes.sv", 4)
    assert call(life, "notes.v") == 4


def test_define_takes_several_statements_including_triggers(life):
    ddl = """
        CREATE TABLE notes_items (id INTEGER PRIMARY KEY, text TEXT);
        CREATE TABLE notes_log (id INTEGER PRIMARY KEY, what TEXT);
        CREATE INDEX notes_by_text ON notes_items (text);
        CREATE TRIGGER notes_on_insert AFTER INSERT ON notes_items BEGIN
            INSERT INTO notes_log (what) VALUES ('added'); INSERT INTO notes_log (what) VALUES ('twice');
        END;
        CREATE VIEW notes_view AS SELECT text FROM notes_items;
    """
    assert call(life, "notes.d", ddl) == 5
    call(life, "notes.w", "INSERT INTO notes_items (text) VALUES ('x')")
    assert len(call(life, "notes.q", "SELECT * FROM notes_log")) == 2
    assert call(life, "notes.q", "SELECT * FROM notes_view") == [{"text": "x"}]
    assert call(life, "notes.d", "ALTER TABLE notes_items ADD done INTEGER DEFAULT 0; DROP VIEW notes_view; DROP TABLE notes_log") == 3


def test_define_is_one_transaction(life):
    msg = refused(life, "notes.d", "CREATE TABLE notes_a (x); CREATE TABLE todo_b (x)")
    assert "'notes' may not write to 'todo_b'" in msg
    assert call(life, "notes.q", "SELECT name FROM sqlite_master WHERE name = 'notes_a'") == []


def test_write_runs_one_statement(life):
    call(life, "notes.d", "CREATE TABLE notes_items (x)")
    msg = refused(life, "notes.w", "INSERT INTO notes_items VALUES (1); INSERT INTO notes_items VALUES (2)")
    assert "one statement" in msg
    assert call(life, "notes.q", "SELECT * FROM notes_items") == []


def test_max_rows_caps_at_500_and_can_only_lower(life):
    call(life, "notes.d", "CREATE TABLE notes_n (x)")
    call(life, "notes.w", "INSERT INTO notes_n (x) WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 600) SELECT x FROM c")
    assert len(call(life, "notes.q", "SELECT x FROM notes_n")) == 500
    assert len(call(life, "notes.q", "SELECT x FROM notes_n", max_rows=5000)) == 500
    assert len(call(life, "notes.q", "SELECT x FROM notes_n", max_rows=7)) == 7


def test_vec_cosine(life):
    def vec(*f):
        return struct.pack(f"<{len(f)}f", *f)
    call(life, "notes.d", "CREATE TABLE notes_vec (id INTEGER PRIMARY KEY, v BLOB)")
    call(life, "notes.w", "INSERT INTO notes_vec (v) VALUES (?), (?)", [vec(1, 0), vec(0, 1)])
    rows = call(life, "notes.q", "SELECT id, vec_cosine(v, ?) AS c FROM notes_vec ORDER BY c DESC", [vec(1, 0)])
    assert rows[0] == {"id": 1, "c": 1.0} and rows[1] == {"id": 2, "c": 0.0}
    assert call(life, "notes.q", "SELECT vec_cosine(?, ?) AS c", [b"abc", vec(1)]) == [{"c": None}]


# --- refusals ---------------------------------------------------------------------------

@pytest.fixture
def owned(life):
    call(life, "todo.d", "CREATE TABLE todo_items (id INTEGER PRIMARY KEY, text TEXT)")
    call(life, "todo.w", "INSERT INTO todo_items (text) VALUES ('keep')")
    call(life, "notes.d", "CREATE TABLE notes_items (id INTEGER PRIMARY KEY, text TEXT)")
    return life


CROSS = [
    "INSERT INTO todo_items (text) VALUES ('x')",
    "UPDATE todo_items SET text = 'x'",
    "DELETE FROM todo_items",
    "DROP TABLE todo_items",
    "ALTER TABLE todo_items ADD done INTEGER",
    "ALTER TABLE todo_items RENAME TO notes_stolen",
    "CREATE INDEX notes_idx ON todo_items (text)",
    "CREATE TRIGGER notes_tr AFTER INSERT ON todo_items BEGIN SELECT 1; END",
    "CREATE TRIGGER todo_tr AFTER INSERT ON notes_items BEGIN SELECT 1; END",
    "CREATE VIEW everything AS SELECT * FROM todo_items",
    "CREATE TABLE items (x)",
]


@pytest.mark.parametrize("sql", CROSS)
def test_cross_owner_writes_are_refused_by_the_authorizer(owned, sql):
    life = owned
    for method in ("notes.w", "notes.d"):
        msg = refused(life, method, sql)
        assert "'notes' may not write to '" in msg and "a plugin writes only to tables named 'notes_...'" in msg, msg
    assert call(life, "notes.q", "SELECT text FROM todo_items") == [{"text": "keep"}]
    assert call(life, "notes.q", "SELECT name FROM sqlite_master WHERE name IN ('notes_idx', 'notes_tr', 'todo_tr', 'everything', 'items', 'notes_stolen')") == []


def test_a_trigger_of_mine_cannot_write_to_yours_when_it_fires(owned):
    life = owned
    call(life, "notes.d", "CREATE TRIGGER notes_tr AFTER INSERT ON notes_items BEGIN DELETE FROM todo_items; END")
    msg = refused(life, "notes.w", "INSERT INTO notes_items (text) VALUES ('x')")
    assert "'notes' may not write to 'todo_items'" in msg
    assert call(life, "notes.q", "SELECT count(*) AS n FROM todo_items") == [{"n": 1}]
    assert call(life, "notes.q", "SELECT count(*) AS n FROM notes_items") == [{"n": 0}]


@pytest.mark.parametrize("sql, word", [
    ("PRAGMA foreign_keys = OFF", "PRAGMA"),
    ("PRAGMA writable_schema = ON", "PRAGMA"),
    ("ATTACH DATABASE '/tmp/x.db' AS x", "ATTACH"),
    ("DETACH DATABASE x", "DETACH"),
    ("VACUUM", "VACUUM"),
    ("DELETE FROM sqlite_master", "sqlite_master"),
    ("UPDATE sqlite_schema SET sql = 'x'", "sqlite_schema"),
    ("DELETE FROM sqlite_sequence", "sqlite_sequence"),
    ("CREATE TEMP TABLE notes_t (x)", "temporary"),
    ("BEGIN", "BEGIN"),
])
def test_dangerous_writes_are_refused(owned, sql, word):
    msg = refused(owned, "notes.w", sql)
    assert word in msg, msg


def test_reads_refuse_everything_but_reads(owned):
    life = owned
    assert "PRAGMA table_info" in refused(life, "notes.q", "PRAGMA foreign_keys")
    assert "db.write" in refused(life, "notes.q", "DELETE FROM notes_items")
    assert "db.write" in refused(life, "notes.q", "INSERT INTO notes_items (text) VALUES ('x')")
    assert call(life, "notes.q", "PRAGMA table_info(todo_items)")[0]["name"] == "id"
    names = [r["name"] for r in call(life, "notes.q", "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    assert names == ["database_versions", "notes_items", "todo_items"]
    assert call(life, "notes.q", "SELECT name FROM pragma_table_info('todo_items')") == [{"name": "id"}, {"name": "text"}]


def test_sql_errors_come_back_as_failed(life):
    assert "no such table" in refused(life, "notes.q", "SELECT * FROM notes_nothing")
    assert "syntax" in refused(life, "notes.w", "INSERT INTO notes_items VALUSE (1)")


# --- under load, across reloads, and with the floor's install hooks -------------------------

def test_two_callers_at_once_do_not_corrupt(owned):
    life = owned
    errors = []

    def hammer(name):
        try:
            for i in range(30):
                call(life, f"{name}.w", f"INSERT INTO {name}_items (text) VALUES (?)", [f"{name}{i}"])
                call(life, f"{name}.q", f"SELECT count(*) FROM {name}_items")
        except Exception as exc:                                   # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=hammer, args=(n,)) for n in ("notes", "todo", "notes", "todo")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert call(life, "notes.q", "SELECT count(*) AS n FROM notes_items") == [{"n": 60}]
    assert call(life, "notes.q", "SELECT count(*) AS n FROM todo_items") == [{"n": 61}]
    assert call(life, "notes.q", "PRAGMA table_info(notes_items)")


def test_data_survives_a_reload_of_the_database(owned):
    life = owned
    call(life, "notes.sv", 2)
    life.reload("database")
    assert states(life)["database"] == "active" and states(life)["notes"] == "active"
    assert call(life, "notes.q", "SELECT text FROM todo_items") == [{"text": "keep"}]
    assert call(life, "notes.v") == 2


def test_on_install_creates_and_on_uninstall_drops(life):
    path = put("diary", INSTALLER)
    life.sync()
    assert states(life)["diary"] == "active"
    assert call(life, "diary.add", "dear diary") == {"rows": 1, "last_id": 1}
    life.reload("diary")                                            # on_install does not run again
    assert call(life, "notes.q", "SELECT text FROM diary_entries") == [{"text": "dear diary"}]
    path.unlink()
    life.sync()
    assert "diary" not in states(life) and installs.entry("diary") is None
    assert call(life, "notes.q", "SELECT name FROM sqlite_master WHERE name = 'diary_entries'") == []
