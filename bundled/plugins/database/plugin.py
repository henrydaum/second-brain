"""The bundled database: one SQLite file every plugin may read, and tables each
plugin owns by name (`notes` owns `notes_items`, `notes_tags`...)."""

from kernel import Plugin, capability

from .engine import Engine, Refused


class Database(Plugin):
    name = "database"
    description = "A shared SQLite database: read any table, write your own."
    storage = True                     # the file lives in the plugin's own folder: uninstalling it deletes every table

    def on_load(self, sdk):
        self.engine = Engine(sdk.paths.get("storage") + "/database.db")

    def on_unload(self, sdk):
        self.engine.close()

    def _run(self, sdk, work):
        try:
            return work()
        except Refused as exc:
            raise sdk.Failed(str(exc), "invalid_argument") from None
        except Exception as exc:                                   # sqlite3's own errors
            raise sdk.Failed(f"{type(exc).__name__}: {exc}", "failed") from None

    @capability("db", label="read rows from the database")
    def query(self, sdk, sql: str, params: list | None = None, max_rows: int = 500) -> list:
        """Run a read-only SQL statement and return its rows.

        Every table is readable, including other plugins' tables, sqlite_master
        (for the schema) and pragma_table_info('<table>'). The function
        vec_cosine(blob, blob) gives the cosine similarity of two float32 vectors.

        Args:
            sql: One SELECT, WITH or EXPLAIN statement (or PRAGMA table_info(<table>)).
                Use ? placeholders for values.
            params: Values for the placeholders, in order. Bytes are fine.
            max_rows: At most this many rows come back; 500 is the ceiling.

        Returns:
            A list of rows, each a dict of column name to value.
        """
        return self._run(sdk, lambda: self.engine.query(sql, params, max_rows))

    @capability("db", label="change rows in its own tables")
    def write(self, sdk, sql: str, params: list | None = None) -> dict:
        """Run one INSERT, UPDATE or DELETE on a table you own.

        You own the tables whose names start with your plugin's name and an
        underscore ("notes_items" belongs to "notes"). Writing to any other
        table is refused; to change another plugin's data, call a capability
        it offers. PRAGMA, ATTACH, VACUUM and SQLite's own tables are refused.

        Args:
            sql: One statement with ? placeholders.
            params: Values for the placeholders, in order. Bytes are fine.

        Returns:
            {"rows": how many rows changed, "last_id": the rowid of an inserted row, or None}.
        """
        return self._run(sdk, lambda: self.engine.write(sdk.caller, sql, params))

    @capability("db", label="create, alter or drop its own tables")
    def define(self, sdk, ddl: str) -> int:
        """Run CREATE / ALTER / DROP statements on tables, indexes, triggers and views you own.

        Every object must be named "<your plugin name>_...", and an index or
        trigger must be on a table of yours too. Several statements may be
        given, separated by semicolons; they run as one transaction. Use
        db.version() to run a migration only once.

        Args:
            ddl: The statements, e.g. "CREATE TABLE IF NOT EXISTS notes_items (id INTEGER PRIMARY KEY, text TEXT)".

        Returns:
            The number of statements run.
        """
        return self._run(sdk, lambda: self.engine.define(sdk.caller, ddl))

    @capability("db", label="read its own schema version")
    def version(self, sdk) -> int:
        """Your schema's version number, 0 until you set one.

        Returns:
            The version last stored with db.set_version, or 0.
        """
        return self._run(sdk, lambda: self.engine.version(sdk.caller))

    @capability("db", label="record its own schema version")
    def set_version(self, sdk, version: int) -> None:
        """Record your schema's version after a migration.

        Args:
            version: The new version number (a whole number).
        """
        return self._run(sdk, lambda: self.engine.set_version(sdk.caller, version))
