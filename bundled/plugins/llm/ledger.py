"""Token use: every model call that ends, one row in the database, with what the backend said it read and wrote.

The numbers are the provider's own when it gives them: input (all of it, the cached part included), cached (the part
of the input read from the provider's cache), output (reasoning included) and cache_write (input written to the cache,
which only some providers count, Anthropic among them). A backend that says nothing is guessed at four characters a
token, and the row is marked estimated. A call cut off before its end (a stop, a failure) is not counted.

A conversation's count starts again at its latest compaction (the Compacted node the agent appends, heard by the
plugin's observer); a compaction taken back with undo is not noticed, so its count stays started again.
"""

import json
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_usage (
    at REAL NOT NULL, model TEXT NOT NULL, profile TEXT NOT NULL, backend TEXT NOT NULL, provider TEXT NOT NULL,
    conversation TEXT NOT NULL, input INTEGER NOT NULL, cached INTEGER NOT NULL, output INTEGER NOT NULL,
    cache_write INTEGER NOT NULL, estimated INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS llm_usage_by_conversation ON llm_usage (conversation, at);
CREATE INDEX IF NOT EXISTS llm_usage_by_time ON llm_usage (at);
CREATE TABLE IF NOT EXISTS llm_compactions (conversation TEXT PRIMARY KEY, at REAL NOT NULL)
"""
DROP = ("DROP INDEX IF EXISTS llm_usage_by_conversation; DROP INDEX IF EXISTS llm_usage_by_time; "
        "DROP TABLE IF EXISTS llm_usage; DROP TABLE IF EXISTS llm_compactions")

COUNTS = ("input", "cached", "output", "cache_write")
SUMS = "COUNT(*) AS calls, " + ", ".join(f"COALESCE(SUM({c}), 0) AS {c}" for c in COUNTS) + \
       ", COALESCE(MAX(estimated), 0) AS estimated"
CHARS_PER_TOKEN = 4


def _whole(value):
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0


def counts(done, messages, tools):
    """{input, cached, output, cache_write, estimated} for one call: the backend's usage, or a guess when it gave
    none (no input and no output counted)."""
    usage = done.get("usage") if isinstance(done.get("usage"), dict) else {}
    row = {"input": _whole(usage.get("input_tokens")), "cached": _whole(usage.get("cached_tokens")),
           "output": _whole(usage.get("output_tokens")), "cache_write": _whole(usage.get("cache_write_tokens")),
           "estimated": 0}
    if row["input"] or row["output"]:
        row["cached"] = min(row["cached"], row["input"])
        return row
    sent = sum(len(m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"), default=str))
               + len(json.dumps(m.get("tool_calls") or "", default=str)) for m in messages)
    sent += len(json.dumps(tools, default=str)) if tools else 0
    said = len(done.get("text") or "") + len(done.get("reasoning") or "") + len(json.dumps(done.get("tool_calls") or ""))
    return {"input": sent // CHARS_PER_TOKEN, "cached": 0, "output": said // CHARS_PER_TOKEN, "cache_write": 0,
            "estimated": 1}


def record(sdk, row):
    """Write one call's row: row holds model, profile, backend, provider, conversation and the counts."""
    sdk.db.write("INSERT INTO llm_usage (at, model, profile, backend, provider, conversation, input, cached, output, "
                 "cache_write, estimated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 [time.time(), row["model"], row["profile"], row["backend"], row["provider"], row["conversation"],
                  row["input"], row["cached"], row["output"], row["cache_write"], row["estimated"]])


def compacted(sdk, conversation):
    """Start a conversation's count again from now."""
    sdk.db.write("INSERT INTO llm_compactions (conversation, at) VALUES (?, ?) "
                 "ON CONFLICT (conversation) DO UPDATE SET at = excluded.at", [conversation, time.time()])


def _totals(row):
    out = {k: int(row.get(k) or 0) for k in ("calls",) + COUNTS}
    out["estimated"] = bool(row.get("estimated"))
    return out


def conversation(sdk, conversation):
    """A conversation's sums since its latest compaction, and its latest call."""
    since = sdk.db.query("SELECT at FROM llm_compactions WHERE conversation = ?", [conversation])
    since = float(since[0]["at"]) if since else 0.0
    sums = sdk.db.query(f"SELECT {SUMS} FROM llm_usage WHERE conversation = ? AND at > ?", [conversation, since])
    last = sdk.db.query("SELECT model, profile, input, output FROM llm_usage WHERE conversation = ? AND at > ? "
                        "ORDER BY at DESC LIMIT 1", [conversation, since])
    last = last[0] if last else {}
    return {"conversation": conversation, "since": since, **_totals(sums[0] if sums else {}),
            "context": int(last.get("input") or 0) + int(last.get("output") or 0),
            "model": last.get("model") or "", "profile": last.get("profile") or ""}


def report(sdk, days):
    """Every call's sums over the last days (0: all of them): in all, by model, and by day."""
    since = time.time() - days * 86400 if days > 0 else 0.0
    total = sdk.db.query(f"SELECT {SUMS} FROM llm_usage WHERE at > ?", [since])
    models = sdk.db.query(f"SELECT model, backend, provider, MAX(at) AS last, {SUMS} FROM llm_usage WHERE at > ? "
                          "GROUP BY model, backend, provider ORDER BY input + output DESC", [since])
    by_day = sdk.db.query(f"SELECT date(at, 'unixepoch', 'localtime') AS day, {SUMS} FROM llm_usage WHERE at > ? "
                          "GROUP BY day ORDER BY day DESC", [since], max_rows=400)
    return {"days": days, "total": _totals(total[0] if total else {}),
            "models": [{"model": r["model"], "backend": r["backend"], "provider": r["provider"],
                        "last": float(r["last"] or 0), **_totals(r)} for r in models],
            "by_day": [{"day": r["day"], **_totals(r)} for r in by_day]}
