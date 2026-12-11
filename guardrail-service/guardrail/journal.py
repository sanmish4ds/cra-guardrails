"""Change journal and scoped undo for guarded writes (research prototype).

write_guard decides whether a statement may run. This module is for the
component that runs it. It applies one INSERT, UPDATE or DELETE and, in the
same transaction, records every affected row as it was before and after, so
a change is never committed without its journal entry. A journaled change
can then be undone without restoring the database.

  apply(session, sql, max_rows)
      Counts the rows the statement touches inside the transaction that
      would commit it. Refuses the statement beyond max_rows, or if it
      changes rows the journal cannot see (triggers, cascades). Otherwise
      journals the rows and commits.
  undo(session, actions)
      Puts back only the rows those actions changed, newest first, and checks
      every restored row against the checksum of its before-image. A row that
      something else has changed since is reported as a conflict and left as
      it is.
  entries(session)
      What a session changed, one item per row.

What runs is the statement as parsed and regenerated, not the text received,
so the before-image query and the write share one WHERE clause and describe
the same rows.

Reference implementation for SQLite through the standard library's sqlite3
(SQLite 3.35 or newer, for RETURNING), on a connection that is not inside a
transaction when a method is called. The journal table holds row images, so
it lives in the database it protects, under the same access controls; the
service's audit log still stores hashes only.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field

from sqlglot import exp

from .audit import sha
from .write_guard import ParsedWrite, parse_write

DIALECT = "sqlite"


@dataclass
class Applied:
    applied: bool
    reasons: list[str] = field(default_factory=list)
    action: int | None = None                       # the statement's number within its session
    operation: str | None = None
    table: str | None = None
    rows: int = 0


@dataclass
class Conflict:
    action: int
    table: str
    key: list
    reason: str


@dataclass
class UndoReport:
    restored: int = 0                               # rows put back and verified against their before-image
    conflicts: list[Conflict] = field(default_factory=list)
    dry_run: bool = False


class _Refused(Exception):
    """Raised inside a transaction to roll it back and report why."""


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _encode(image: dict | list) -> str:
    """Canonical JSON of a row or a key. SQLite values are JSON scalars except BLOBs."""
    def blob(v):
        if isinstance(v, (bytes, bytearray, memoryview)):
            return {"$bytes": base64.b64encode(bytes(v)).decode("ascii")}
        raise TypeError(f"cannot journal a value of type {type(v).__name__}")
    return json.dumps(image, sort_keys=True, separators=(",", ":"), default=blob)


def _value(v):
    return base64.b64decode(v["$bytes"]) if isinstance(v, dict) else v


def _decode(text: str) -> dict | list:
    image = json.loads(text)
    if isinstance(image, dict):
        return {k: _value(v) for k, v in image.items()}
    return [_value(v) for v in image]


def _checksum(row: dict | None) -> str | None:
    return None if row is None else hashlib.sha256(_encode(row).encode("utf-8")).hexdigest()


class ChangeJournal:
    def __init__(self, con: sqlite3.Connection, keys: dict[str, list[str]],
                 table: str = "guardrail_change_journal", clock=time.time):
        """`keys` maps each table that may be changed to the columns that identify one of its rows."""
        self.con, self.clock = con, clock
        self.keys = {t.lower(): list(cols) for t, cols in keys.items()}
        self.name, self.journal = table.lower(), _quote(table)
        con.execute(f"""CREATE TABLE IF NOT EXISTS {self.journal} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            session TEXT NOT NULL,
            action INTEGER NOT NULL,
            statement_sha256 TEXT NOT NULL,
            op TEXT NOT NULL,
            tbl TEXT NOT NULL,
            row_key TEXT NOT NULL,
            before TEXT, before_sha256 TEXT,
            after TEXT, after_sha256 TEXT,
            undone_ts REAL)""")

    # -- reading rows ------------------------------------------------------

    def _begin(self) -> None:
        if self.con.in_transaction:
            raise RuntimeError("the connection has an open transaction; commit or roll it back first")
        self.con.execute("BEGIN IMMEDIATE")          # no other writer between the before-image and the write

    @staticmethod
    def _rows(cur: sqlite3.Cursor) -> list[dict]:
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def _key_columns(self, table: str, row: dict) -> list[str]:
        """The declared key columns, spelled as the table spells them."""
        actual = {c.lower(): c for c in row}
        missing = [k for k in self.keys[table.lower()] if k.lower() not in actual]
        if missing:
            raise _Refused(f"key column not found in {table}: {', '.join(missing)}")
        return [actual[k.lower()] for k in self.keys[table.lower()]]

    def _where_key(self, table: str) -> str:
        if table.lower() not in self.keys:
            raise _Refused(f"no key declared for table {table}")
        return " AND ".join(f"{_quote(k)} = ?" for k in self.keys[table.lower()])

    def _fetch(self, table: str, key: list) -> dict | None:
        rows = self._rows(self.con.execute(f"SELECT * FROM {_quote(table)} WHERE {self._where_key(table)}", key))
        if len(rows) > 1:
            raise _Refused(f"the key declared for {table} does not identify one row")
        return rows[0] if rows else None

    def _matching(self, parsed: ParsedWrite) -> list[dict]:
        """Rows an UPDATE or DELETE is about to change."""
        query = exp.select("*").from_(parsed.target.copy())
        if parsed.where is not None:
            query = query.where(parsed.where.copy())
        return self._rows(self.con.execute(query.sql(dialect=DIALECT)))

    # -- applying a change -------------------------------------------------

    def apply(self, session: str, sql: str, *, max_rows: int) -> Applied:
        parsed, reasons = parse_write(sql, DIALECT)
        if parsed is None:
            return Applied(False, reasons)
        op, table = parsed.operation, parsed.target.name
        if parsed.target.db or table.lower() not in self.keys or table.lower() == self.name:
            return Applied(False, [f"no key declared for table {parsed.target.sql(dialect=DIALECT)}; "
                                   "its rows cannot be journaled"], operation=op, table=table)
        if op == "update" and set(parsed.columns) & {k.lower() for k in self.keys[table.lower()]}:
            return Applied(False, ["UPDATE may not change a key column"], operation=op, table=table)
        statement = parsed.tree.copy()
        if op == "insert":                           # the only way to learn which rows an INSERT created
            statement.set("returning", exp.Returning(expressions=[exp.Star()]))

        self._begin()
        try:
            before = [] if op == "insert" else self._matching(parsed)
            if len(before) > max_rows:
                raise _Refused(f"statement would change {len(before)} rows; the maximum is {max_rows}")
            mark = self.con.total_changes
            cur = self.con.execute(statement.sql(dialect=DIALECT))
            after = self._rows(cur) if op == "insert" else []
            changed = len(after) if op == "insert" else cur.rowcount
            if op == "insert" and changed > max_rows:
                raise _Refused(f"statement would insert {changed} rows; the maximum is {max_rows}")
            if op != "insert" and changed != len(before):
                raise _Refused(f"statement changed {changed} rows but {len(before)} were read for the journal")
            if self.con.total_changes - mark != changed:
                raise _Refused("statement changes rows outside its target (a trigger or a cascade); "
                               "they cannot be journaled")
            if not changed:
                self.con.rollback()
                return Applied(True, [], None, op, table, 0)

            cols = self._key_columns(table, (before or after)[0])
            keys = [[row[c] for c in cols] for row in (before or after)]
            if len({_encode(k) for k in keys}) != len(keys):
                raise _Refused(f"the key declared for {table} does not identify one row")
            if op == "update":
                after = [self._fetch(table, k) for k in keys]
            images = zip(keys, before or [None] * len(keys), after or [None] * len(keys))
            action = self.con.execute(f"SELECT COALESCE(MAX(action), 0) + 1 FROM {self.journal} WHERE session = ?",
                                      (session,)).fetchone()[0]
            ts, statement_sha = self.clock(), sha(sql)
            self.con.executemany(
                f"INSERT INTO {self.journal} (ts, session, action, statement_sha256, op, tbl, row_key, "
                "before, before_sha256, after, after_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(ts, session, action, statement_sha, op, table, _encode(k),
                  b and _encode(b), _checksum(b), a and _encode(a), _checksum(a)) for k, b, a in images])
            self.con.commit()
            return Applied(True, [], action, op, table, changed)
        except _Refused as e:
            self.con.rollback()
            return Applied(False, [str(e)], operation=op, table=table)
        except BaseException:
            self.con.rollback()
            raise

    # -- undoing changes ---------------------------------------------------

    def _restore(self, op: str, table: str, key: list, before: dict | None) -> None:
        t = _quote(table)
        if op == "insert":
            self.con.execute(f"DELETE FROM {t} WHERE {self._where_key(table)}", key)
        elif op == "update":
            sets = ", ".join(f"{_quote(c)} = ?" for c in before)
            self.con.execute(f"UPDATE {t} SET {sets} WHERE {self._where_key(table)}", [*before.values(), *key])
        else:
            cols = ", ".join(_quote(c) for c in before)
            marks = ", ".join("?" * len(before))
            self.con.execute(f"INSERT INTO {t} ({cols}) VALUES ({marks})", list(before.values()))

    def undo(self, session: str, actions: list[int] | None = None, dry_run: bool = False) -> UndoReport:
        """Undo a session's changes (or only the listed actions). With dry_run nothing is kept:
        the report says what would be restored and what would conflict."""
        query = (f"SELECT id, action, op, tbl, row_key, before, before_sha256, after_sha256 FROM {self.journal} "
                 "WHERE session = ? AND undone_ts IS NULL")
        args: list = [session]
        if actions is not None:
            query += f" AND action IN ({', '.join('?' * len(actions))})"
            args += actions
        report = UndoReport(dry_run=dry_run)
        self._begin()
        try:
            entries = self.con.execute(query + " ORDER BY id DESC", args).fetchall()
            for entry, action, op, table, row_key, before, before_sha, after_sha in entries:
                key = _decode(row_key)
                self.con.execute("SAVEPOINT undo_row")
                try:
                    current = self._fetch(table, key)
                    if _checksum(current) != after_sha:
                        raise _Refused("the row no longer exists" if current is None else
                                       "a row with this key exists again" if after_sha is None else
                                       "the row has changed since")
                    mark = self.con.total_changes
                    self._restore(op, table, key, before and _decode(before))
                    if self.con.total_changes - mark != 1:
                        raise _Refused("undoing it would change other rows (a trigger or a cascade)")
                    if _checksum(self._fetch(table, key)) != before_sha:
                        raise _Refused("the restored row does not match its before-image")
                except (_Refused, sqlite3.IntegrityError) as e:
                    self.con.execute("ROLLBACK TO undo_row")
                    report.conflicts.append(Conflict(action, table, key, str(e)))
                else:
                    self.con.execute(f"UPDATE {self.journal} SET undone_ts = ? WHERE id = ?", (self.clock(), entry))
                    report.restored += 1
                finally:
                    self.con.execute("RELEASE undo_row")
            self.con.rollback() if dry_run else self.con.commit()
            return report
        except BaseException:
            self.con.rollback()
            raise

    def entries(self, session: str) -> list[dict]:
        """One item per row the session changed, oldest first. Row images stay in the journal table."""
        rows = self.con.execute(
            f"SELECT action, ts, op, tbl, row_key, statement_sha256, undone_ts FROM {self.journal} "
            "WHERE session = ? ORDER BY id", (session,)).fetchall()
        return [{"action": a, "ts": ts, "operation": op, "table": t, "key": _decode(k),
                 "statement_sha256": s, "undone": u is not None} for a, ts, op, t, k, s, u in rows]
