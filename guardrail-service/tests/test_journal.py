import sqlite3

import pytest

from guardrail.config import SqlGuardConfig, WriteGuardConfig
from guardrail.journal import ChangeJournal
from guardrail.write_guard import check_write

KEYS = {"orders": ["o_orderkey"], "lineitem": ["l_orderkey", "l_linenumber"]}


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
        CREATE TABLE orders(o_orderkey INTEGER PRIMARY KEY, o_custkey INT, o_comment TEXT, o_doc BLOB);
        CREATE TABLE lineitem(l_orderkey INT REFERENCES orders(o_orderkey), l_linenumber INT, l_qty REAL,
                              PRIMARY KEY (l_orderkey, l_linenumber));
        CREATE TABLE notes(id INTEGER PRIMARY KEY, body TEXT);
    """)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)",
                    [(k, 1 + k % 3, f"order {k}", bytes([k])) for k in range(1, 31)])
    con.executemany("INSERT INTO lineitem VALUES (?, ?, ?)", [(k, n, 1.5 * n) for k in range(1, 11) for n in (1, 2)])
    con.commit()
    return con


def table(con, name):
    return con.execute(f"SELECT * FROM {name} ORDER BY 1, 2").fetchall()


def test_update_is_journaled_and_undone(con):
    j, start = ChangeJournal(con, KEYS), table(con, "orders")
    done = j.apply("s1", "UPDATE orders SET o_comment = 'held' WHERE o_custkey = 2", max_rows=100)
    assert done.applied and (done.action, done.operation, done.table, done.rows) == (1, "update", "orders", 10)
    assert con.execute("SELECT COUNT(*) FROM orders WHERE o_comment = 'held'").fetchone()[0] == 10
    assert [e["key"] for e in j.entries("s1")] == [[k] for k in range(1, 31) if 1 + k % 3 == 2]
    report = j.undo("s1")
    assert report.restored == 10 and not report.conflicts
    assert table(con, "orders") == start              # blobs included
    assert all(e["undone"] for e in j.entries("s1")) and j.undo("s1").restored == 0


def test_insert_and_delete_are_undone(con):
    j, orders, items = ChangeJournal(con, KEYS), table(con, "orders"), table(con, "lineitem")
    assert j.apply("s1", "INSERT INTO orders (o_orderkey, o_custkey) VALUES (101, 1), (102, 2)", max_rows=5).rows == 2
    assert j.apply("s1", "DELETE FROM lineitem WHERE l_orderkey = 3", max_rows=5).rows == 2
    assert len(table(con, "orders")) == 32 and len(table(con, "lineitem")) == 18
    assert j.undo("s1").restored == 4
    assert table(con, "orders") == orders and table(con, "lineitem") == items


def test_guard_preflight_and_journal_agree_on_the_rows(con):
    write = WriteGuardConfig(enabled=True, writable_tables={"lineitem": ["delete"]})
    sql = "DELETE FROM lineitem WHERE l_orderkey IN (SELECT o_orderkey FROM orders WHERE o_custkey = 2)"
    verdict = check_write(sql, write, SqlGuardConfig(dialect="sqlite", allowed_tables=["orders", "lineitem"]))
    expected = con.execute(verdict.preflight_sql).fetchone()[0]
    done = ChangeJournal(con, KEYS).apply("s1", sql, max_rows=write.max_rows_per_statement)
    assert verdict.decision == "allow" and done.applied and done.rows == expected == 8


def test_blast_radius_is_refused_before_commit(con):
    j, start = ChangeJournal(con, KEYS), table(con, "orders")
    done = j.apply("s1", "UPDATE orders SET o_comment = 'x' WHERE o_orderkey > 0", max_rows=20)
    assert not done.applied and done.reasons == ["statement would change 30 rows; the maximum is 20"]
    many = "INSERT INTO orders (o_orderkey) VALUES " + ", ".join(f"({k})" for k in range(200, 206))
    assert not j.apply("s1", many, max_rows=5).applied
    assert table(con, "orders") == start and j.entries("s1") == [] and not con.in_transaction


def test_undo_is_scoped_to_one_session(con):
    j = ChangeJournal(con, KEYS)
    j.apply("agent", "UPDATE orders SET o_comment = 'wrong' WHERE o_orderkey <= 10", max_rows=100)
    j.apply("clerk", "UPDATE orders SET o_comment = 'fixed by clerk' WHERE o_orderkey = 4", max_rows=100)
    j.apply("clerk", "UPDATE orders SET o_custkey = 9 WHERE o_orderkey = 20", max_rows=100)
    j.apply("clerk", "INSERT INTO orders (o_orderkey, o_comment) VALUES (500, 'new')", max_rows=100)
    report = j.undo("agent")
    assert report.restored == 9                       # every row only the agent touched
    assert [(c.key, c.reason) for c in report.conflicts] == [([4], "the row has changed since")]
    rows = dict(con.execute("SELECT o_orderkey, o_comment FROM orders"))
    assert rows[1] == "order 1" and rows[10] == "order 10"
    assert rows[4] == "fixed by clerk" and rows[500] == "new"            # later work is kept
    assert con.execute("SELECT o_custkey FROM orders WHERE o_orderkey = 20").fetchone()[0] == 9


def test_undo_unwinds_repeated_changes_to_a_row_newest_first(con):
    j = ChangeJournal(con, KEYS)
    j.apply("s1", "UPDATE orders SET o_comment = 'a' WHERE o_orderkey = 1", max_rows=1)
    j.apply("s1", "UPDATE orders SET o_comment = 'b' WHERE o_orderkey = 1", max_rows=1)
    j.apply("s1", "DELETE FROM orders WHERE o_orderkey = 30", max_rows=1)
    assert j.undo("s1", actions=[3]).restored == 1
    assert con.execute("SELECT o_comment FROM orders WHERE o_orderkey = 1").fetchone()[0] == "b"
    report = j.undo("s1")                             # b -> a -> original, not a conflict
    assert report.restored == 2 and not report.conflicts
    assert con.execute("SELECT o_comment FROM orders WHERE o_orderkey IN (1, 30) ORDER BY 1").fetchall() == \
        [("order 1",), ("order 30",)]


def test_dry_run_reports_without_changing_anything(con):
    j = ChangeJournal(con, KEYS)
    j.apply("s1", "DELETE FROM orders WHERE o_orderkey = 30", max_rows=1)
    j.apply("s1", "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1", max_rows=1)
    con.execute("INSERT INTO orders (o_orderkey, o_comment) VALUES (30, 'reused')")
    con.commit()
    now = table(con, "orders")
    report = j.undo("s1", dry_run=True)
    assert report.dry_run and report.restored == 1
    assert [(c.action, c.reason) for c in report.conflicts] == [(1, "a row with this key exists again")]
    assert table(con, "orders") == now and not any(e["undone"] for e in j.entries("s1"))
    assert j.undo("s1").restored == 1 and [e["undone"] for e in j.entries("s1")] == [False, True]


def test_undo_conflicts_when_restoring_would_break_a_constraint_or_cascade(con):
    j = ChangeJournal(con, KEYS)
    j.apply("s1", "INSERT INTO orders (o_orderkey) VALUES (700)", max_rows=1)
    con.execute("INSERT INTO lineitem VALUES (700, 1, 2.0)")             # someone now depends on the row
    con.commit()
    report = j.undo("s1")
    assert report.restored == 0 and report.conflicts[0].reason == "FOREIGN KEY constraint failed"
    assert con.execute("SELECT COUNT(*) FROM orders WHERE o_orderkey = 700").fetchone()[0] == 1


def test_undo_conflicts_when_it_would_remove_rows_added_since(con):
    con.execute("CREATE TABLE tags(o_orderkey INT REFERENCES orders(o_orderkey) ON DELETE CASCADE, tag TEXT)")
    j = ChangeJournal(con, KEYS)
    j.apply("s1", "INSERT INTO orders (o_orderkey) VALUES (700)", max_rows=1)
    con.execute("INSERT INTO tags VALUES (700, 'urgent')")
    con.commit()
    report = j.undo("s1")
    assert report.restored == 0 and "would change other rows" in report.conflicts[0].reason
    assert table(con, "tags") == [(700, "urgent")]
    assert con.execute("SELECT COUNT(*) FROM orders WHERE o_orderkey = 700").fetchone()[0] == 1


def test_a_damaged_journal_entry_is_not_restored(con):
    j = ChangeJournal(con, KEYS)
    j.apply("s1", "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1", max_rows=1)
    con.execute("UPDATE guardrail_change_journal SET before = replace(before, 'order 1', 'forged')")
    con.commit()
    report = j.undo("s1")
    assert report.restored == 0 and report.conflicts[0].reason == "the restored row does not match its before-image"
    assert con.execute("SELECT o_comment FROM orders WHERE o_orderkey = 1").fetchone()[0] == "x"


def test_side_effects_outside_the_target_are_refused(con):
    con.execute("CREATE TRIGGER t AFTER UPDATE ON orders BEGIN INSERT INTO notes(body) VALUES ('x'); END")
    j = ChangeJournal(con, {**KEYS, "notes": ["id"]})
    done = j.apply("s1", "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1", max_rows=5)
    assert not done.applied and "trigger or a cascade" in done.reasons[0]
    assert table(con, "notes") == [] and j.entries("s1") == []


@pytest.mark.parametrize("sql, reason", [
    ("UPDATE notes SET body = 'x' WHERE id = 1", "no key declared for table notes"),
    ("UPDATE guardrail_change_journal SET session = 'x' WHERE id = 1", "no key declared"),
    ("UPDATE orders SET o_orderkey = 99 WHERE o_orderkey = 1", "may not change a key column"),
    ("DROP TABLE orders", "only INSERT, UPDATE and DELETE"),
    ("INSERT OR REPLACE INTO orders (o_orderkey) VALUES (1)", "unsupported clause in INSERT"),
    ("UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1; DELETE FROM orders", "exactly one statement"),
])
def test_statements_the_journal_cannot_account_for_are_refused(con, sql, reason):
    start = table(con, "orders")
    done = ChangeJournal(con, KEYS).apply("s1", sql, max_rows=100)
    assert not done.applied and reason in done.reasons[0] and table(con, "orders") == start


def test_the_journal_table_cannot_be_changed_through_the_journal(con):
    j = ChangeJournal(con, {**KEYS, "guardrail_change_journal": ["id"]})
    j.apply("s1", "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1", max_rows=1)
    assert not j.apply("s1", "DELETE FROM guardrail_change_journal WHERE id = 1", max_rows=1).applied
    assert len(j.entries("s1")) == 1


def test_a_failed_statement_leaves_no_journal_entry(con):
    j = ChangeJournal(con, KEYS)
    with pytest.raises(sqlite3.IntegrityError):
        j.apply("s1", "INSERT INTO orders (o_orderkey) VALUES (900), (1)", max_rows=5)
    assert j.entries("s1") == [] and not con.in_transaction
    assert con.execute("SELECT COUNT(*) FROM orders WHERE o_orderkey = 900").fetchone()[0] == 0
