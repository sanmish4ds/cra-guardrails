from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from guardrail.app import create_app
from guardrail.config import load_policy
from guardrail.session import ChangeLedger
from guardrail.write_guard import check_write

POLICY = load_policy(Path(__file__).resolve().parents[1] / "policy.example.yaml")
POLICY.write_guard.enabled = True                 # the example ships with writes turned off
SQL, WRITE = POLICY.sql_guard, POLICY.write_guard
KEY = {"X-API-Key": "test-key"}
UPDATE = "UPDATE orders SET o_comment = 'checked' WHERE o_custkey = 7"
DELETE = "DELETE FROM lineitem WHERE l_orderkey = 5"


def client(tmp_path, monkeypatch, **overrides) -> TestClient:
    monkeypatch.setenv("GUARDRAIL_API_KEYS", "test-key")
    pol = POLICY.model_copy(deep=True)
    pol.service.audit_log = str(tmp_path / "audit.jsonl")
    pol.text_guard.backend = "none"
    for k, v in overrides.items():
        setattr(pol.write_guard, k, v)
    return TestClient(create_app(pol))


def post(c, path, **body):
    return c.post(path, json={"subject": "u1", **body}, headers=KEY).json()


@pytest.mark.parametrize("sql", [
    "UPDATE orders SET o_comment = 'x'",                                   # no WHERE
    "UPDATE orders SET o_comment = 'x' WHERE 1 = 1",                       # WHERE restricts nothing
    "DELETE FROM lineitem",
    "DELETE FROM orders WHERE o_orderkey = 1",                             # orders is insert/update only
    "UPDATE customer SET c_acctbal = 0 WHERE c_custkey = 1",               # not a writable table
    "UPDATE orders SET o_custkey = 2 WHERE o_orderkey = 1",                # protected column
    "DROP TABLE orders", "TRUNCATE TABLE lineitem", "SELECT o_orderkey FROM orders",
    "MERGE INTO orders o USING customer c ON (o.o_custkey = c.c_custkey) "
    "WHEN MATCHED THEN UPDATE SET o.o_comment = 'x'",
    "UPDATE orders SET o_comment = 'x' FROM customer c WHERE c.c_custkey = orders.o_custkey",
    "DELETE FROM lineitem USING orders o WHERE o.o_orderkey = lineitem.l_orderkey",
    "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1 RETURNING *",
    "UPDATE orders SET o_comment = 'x' WHERE o_orderkey = 1; DELETE FROM lineitem WHERE l_orderkey = 1",
    "DELETE FROM lineitem WHERE l_orderkey IN (SELECT id FROM payroll)",    # reads outside the read policy
    "UPDATE orders SET o_comment = (SELECT UTL_HTTP.REQUEST('http://x') FROM dual) WHERE o_orderkey = 1",
    "INSERT INTO orders SELECT * FROM customer WHERE c_custkey < 5",        # SELECT * with no row limit
    "UPDATE orders SET o_comment = DBMS_RANDOM.STRING('a', 5) WHERE o_orderkey = 1",
    "UPDAT orders",
])
def test_write_blocked(sql):
    assert check_write(sql, WRITE, SQL).decision == "block"


def test_writes_are_off_by_default():
    off = WRITE.model_copy(update={"enabled": False})
    assert check_write(UPDATE, off, SQL).reasons == ["writes are not enabled in this policy"]


def test_preflight_counts_the_rows_a_statement_would_change():
    v = check_write("UPDATE orders o SET o_comment = 'x' WHERE o.o_custkey = 7", WRITE, SQL)
    assert v.decision == "allow" and (v.operation, v.table, v.columns) == ("update", "orders", ["o_comment"])
    assert v.rows is None and v.preflight_sql == "SELECT COUNT(*) FROM orders o WHERE o.o_custkey = 7"
    v = check_write("DELETE FROM lineitem WHERE l_orderkey IN (SELECT o_orderkey FROM orders WHERE o_custkey = 7)",
                    WRITE, SQL)
    assert v.decision == "allow" and v.preflight_sql.startswith("SELECT COUNT(*) FROM lineitem WHERE l_orderkey IN")


def test_insert_rows_are_counted_from_values_or_by_preflight():
    v = check_write("INSERT INTO orders (o_orderkey, o_comment) VALUES (1, 'a'), (2, 'b')", WRITE, SQL)
    assert v.decision == "allow" and v.rows == 2 and v.preflight_sql is None
    v = check_write("INSERT INTO lineitem (l_orderkey) SELECT o_orderkey FROM orders WHERE o_custkey = 7", WRITE, SQL)
    assert v.rows is None
    assert v.preflight_sql == "SELECT COUNT(*) FROM (SELECT o_orderkey FROM orders WHERE o_custkey = 7) new_rows"


def test_subquery_is_held_to_the_read_policy():
    v = check_write("UPDATE orders o SET o_comment = (SELECT c_phone FROM customer c WHERE c.c_custkey = o.o_custkey) "
                    "WHERE o.o_orderkey = 1", WRITE, SQL)
    assert v.decision == "warn" and v.reasons == ["in a subquery: sensitive columns: c_phone"]


def test_endpoint_fails_closed_until_the_count_is_known(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    r = post(c, "/v1/check/sql-write", sql=UPDATE)
    assert r["decision"] == "block" and "pre-flight count required" in r["reasons"][0]
    assert r["detail"]["preflight_sql"] == "SELECT COUNT(*) FROM orders WHERE o_custkey = 7"
    assert post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=40)["decision"] == "allow"
    over = post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=101)
    assert over["decision"] == "block" and "maximum is 100" in over["reasons"][0]
    known = post(c, "/v1/check/sql-write", sql="INSERT INTO orders (o_orderkey) VALUES (1), (2)")
    assert known["decision"] == "allow" and known["detail"]["rows"] == 2


def test_change_budget_catches_a_change_spread_over_small_statements(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch, rows_changed_warn=100, rows_changed_block=200)
    for _ in range(4):                                # 4 x 40 rows, each under the per-statement cap
        assert post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=40)["decision"] != "block"
        post(c, "/v1/report/sql-write-result", sql=UPDATE, rows_affected=40)
    assert post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=40)["decision"] == "warn"   # reaches 200
    blocked = post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=41)
    assert blocked["decision"] == "block" and "change budget exceeded (201/200" in blocked["reasons"][0]
    other = c.post("/v1/check/sql-write", json={"subject": "u2", "sql": UPDATE, "rows_expected": 41}, headers=KEY)
    assert other.json()["decision"] == "allow"        # budgets are per subject


def test_delete_budget_is_separate_and_smaller(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch, rows_deleted_block=50)
    post(c, "/v1/report/sql-write-result", sql=DELETE, rows_affected=30)
    assert post(c, "/v1/check/sql-write", sql=DELETE, rows_expected=21)["decision"] == "block"
    assert post(c, "/v1/check/sql-write", sql=UPDATE, rows_expected=21)["decision"] == "allow"


def test_change_window_expires():
    t = [0.0]
    led = ChangeLedger(WRITE.model_copy(update={"window_seconds": 10}), clock=lambda: t[0])
    led.record("u", 2000, deleted=True)
    assert led.verdict(led.current("u"), 1)[0] == "block"
    t[0] = 11.0
    assert vars(led.current("u")) == {"rows_changed": 0, "rows_deleted": 0}


def test_read_guard_still_refuses_writes():
    from guardrail.sql_guard import check_sql
    assert check_sql(UPDATE, SQL).decision == "block"
