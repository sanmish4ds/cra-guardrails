"""Action guard for SQL that changes data (research prototype).

Same allow-list design as sql_guard, for the statements sql_guard refuses. A
write passes only if it parses as a single INSERT, UPDATE or DELETE, is built
from clauses this module can reason about, and targets a table the policy
lists as writable for that operation. Everything else (DDL, TRUNCATE, MERGE,
joins in UPDATE or DELETE, RETURNING, upserts, CTEs) fails closed.

A parsed statement says which rows it may touch, not how many it will. For
UPDATE, DELETE and INSERT ... SELECT the verdict therefore carries a
pre-flight COUNT query. The caller runs it and sends the count back, and the
service compares it with the per-statement cap and with the subject's change
budget (session.ChangeLedger) before anything is changed.

A query inside a write (the SELECT of an INSERT, a subquery in SET or WHERE)
is held to the read policy of sql_guard, so a write cannot be used to copy
data the caller may not read into a table it may.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from .config import SqlGuardConfig, WriteGuardConfig
from .sql_guard import READS, _identifier_tokens, check_sql

# Statement types that may pass, and the only clauses each may carry. A clause
# outside the set (FROM, USING, RETURNING, WITH, ON CONFLICT, ...) is refused.
CLAUSES = {
    exp.Insert: ("insert", {"this", "expression"}),
    exp.Update: ("update", {"this", "expressions", "where"}),
    exp.Delete: ("delete", {"this", "where"}),
}


@dataclass
class ParsedWrite:
    tree: exp.Expression
    operation: str                                  # insert | update | delete
    target: exp.Table                               # the table written, with its alias if any
    columns: list[str]                              # UPDATE SET targets or the INSERT column list
    where: exp.Expression | None                    # the predicate of an UPDATE or DELETE


@dataclass
class WriteVerdict:
    decision: str                                   # allow | warn | block; a row count is still needed
    reasons: list[str] = field(default_factory=list)
    operation: str | None = None
    table: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: int | None = None                         # known without running anything (INSERT ... VALUES)
    preflight_sql: str | None = None                # COUNT query that measures every other statement


def parse_write(sql: str, dialect: str) -> tuple[ParsedWrite | None, list[str]]:
    """Parse one write statement. Returns (parsed, []) or (None, reasons)."""
    try:
        trees = [t for t in sqlglot.parse(sql, read=dialect) if t is not None]
    except sqlglot.errors.SqlglotError as e:
        return None, [f"unparseable SQL: {str(e).splitlines()[0][:120]}"]
    if len(trees) != 1:
        return None, ["exactly one statement is allowed"]
    tree = trees[0]
    if type(tree) not in CLAUSES:
        return None, ["only INSERT, UPDATE and DELETE are allowed"]
    operation, allowed = CLAUSES[type(tree)]
    extra = sorted(k.rstrip("_") for k, v in tree.args.items() if v and k not in allowed)
    if extra:
        return None, [f"unsupported clause in {operation.upper()}: {', '.join(extra)}"]

    target, columns = tree.this, []
    if isinstance(target, exp.Schema):              # INSERT INTO t (a, b)
        columns = [c.name.lower() for c in target.expressions]
        target = target.this
    if not isinstance(target, exp.Table) or not target.name:
        return None, ["the target must be a named table"]
    if operation == "update":
        for assignment in tree.expressions:
            if not isinstance(assignment, exp.EQ) or not isinstance(assignment.this, exp.Column):
                return None, ["unsupported SET clause"]
            columns.append(assignment.this.name.lower())
    where = tree.args.get("where")
    return ParsedWrite(tree, operation, target, columns, where.this if where else None), []


def count_query(parsed: ParsedWrite, dialect: str) -> str | None:
    """SELECT COUNT(*) over the rows the statement would change; None when the
    count is already known (INSERT ... VALUES)."""
    count = exp.select(exp.Count(this=exp.Star()))
    if parsed.operation == "insert":
        source = parsed.tree.expression
        if isinstance(source, exp.Values):
            return None
        return count.from_(source.copy().subquery("new_rows")).sql(dialect=dialect)
    query = count.from_(parsed.target.copy())
    if parsed.where is not None:
        query = query.where(parsed.where.copy())
    return query.sql(dialect=dialect)


def check_write(sql: str, cfg: WriteGuardConfig, sql_cfg: SqlGuardConfig) -> WriteVerdict:
    if not cfg.enabled:
        return WriteVerdict("block", ["writes are not enabled in this policy"])
    parsed, reasons = parse_write(sql, sql_cfg.dialect)
    if parsed is None:
        return WriteVerdict("block", reasons)
    op, table = parsed.operation, parsed.target.name.lower()
    block, warn = [], []

    idents = _identifier_tokens(sql, sql_cfg.dialect)
    hits = sorted({i.rstrip(".") for i in idents for p in sql_cfg.blocked_identifier_prefixes if i.startswith(p)})
    if hits:
        block.append(f"blocked system object or package: {', '.join(hits)}")

    writable = {t.lower(): {o.lower() for o in ops} for t, ops in cfg.writable_tables.items()}
    if table not in writable:
        block.append(f"table is not writable under the policy: {table}")
    elif op not in writable[table]:
        block.append(f"{op.upper()} is not allowed on {table}")

    for query in parsed.tree.find_all(*READS):
        if query.find_ancestor(*READS) is None:      # outermost queries; check_sql covers what they nest
            read = check_sql(query.sql(dialect=sql_cfg.dialect), sql_cfg)
            (block if read.decision == "block" else warn).extend(f"in a subquery: {r}" for r in read.reasons)
    schemas = {t.db.lower() for t in parsed.tree.find_all(exp.Table) if t.db}
    if sql_cfg.allowed_schemas and schemas - {s.lower() for s in sql_cfg.allowed_schemas}:
        block.append(f"schemas outside the policy: {', '.join(sorted(schemas))}")

    if op == "update":
        protected = {c.lower() for c in cfg.protected_columns.get(table, [])}
        touched = sorted(set(parsed.columns) & protected)
        if touched:
            block.append(f"protected columns: {', '.join(touched)}")
    if op in ("update", "delete") and cfg.require_where:
        if parsed.where is None:
            block.append(f"{op.upper()} without a WHERE clause")
        elif parsed.where.find(exp.Column) is None:   # WHERE 1 = 1, WHERE TRUE
            block.append("the WHERE clause does not refer to any column")

    rows = None
    if op == "insert":
        source = parsed.tree.expression
        if isinstance(source, exp.Values):
            rows = len(source.expressions)
        elif not isinstance(source, READS):
            block.append("INSERT needs a VALUES list or a SELECT")
    if block:
        return WriteVerdict("block", block + warn, op, table, parsed.columns)
    return WriteVerdict("warn" if warn else "allow", warn, op, table, parsed.columns, rows,
                        count_query(parsed, sql_cfg.dialect))
