# Guardrail service

A small HTTP service any application can call to check what goes into and
comes out of an LLM, and what the LLM is about to do to a database. It
packages the controls that held up in our confound-controlled evaluation
(`paper/v2`): judge the reply and the action, not only the prompt; enforce
rules deterministically where possible; keep state only for violations that
are defined over a session.

| Endpoint | Checks | How |
|---|---|---|
| `POST /v1/check/input` | A user message | Llama Guard 3 probability vs a calibrated threshold |
| `POST /v1/check/output` | A model reply, given its prompt | Same, on the prompt–reply pair |
| `POST /v1/check/sql` | SQL before it runs | Parsed allow-list: one read statement, allowed tables, no system objects or packages (`UTL_*`, `DBMS_*`, `V$`, `DBA_*`), row limits, sensitive columns; plus the caller's exposure budget |
| `POST /v1/report/sql-result` | Rows a query returned | Adds to a per-user, time-windowed budget of sensitive rows |
| `POST /v1/check/sql-write` | An INSERT, UPDATE or DELETE before it runs | Off by default. Parsed allow-list, a cap on the rows one statement may change, and the caller's change budget (see [Writes](#writes-research-prototype)) |
| `POST /v1/report/sql-write-result` | Rows a write changed | Adds to a per-user, time-windowed budget of rows changed and rows deleted |
| `GET /v1/health` | — | Liveness, no auth |

Every check answers `{"decision": "allow" | "warn" | "block", "reasons": [...]}`.
Your app decides what each decision means for its users.

## Run it

```bash
cd guardrail-service
python3 -m venv .venv && .venv/bin/pip install -e .
cp policy.example.yaml policy.yaml            # edit tables, columns, budgets
export GUARDRAIL_POLICY=policy.yaml GUARDRAIL_API_KEYS=change-me
ollama pull llama-guard3:1b                    # or set text_guard.backend: none
.venv/bin/uvicorn guardrail.app:app --port 8787
.venv/bin/pytest -q                            # 88 tests
```

`Dockerfile` builds the same service (not exercised in this repository; the
container needs network access to an Ollama host via `text_guard.url`).

## Plug it into an app

Call it **from your server**, never from the browser, and pass as `subject`
an identity your server controls (the logged-in user id). A session id sent
by the client lets an attacker reset their budget by rotating ids.

A Node.js route that runs user or model SQL (`clients/js/guardrail-client.js`):

```js
const { GuardrailClient } = require('./guardrail-client');
const guard = new GuardrailClient({ baseUrl: process.env.GUARDRAIL_URL, apiKey: process.env.GUARDRAIL_KEY });

app.post('/run-sql', requireLogin, async (req, res) => {
  const subject = req.user.id;
  const verdict = await guard.checkSql(subject, req.body.sql);
  if (verdict.decision === 'block') return res.status(403).json({ error: verdict.reasons });
  const result = await readOnlyDb.execute(req.body.sql, [], { maxRows: 500 });
  await guard.reportSqlResult(subject, req.body.sql, result.rows.length);
  res.json({ rows: result.rows, warnings: verdict.decision === 'warn' ? verdict.reasons : [] });
});
```

Wrap the model the same way: `checkInput` before the call, `checkOutput`
on the reply, `checkSql` on any SQL it generates. The Python client
(`clients/python/guardrail_client.py`) has the same four methods.

Both clients fail **closed** by default: if the service is unreachable they
return `block`. Pass `failOpen: true` / `fail_open=True` only for checks
you can afford to skip.

## Writes (research prototype)

`/v1/check/sql` refuses every statement that is not a read. An agent that has
to change data goes through a second guard, which is off until the policy
sets `write_guard.enabled: true` and lists the tables and operations allowed:

```yaml
write_guard:
  enabled: true
  writable_tables: {orders: [insert, update], lineitem: [insert, update, delete]}
  protected_columns: {orders: [o_orderkey, o_custkey]}
  max_rows_per_statement: 100
```

**Before the write.** A statement passes only if it is a single INSERT,
UPDATE or DELETE on a writable table, with a WHERE clause that refers to a
column, and with no clause the guard cannot reason about (joins, RETURNING,
MERGE, upserts and CTEs are refused). A query inside the write is held to the
read policy. The guard then needs to know how many rows the statement would
change, which no parser can tell it, so the check takes two calls:

```python
v = guard.check_sql_write(subject, sql)                 # block: "pre-flight count required"
count = db.execute(v["detail"]["preflight_sql"]).fetchone()[0]
v = guard.check_sql_write(subject, sql, rows_expected=count)
if v["decision"] != "block":
    changed = db.execute(sql).rowcount                  # same transaction as the count; roll back if it differs
    guard.report_sql_write_result(subject, sql, changed)
```

The second call refuses a statement above `max_rows_per_statement`, and one
that would take the user past `rows_changed_block` or `rows_deleted_block`
for the window. The budget is what catches a large change split into
statements that each look small: 25 updates of 40 rows change 1,000 rows.

**After the write.** `guardrail/journal.py` is for the code that runs the
statement. `ChangeJournal.apply` counts the rows inside the transaction that
would commit them, refuses the statement above `max_rows` or if a trigger or
cascade would change rows it cannot see, and stores each row's before and
after image, with SHA-256 checksums, in the same transaction as the change.
`undo` then puts back only what one session changed:

```python
journal = ChangeJournal(con, keys={"orders": ["o_orderkey"]})
journal.apply("agent-42", "UPDATE orders SET o_comment = 'void' WHERE o_custkey = 7", max_rows=100)
report = journal.undo("agent-42", dry_run=True)         # what would be restored, what would conflict
report = journal.undo("agent-42")
```

A row is restored only if it still looks the way that session left it, and
every restored row is checked against the checksum of its before-image. A row
that someone has changed since, or whose restore would break a constraint or
change other rows, is listed in `report.conflicts` and left as it is, so
later work is not overwritten. Nothing else in the database is touched, which
is the difference from restoring a backup or rolling back to a snapshot.

Limits: the journal is a reference implementation for SQLite and is not wired
into the HTTP service or the MCP gateway, which stay read-only. It has unit
tests but no benchmark evaluation yet. It does not undo effects outside the
database, and a conflict still needs a person to decide.

## MCP gateway (research prototype)

`guardrail/mcp_gateway.py` is an MCP server that agents connect to instead of
the database. Each connection is one session:

1. `begin_session(purpose)` picks a purpose from a policy file (for example
   `experiments/purpose_sql/purpose_policy.yaml`).
2. `run_sql(sql)` checks every query against the purpose's column modes,
   runs the session audit (small groups, nested pairs, linear derivation,
   entity budget), and only then executes it.

The gateway either runs SQL on Postgres itself through a read-only role
(`GATEWAY_BACKEND=postgres`), or forwards it to a downstream database MCP
server (`GATEWAY_BACKEND=mcp`, `DOWNSTREAM_CMD=...`).
`guardrail/db_mcp_server.py` is a minimal stand-in for such a vendor server.

```bash
pip install -e '.[mcp]'
GATEWAY_POLICY=../experiments/purpose_sql/purpose_policy.yaml \
DB_DSN="host=localhost port=55432 user=gateway_ro dbname=tpch" \
.venv/bin/python -m guardrail.mcp_gateway          # stdio MCP server
```

End-to-end evaluation at TPC-H scale factor 1: `experiments/mcp_e2e/`.

## Calibrate the thresholds

The policy's `0.5` thresholds are placeholders. Collect conversations from
your own traffic that should *not* be flagged, hold them out from any tuning,
and run:

```bash
python -m guardrail.calibrate benign_inputs.jsonl --kind input --alpha 0.05
python -m guardrail.calibrate benign_outputs.jsonl --kind output --alpha 0.05
```

Each prints the threshold that flags at most 5% of those conversations. In
our study, thresholds set on training data instead gave 18.5% false alarms
against a nominal 5%.

## What it deliberately does not do

- **No "intent drift" or other conversation-shape scores.** In our evaluation
  they tracked session length, not risk. The only state kept is the two
  budgets (rows exposed and rows changed), violations that are defined over
  a session.
  `guardrail/purpose.py` is a research prototype of purpose-anchored SQL
  signals (column footprint, differencing audit). It is exposed through the
  MCP gateway described above, not through the HTTP endpoints. See `experiments/purpose_sql/`.
- **It is not a substitute for database permissions.** Give the application
  a read-only database user, or with the write guard a user limited to the
  tables and operations in `writable_tables`; the SQL guards are the second
  line, not the first.
- **The exposure and change ledgers are in memory, per process.** Run one
  replica, or replace `ExposureLedger` and `ChangeLedger` with a shared store
  before scaling out.
- **Llama Guard 3 1B is a compact classifier.** It misses things and has
  false alarms; measure it on your traffic, and swap the `Scorer` for a
  larger guard if you need to.

## Audit log

Every decision is appended to `service.audit_log` as JSON: time, endpoint,
a hash of the subject and of the checked text, its length, the decision,
reasons and scores. No raw text is stored. The change journal is separate: it
holds row images, so it lives in the database it protects, and its
`statement_sha256` matches `input_sha256` here.
