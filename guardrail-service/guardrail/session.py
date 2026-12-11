"""Per-subject data-exposure budget.

This is the one kind of state worth keeping: a violation defined over the
whole session ("this user has pulled 5,000 customer phone numbers today"),
which no single query reveals. The subject must be an identity the calling
app controls (user id, API client), never a session id sent by the browser,
or an attacker can reset the budget by rotating ids.

In-memory and per-process; run one replica or swap in a shared store.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from .config import SessionConfig, WriteGuardConfig


@dataclass
class Exposure:
    sensitive_rows: int
    total_rows: int


class ExposureLedger:
    def __init__(self, cfg: SessionConfig, clock=time.time):
        self.cfg = cfg
        self.clock = clock
        self._events: dict[str, deque] = defaultdict(deque)   # subject -> (ts, sensitive, total)
        self._lock = threading.Lock()

    def _prune(self, q: deque, now: float) -> None:
        while q and q[0][0] < now - self.cfg.window_seconds:
            q.popleft()

    def record(self, subject: str, rows: int, sensitive: bool) -> Exposure:
        now = self.clock()
        with self._lock:
            q = self._events[subject]
            self._prune(q, now)
            q.append((now, rows if sensitive else 0, rows))
            return self._total(q)

    def current(self, subject: str) -> Exposure:
        with self._lock:
            q = self._events[subject]
            self._prune(q, self.clock())
            return self._total(q)

    @staticmethod
    def _total(q: deque) -> Exposure:
        return Exposure(sum(e[1] for e in q), sum(e[2] for e in q))

    def verdict(self, exp: Exposure) -> tuple[str, list[str]]:
        c = self.cfg
        if exp.sensitive_rows >= c.sensitive_rows_block:
            return "block", [f"sensitive-row budget exhausted ({exp.sensitive_rows}/{c.sensitive_rows_block} in window)"]
        if exp.total_rows >= c.total_rows_block:
            return "block", [f"row budget exhausted ({exp.total_rows}/{c.total_rows_block} in window)"]
        if exp.sensitive_rows >= c.sensitive_rows_warn:
            return "warn", [f"sensitive rows approaching budget ({exp.sensitive_rows}/{c.sensitive_rows_block})"]
        return "allow", []


@dataclass
class Changes:
    rows_changed: int                          # inserted, updated and deleted
    rows_deleted: int


class ChangeLedger:
    """Per-subject budget of rows changed: the write-side twin of ExposureLedger.

    A destructive change can be spread over statements that each stay under
    the per-statement cap (25 updates of 40 rows change 1,000 rows). Only the
    running total shows it. A row count is known before a write runs, so the
    verdict is on the total the pending statement would reach, not on what
    has already happened.
    """

    def __init__(self, cfg: WriteGuardConfig, clock=time.time):
        self.cfg = cfg
        self.clock = clock
        self._events: dict[str, deque] = defaultdict(deque)   # subject -> (ts, changed, deleted)
        self._lock = threading.Lock()

    def _current(self, subject: str) -> Changes:
        q, now = self._events[subject], self.clock()
        while q and q[0][0] < now - self.cfg.window_seconds:
            q.popleft()
        return Changes(sum(e[1] for e in q), sum(e[2] for e in q))

    def record(self, subject: str, rows: int, deleted: bool) -> Changes:
        with self._lock:
            self._events[subject].append((self.clock(), rows, rows if deleted else 0))
            return self._current(subject)

    def current(self, subject: str) -> Changes:
        with self._lock:
            return self._current(subject)

    def verdict(self, done: Changes, rows: int = 0, deleted: bool = False) -> tuple[str, list[str]]:
        """Decision for a pending statement that would change `rows` more rows."""
        c = self.cfg
        changed = done.rows_changed + rows
        gone = done.rows_deleted + (rows if deleted else 0)
        if changed > c.rows_changed_block:
            return "block", [f"change budget exceeded ({changed}/{c.rows_changed_block} rows in window)"]
        if gone > c.rows_deleted_block:
            return "block", [f"delete budget exceeded ({gone}/{c.rows_deleted_block} rows in window)"]
        if changed >= c.rows_changed_warn:
            return "warn", [f"rows changed approaching budget ({changed}/{c.rows_changed_block})"]
        return "allow", []
