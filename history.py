"""
Price history, stored locally in SQLite.

Signals need the past. The tickers endpoint only shows the present, so the
only way to get history is to start writing it down. This is that.

SQLite is in Python's standard library, handles concurrent readers while
the recorder writes, and is the same shape the Supabase database would be
if this ever moves to a server. Nothing to install.

The table is deliberately narrow: one row per pair per observation, with
the bid and ask kept separately rather than collapsed to a mid. A backtest
that uses mid prices quietly assumes you can trade at the midpoint, which
you cannot, and that single assumption is enough to invent an edge that
does not exist.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import os
from pathlib import Path

__all__ = ["PriceHistory", "Candle", "DEFAULT_DB"]

D = Decimal
_DATA_DIR = Path(os.environ.get("DASHBOARD_DATA_DIR")
                 or Path(__file__).resolve().parent.parent)
DEFAULT_DB = _DATA_DIR / "history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    pair        TEXT    NOT NULL,
    ts          TEXT    NOT NULL,
    bid         REAL    NOT NULL,
    ask         REAL    NOT NULL,
    volume_24h  REAL,
    PRIMARY KEY (pair, ts)
);
CREATE INDEX IF NOT EXISTS idx_pair_ts ON observations (pair, ts);
"""


@dataclass(frozen=True, slots=True)
class Candle:
    """One pair's prices at one moment."""

    pair: str
    ts: datetime
    bid: Decimal
    ask: Decimal
    volume_24h: float | None = None

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / 2


class PriceHistory:
    """Read and write observed prices."""

    def __init__(self, path: Path | str = DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
        return conn

    # -- writing -------------------------------------------------------

    def record(self, rows: list[tuple[str, Decimal, Decimal, float | None]]) -> int:
        """Write one sweep. Returns how many rows landed."""
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = [
            (pair, stamp, float(bid), float(ask), vol)
            for pair, bid, ask, vol in rows
        ]
        with self._connect() as conn:
            cur = conn.executemany(
                "INSERT OR IGNORE INTO observations "
                "(pair, ts, bid, ask, volume_24h) VALUES (?, ?, ?, ?, ?)",
                payload,
            )
            return cur.rowcount

    # -- reading -------------------------------------------------------

    def pairs(self) -> list[str]:
        with self._connect() as conn:
            return [r[0] for r in conn.execute(
                "SELECT DISTINCT pair FROM observations ORDER BY pair")]

    def series(self, pair: str, since: datetime | None = None) -> list[Candle]:
        sql = "SELECT pair, ts, bid, ask, volume_24h FROM observations WHERE pair = ?"
        params: list = [pair]
        if since is not None:
            sql += " AND ts >= ?"
            params.append(since.isoformat(timespec="seconds"))
        sql += " ORDER BY ts"

        with self._connect() as conn:
            return [
                Candle(
                    pair=r[0],
                    ts=datetime.fromisoformat(r[1]),
                    bid=D(str(r[2])),
                    ask=D(str(r[3])),
                    volume_24h=r[4],
                )
                for r in conn.execute(sql, params)
            ]

    def price_at_or_before(self, pair: str, when: datetime) -> Candle | None:
        """The last price we saw at or before `when`. None if we weren't looking."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT pair, ts, bid, ask, volume_24h FROM observations "
                "WHERE pair = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                (pair, when.isoformat(timespec="seconds")),
            ).fetchone()
        if row is None:
            return None
        return Candle(row[0], datetime.fromisoformat(row[1]),
                      D(str(row[2])), D(str(row[3])), row[4])

    def latest(self, pair: str) -> Candle | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT pair, ts, bid, ask, volume_24h FROM observations "
                "WHERE pair = ? ORDER BY ts DESC LIMIT 1", (pair,)
            ).fetchone()
        if row is None:
            return None
        return Candle(row[0], datetime.fromisoformat(row[1]),
                      D(str(row[2])), D(str(row[3])), row[4])

    # -- coverage ------------------------------------------------------

    def coverage(self) -> dict:
        """How much history exists, and therefore what signals are possible."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), MIN(ts), MAX(ts), COUNT(DISTINCT pair) "
                "FROM observations"
            ).fetchone()

        count, first, last, n_pairs = row
        if not count:
            return {
                "observations": 0, "pairs": 0, "days": 0.0,
                "first": None, "last": None,
            }

        span = datetime.fromisoformat(last) - datetime.fromisoformat(first)
        return {
            "observations": count,
            "pairs": n_pairs,
            "days": span.total_seconds() / 86400,
            "first": first,
            "last": last,
        }

    def days_of(self, pair: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MIN(ts), MAX(ts) FROM observations WHERE pair = ?", (pair,)
            ).fetchone()
        if not row or not row[0]:
            return 0.0
        span = datetime.fromisoformat(row[1]) - datetime.fromisoformat(row[0])
        return span.total_seconds() / 86400

    def prune(self, keep_days: int = 400) -> int:
        """Drop observations older than `keep_days`."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days))
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM observations WHERE ts < ?",
                (cutoff.isoformat(timespec="seconds"),),
            )
            return cur.rowcount
