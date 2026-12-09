"""Opt-in scan events with timings, outcomes, and operational counters."""

import json
import logging
import math
import os
import sqlite3
import time
import uuid
from contextlib import closing

logger = logging.getLogger(__name__)
METRIC_NAMES = frozenset({
    "width", "height", "input_width", "input_height",
    "request_ms", "parse_ms", "prompt_tokens", "completion_tokens",
    "checks_passed", "checks_total", "review_accepted",
    "rows", "grouped_rows", "grounded_fields",
    "has_merchant", "has_date", "has_subtotal", "has_tax", "has_total",
})


def operational_metrics(metrics: object) -> dict[str, int | float]:
    """Keep only numeric counters from the known telemetry schema."""
    if not isinstance(metrics, dict):
        return {}
    return {
        key: value for key, value in metrics.items()
        if key in METRIC_NAMES and type(value) in (int, float) and 0 <= value <= 1e12
        and math.isfinite(value)
    }


def connect(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=2)
    db.row_factory = sqlite3.Row
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, scan TEXT NOT NULL, stage TEXT NOT NULL,
            outcome TEXT NOT NULL, observed REAL NOT NULL, elapsed REAL NOT NULL,
            metrics TEXT NOT NULL DEFAULT '{}', model TEXT NOT NULL DEFAULT ''
        )""")
        if not {"metrics", "model"} <= _event_columns(db):
            # Existing logs retain their history, even when the dashboard
            # and scanner discover the schema upgrade at the same time.
            with db:
                db.execute("BEGIN IMMEDIATE")
                columns = _event_columns(db)
                if "metrics" not in columns:
                    db.execute("ALTER TABLE events ADD COLUMN metrics TEXT NOT NULL DEFAULT '{}'")
                if "model" not in columns:
                    db.execute("ALTER TABLE events ADD COLUMN model TEXT NOT NULL DEFAULT ''")
    except sqlite3.Error:
        db.close()
        raise
    return db


def _event_columns(db: sqlite3.Connection) -> set[str]:
    return {row["name"] for row in db.execute("PRAGMA table_info(events)")}


class ScanTrace:
    def __init__(self, model: str = "") -> None:
        self.model = model if model in ("local", "cloud") else ""
        self.path = os.getenv("RECEIPTLENS_TELEMETRY_DB")
        self.scan = uuid.uuid4().hex[:10] if self.path else ""
        self.start = time.perf_counter()

    def event(self, stage: str, outcome: str = "", **metrics: int | float) -> None:
        if not self.path:
            return
        try:
            with closing(connect(self.path)) as db, db:
                db.execute(
                    "INSERT INTO events (scan, stage, outcome, observed, elapsed, metrics, model) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        self.scan, stage, outcome, time.time(), round(time.perf_counter() - self.start, 3),
                        json.dumps(operational_metrics(metrics)), self.model,
                    ),
                )
                if stage == "finished":
                    db.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) - 2400 FROM events)")
        except sqlite3.Error:
            logger.warning("ReceiptLens telemetry write failed")
