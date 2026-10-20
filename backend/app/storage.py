"""Alert persistence and snapshot storage.

Phase 1: an in-memory ring buffer is used by `alerts.py` directly and this
module is inert (no PPE model configured => no alerts are ever generated).

Phase 2: `SQLiteAlertRepository` persists alerts to a local SQLite file. The
`AlertRepository` protocol keeps this swappable for a PostgreSQL-backed
implementation later without touching `alerts.py`.

Snapshot storage: `SnapshotStore` writes annotated violation crops either to
S3 (when `S3_BUCKET` is configured) or to a local directory, never both. S3
uploads happen on a background thread so they never block the video loop.
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger("safety_monitor.storage")


class AlertRepository(Protocol):
    def save(self, alert: dict) -> None: ...
    def recent(self, limit: int) -> list[dict]: ...


class SQLiteAlertRepository:
    """Minimal SQLite-backed alert log. Suitable for a single-node deployment.

    Swap for a PostgreSQL repository behind the same interface for multi-node
    deployments (Phase 2+); no call sites outside this module need to change.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                person_id TEXT,
                violation_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                rule_description TEXT NOT NULL,
                confidence REAL NOT NULL,
                snapshot_url TEXT,
                explanation TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def save(self, alert: dict) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO alerts
                (id, timestamp, camera_id, person_id, violation_type, severity,
                 rule_id, rule_description, confidence, snapshot_url, explanation, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert["id"], alert["timestamp"], alert["camera_id"], alert.get("person_id"),
                    alert["violation_type"], alert["severity"], alert["rule_id"],
                    alert["rule_description"], alert["confidence"], alert.get("snapshot_url"),
                    alert["explanation"], time.time(),
                ),
            )
            self._conn.commit()

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT id, timestamp, camera_id, person_id, violation_type, severity, "
                "rule_id, rule_description, confidence, snapshot_url, explanation "
                "FROM alerts ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class SnapshotStore:
    """Uploads/saves annotated violation snapshots. S3 upload runs off-thread."""

    def __init__(self, snapshot_dir: str, s3_bucket: str | None, s3_prefix: str, aws_region: str) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix.strip("/")
        self.aws_region = aws_region
        self._s3_client = None
        self._queue: queue.Queue = queue.Queue(maxsize=100)
        self._running = False
        self._thread: threading.Thread | None = None

        if s3_bucket:
            try:
                import boto3

                self._s3_client = boto3.client("s3", region_name=aws_region)
                logger.info(json.dumps({"event": "s3_client_ready", "bucket": s3_bucket}))
            except Exception as exc:  # pragma: no cover - depends on env
                logger.warning(json.dumps({"event": "s3_client_unavailable", "reason": str(exc)}))
                self._s3_client = None

    def start(self) -> None:
        if self._s3_client is None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="snapshot-uploader")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._queue.put(None)
            self._thread.join(timeout=5)

    def save(self, alert_id: str, jpeg_bytes: bytes) -> str:
        """Persists a snapshot synchronously to local disk (or enqueues an S3 upload)
        and returns the resulting URL/path immediately available to the caller."""
        key = f"{self.s3_prefix}/{time.strftime('%Y/%m/%d')}/{alert_id}.jpg"
        if self._s3_client is not None:
            try:
                self._queue.put_nowait((key, jpeg_bytes))
            except queue.Full:
                logger.warning(json.dumps({"event": "snapshot_queue_full", "alert_id": alert_id}))
            return f"s3://{self.s3_bucket}/{key}"

        local_path = self.snapshot_dir / f"{alert_id}.jpg"
        local_path.write_bytes(jpeg_bytes)
        return str(local_path)

    def _worker(self) -> None:
        while self._running:
            try:
                item = self._queue.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                break
            key, jpeg_bytes = item
            try:
                self._s3_client.put_object(
                    Bucket=self.s3_bucket, Key=key, Body=jpeg_bytes, ContentType="image/jpeg"
                )
            except Exception as exc:  # pragma: no cover - depends on env
                logger.error(json.dumps({"event": "s3_upload_failed", "key": key, "reason": str(exc)}))
