"""SQLite WAL storage kernel for cork rule versions and press checkpoints."""

from __future__ import annotations

import json
import sqlite3
import time

from .contracts import (
    BatchCommitResult, BatchLedgerEntry, CheckpointNotFoundError,
    IdempotencyConflictError, OptimisticLockError, PressCheckpoint,
    QuarantineEvent, RuleProfile, RuleVersionError,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "rule_version INTEGER PRIMARY KEY, status TEXT NOT NULL, profile_json TEXT NOT NULL, created_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS press_checkpoints ("
    "line_scope TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, revision INTEGER NOT NULL, step_count INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, rebound_baseline REAL NOT NULL, rebound_std REAL NOT NULL, digest_hash TEXT NOT NULL, "
    "updated_at INTEGER NOT NULL, FOREIGN KEY (rule_version) REFERENCES rule_versions(rule_version));"
    "CREATE TABLE IF NOT EXISTS checkpoint_snapshots ("
    "line_scope TEXT NOT NULL, rule_version INTEGER NOT NULL, revision INTEGER NOT NULL, step_count INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, rebound_baseline REAL NOT NULL, rebound_std REAL NOT NULL, digest_hash TEXT NOT NULL, "
    "saved_at INTEGER NOT NULL, PRIMARY KEY (line_scope, rule_version));"
    "CREATE TABLE IF NOT EXISTS batch_ledger ("
    "batch_id TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, press_line TEXT NOT NULL, valid_count INTEGER NOT NULL, "
    "rebound_mean REAL NOT NULL, digest_hash TEXT NOT NULL, status TEXT NOT NULL, committed_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantine_events ("
    "event_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, press_line TEXT NOT NULL, reason TEXT NOT NULL, "
    "drift_score REAL NOT NULL, rule_version INTEGER NOT NULL, metadata_json TEXT NOT NULL, created_at INTEGER NOT NULL);"
)


class BaleWalEngine:
    """Low-level SQLite WAL engine with CAS locking and atomic rollbacks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
        cur.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def save_rule_profile(self, profile: RuleProfile, activate: bool = True) -> RuleProfile:
        now = profile.created_at or int(time.time())
        stored = RuleProfile(
            profile.rule_version, "active" if activate else profile.status,
            profile.feature_means, profile.feature_scales, profile.variance_eps,
            profile.clamp_limit, profile.max_drift_sigma, profile.brittle_steam_min,
            profile.brittle_rebound_floor, now,
        )
        with self._conn:
            if activate:
                self._conn.execute(
                    "UPDATE rule_versions SET status='superseded' WHERE status='active' AND rule_version!=?",
                    (stored.rule_version,),
                )
            self._conn.execute(
                "INSERT INTO rule_versions (rule_version,status,profile_json,created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(rule_version) DO UPDATE SET status=excluded.status, profile_json=excluded.profile_json",
                (stored.rule_version, stored.status, json.dumps(stored.to_payload()), now),
            )
        return stored

    def fetch_rule_profile(self, rule_version: int | None = None) -> RuleProfile:
        sql = (
            "SELECT profile_json, status FROM rule_versions WHERE status='active' ORDER BY rule_version DESC LIMIT 1"
            if rule_version is None
            else "SELECT profile_json, status FROM rule_versions WHERE rule_version=?"
        )
        row = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchone()
        if row is None:
            raise RuleVersionError(f"Rule version not found: {rule_version}")
        d = json.loads(row["profile_json"])
        return RuleProfile(
            int(d["rule_version"]), str(row["status"]), tuple(float(v) for v in d["feature_means"]),
            tuple(float(v) for v in d["feature_scales"]), float(d["variance_eps"]), float(d["clamp_limit"]),
            float(d["max_drift_sigma"]), float(d["brittle_steam_min"]), float(d["brittle_rebound_floor"]), int(d["created_at"]),
        )

    def upsert_initial_checkpoint(self, cp: PressCheckpoint) -> PressCheckpoint:
        now = cp.updated_at or int(time.time())
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO press_checkpoints VALUES (?,?,?,?,?,?,?,?,?)",
                (cp.line_scope, cp.rule_version, cp.revision, cp.step_count, json.dumps(list(cp.weights)),
                 cp.rebound_baseline, cp.rebound_std, cp.digest_hash, now),
            )
            self._save_snapshot(cp, now)
        return self.fetch_checkpoint(cp.line_scope)

    def _save_snapshot(self, cp: PressCheckpoint, saved_at: int) -> None:
        self._conn.execute(
            "INSERT INTO checkpoint_snapshots VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(line_scope, rule_version) DO UPDATE SET revision=excluded.revision, "
            "step_count=excluded.step_count, weights_json=excluded.weights_json, rebound_baseline=excluded.rebound_baseline, "
            "rebound_std=excluded.rebound_std, digest_hash=excluded.digest_hash, saved_at=excluded.saved_at",
            (cp.line_scope, cp.rule_version, cp.revision, cp.step_count, json.dumps(list(cp.weights)),
             cp.rebound_baseline, cp.rebound_std, cp.digest_hash, saved_at),
        )

    def fetch_checkpoint(self, line_scope: str) -> PressCheckpoint:
        row = self._conn.execute("SELECT * FROM press_checkpoints WHERE line_scope=?", (line_scope,)).fetchone()
        if row is None:
            raise CheckpointNotFoundError(f"Checkpoint not found for scope: {line_scope}")
        return self._row_to_checkpoint(row)

    def update_checkpoint_cas(self, expected_revision: int, cp: PressCheckpoint) -> PressCheckpoint:
        now = cp.updated_at or int(time.time())
        updated = PressCheckpoint(
            cp.line_scope, cp.rule_version, expected_revision + 1, cp.step_count,
            cp.weights, cp.rebound_baseline, cp.rebound_std, cp.digest_hash, now,
        )
        with self._conn:
            cur = self._conn.execute(
                "UPDATE press_checkpoints SET rule_version=?, revision=?, step_count=?, weights_json=?, "
                "rebound_baseline=?, rebound_std=?, digest_hash=?, updated_at=? WHERE line_scope=? AND revision=?",
                (updated.rule_version, updated.revision, updated.step_count, json.dumps(list(updated.weights)),
                 updated.rebound_baseline, updated.rebound_std, updated.digest_hash, now, updated.line_scope, expected_revision),
            )
            if cur.rowcount != 1:
                raise OptimisticLockError(f"Revision mismatch on {cp.line_scope}: expected {expected_revision}")
            self._save_snapshot(updated, now)
        return updated

    def commit_batch_idempotent(self, entry: BatchLedgerEntry) -> BatchCommitResult:
        now = entry.committed_at or int(time.time())
        with self._conn:
            existing = self._conn.execute("SELECT * FROM batch_ledger WHERE batch_id=?", (entry.batch_id,)).fetchone()
            if existing is not None:
                if existing["digest_hash"] != entry.digest_hash:
                    raise IdempotencyConflictError(
                        f"Batch {entry.batch_id} digest conflict: existing={existing['digest_hash']} incoming={entry.digest_hash}"
                    )
                return BatchCommitResult(self._row_to_ledger(existing), already_committed=True)
            self._conn.execute(
                "INSERT INTO batch_ledger VALUES (?,?,?,?,?,?,?,?)",
                (entry.batch_id, entry.rule_version, entry.press_line, entry.valid_count,
                 entry.rebound_mean, entry.digest_hash, entry.status, now),
            )
            created = BatchLedgerEntry(
                entry.batch_id, entry.rule_version, entry.press_line, entry.valid_count,
                entry.rebound_mean, entry.digest_hash, entry.status, now,
            )
            return BatchCommitResult(created, already_committed=False)

    def mark_batch_status(self, batch_id: str, new_status: str) -> BatchLedgerEntry:
        with self._conn:
            cur = self._conn.execute("UPDATE batch_ledger SET status=? WHERE batch_id=?", (new_status, batch_id))
            if cur.rowcount != 1:
                raise CheckpointNotFoundError(f"Batch not found in ledger: {batch_id}")
            row = self._conn.execute("SELECT * FROM batch_ledger WHERE batch_id=?", (batch_id,)).fetchone()
        return self._row_to_ledger(row)

    def list_batches(self, rule_version: int | None = None) -> list[BatchLedgerEntry]:
        sql = (
            "SELECT * FROM batch_ledger ORDER BY committed_at ASC, batch_id ASC"
            if rule_version is None
            else "SELECT * FROM batch_ledger WHERE rule_version=? ORDER BY committed_at ASC, batch_id ASC"
        )
        rows = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchall()
        return [self._row_to_ledger(r) for r in rows]

    def insert_quarantine(self, ev: QuarantineEvent) -> QuarantineEvent:
        now = ev.created_at or int(time.time())
        stored = QuarantineEvent(
            ev.event_id, ev.batch_id, ev.press_line, ev.reason, ev.drift_score, ev.rule_version, now, dict(ev.metadata)
        )
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO quarantine_events VALUES (?,?,?,?,?,?,?,?)",
                (stored.event_id, stored.batch_id, stored.press_line, stored.reason, stored.drift_score,
                 stored.rule_version, json.dumps(stored.metadata, sort_keys=True), now),
            )
        return stored

    def list_quarantines(self) -> list[QuarantineEvent]:
        rows = self._conn.execute("SELECT * FROM quarantine_events ORDER BY created_at ASC, event_id ASC").fetchall()
        return [
            QuarantineEvent(
                str(r["event_id"]), str(r["batch_id"]), str(r["press_line"]), str(r["reason"]),
                float(r["drift_score"]), int(r["rule_version"]), int(r["created_at"]), json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    def rollback_rule_version(self, target_version: int, line_scope: str = "global") -> tuple[RuleProfile, PressCheckpoint]:
        now = int(time.time())
        with self._conn:
            if not self._conn.execute("SELECT 1 FROM rule_versions WHERE rule_version=?", (target_version,)).fetchone():
                raise RuleVersionError(f"Cannot rollback to unknown rule version: {target_version}")
            self._conn.execute("UPDATE rule_versions SET status='rolled_back' WHERE rule_version>?", (target_version,))
            self._conn.execute("UPDATE rule_versions SET status='superseded' WHERE rule_version<?", (target_version,))
            self._conn.execute("UPDATE rule_versions SET status='active' WHERE rule_version=?", (target_version,))
            snap = self._conn.execute(
                "SELECT * FROM checkpoint_snapshots WHERE line_scope=? AND rule_version=?", (line_scope, target_version)
            ).fetchone()
            if snap is not None:
                cur = self._conn.execute("SELECT revision FROM press_checkpoints WHERE line_scope=?", (line_scope,)).fetchone()
                next_rev = (int(cur["revision"]) + 1) if cur is not None else int(snap["revision"])
                self._conn.execute(
                    "UPDATE press_checkpoints SET rule_version=?, revision=?, step_count=?, weights_json=?, "
                    "rebound_baseline=?, rebound_std=?, digest_hash=?, updated_at=? WHERE line_scope=?",
                    (target_version, next_rev, int(snap["step_count"]), str(snap["weights_json"]),
                     float(snap["rebound_baseline"]), float(snap["rebound_std"]), str(snap["digest_hash"]), now, line_scope),
                )
        return self.fetch_rule_profile(target_version), self.fetch_checkpoint(line_scope)

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> PressCheckpoint:
        return PressCheckpoint(
            str(row["line_scope"]), int(row["rule_version"]), int(row["revision"]), int(row["step_count"]),
            tuple(float(v) for v in json.loads(row["weights_json"])), float(row["rebound_baseline"]),
            float(row["rebound_std"]), str(row["digest_hash"]), int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_ledger(row: sqlite3.Row) -> BatchLedgerEntry:
        return BatchLedgerEntry(
            str(row["batch_id"]), int(row["rule_version"]), str(row["press_line"]), int(row["valid_count"]),
            float(row["rebound_mean"]), str(row["digest_hash"]), str(row["status"]), int(row["committed_at"]),
        )
