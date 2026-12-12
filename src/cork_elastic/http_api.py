"""Pure stdlib HTTP JSON API server and router for cork_elastic."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .bale_store.contracts import (
    CheckpointNotFoundError,
    IdempotencyConflictError,
    OptimisticLockError,
    RuleVersionError,
)
from .bale_store.service import BaleStoreService
from .bark_batcher.contracts import CorkBaleRecord, SteamingWindow
from .bark_batcher.service import BarkBatcherService
from .boil_updater.contracts import StaleVersionAccumulatorError
from .cell_normalizer.contracts import NormalizationVersionMismatchError
from .cork_verify.service import CorkVerifyService


ROUTE_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered cork API endpoints"},
    {"method": "POST", "path": "/api/bales/batches", "summary": "Ingest, fold, adjudicate, and commit cork bale batch"},
    {"method": "GET", "path": "/api/bales/checkpoints", "summary": "Inspect latest versioned press checkpoint"},
    {"method": "POST", "path": "/api/bales/versions/rollback", "summary": "Atomically rollback active steaming rule version"},
    {"method": "POST", "path": "/api/bales/reconcile", "summary": "Run five-mode permutation and shard equivalence audit"},
]


class CorkApiApp:
    """Request dispatcher binding HTTP routes to cork_elastic domain facades."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = BaleStoreService(db_path=db_path)
        self._batcher = BarkBatcherService()
        self._verify = CorkVerifyService(store=self._store, batcher=self._batcher)

    @property
    def store(self) -> BaleStoreService:
        return self._store

    def close(self) -> None:
        self._store.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_body)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        body = payload or {}

        try:
            if method == "GET" and path == "/healthz":
                active = self._store.get_active_rule()
                return 200, {
                    "status": "ok",
                    "journal_mode": self._store.journal_mode(),
                    "active_rule_version": active.rule_version,
                }
            if method == "GET" and path == "/routes":
                return 200, {"routes": ROUTE_SPEC}
            if method == "GET" and path == "/api/bales/checkpoints":
                scope = query.get("line_scope", ["global"])[0]
                cp = self._store.get_checkpoint(scope)
                return 200, {
                    "checkpoint": cp.to_payload(),
                    "quarantine_count": len(self._store.list_quarantines()),
                }
            if method == "POST" and path == "/api/bales/batches":
                return self._handle_post_batch(body)
            if method == "POST" and path == "/api/bales/versions/rollback":
                return self._handle_rollback(body)
            if method == "POST" and path == "/api/bales/reconcile":
                return self._handle_reconcile(body)
            return 404, {"error": "not_found", "path": path}
        except CheckpointNotFoundError as exc:
            return 404, {"error": "checkpoint_not_found", "detail": str(exc)}
        except (
            IdempotencyConflictError,
            OptimisticLockError,
            RuleVersionError,
            NormalizationVersionMismatchError,
            StaleVersionAccumulatorError,
        ) as exc:
            return 409, {"error": "state_conflict", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        raw_records = body.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("records must be a non-empty list")
        records = [CorkBaleRecord.from_payload(item) for item in raw_records]
        window: SteamingWindow | None = None
        if "window_start_s" in body and "window_end_s" in body:
            window = SteamingWindow(
                window_start_s=int(body["window_start_s"]),
                window_end_s=int(body["window_end_s"]),
            )
        scope = str(body.get("line_scope", "global"))
        report = self._verify.ingest_and_reconcile(
            records=records,
            batch_id=batch_id,
            window=window,
            line_scope=scope,
        )
        return 200, {"report": report.to_payload()}

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_version" not in body:
            raise ValueError("target_version is required")
        target = int(body["target_version"])
        scope = str(body.get("line_scope", "global"))
        rule, cp = self._store.rollback_version(target, line_scope=scope)
        return 200, {
            "active_rule": rule.to_payload(),
            "checkpoint": cp.to_payload(),
        }

    def _handle_reconcile(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_records = body.get("records")
        if isinstance(raw_records, list) and raw_records:
            records = [CorkBaleRecord.from_payload(item) for item in raw_records]
        else:
            count = int(body.get("count", 18))
            active = self._store.get_active_rule()
            records = self._batcher.synthesize_dataset(
                count=count,
                rule_version=active.rule_version,
            )
        micro_size = int(body.get("micro_size", 4))
        report = self._verify.verify_five_mode_equivalence(
            records=records,
            micro_size=micro_size,
        )
        return 200, {"reconcile": report.to_payload()}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18614,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, CorkApiApp]:
    """Build a ThreadingHTTPServer backed by CorkApiApp."""
    app = CorkApiApp(db_path=db_path)

    class CorkRequestHandler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path, None)
            self._write_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                self._write_json(400, {"error": "invalid_json", "detail": str(exc)})
                return
            status, body = app.dispatch("POST", self.path, parsed)
            self._write_json(status, body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), CorkRequestHandler)
    return server, app
