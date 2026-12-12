"""Command-line entry point for cork_elastic demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .bale_store.service import BaleStoreService
from .bark_batcher.contracts import CorkBaleRecord, SteamingWindow
from .bark_batcher.service import BarkBatcherService
from .cork_verify.service import CorkVerifyService
from .http_api import create_http_server


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Run an end-to-end cork steaming press aggregation demo with quarantine and audit."""
    store = BaleStoreService(db_path=db_path)
    try:
        batcher = BarkBatcherService()
        verify = CorkVerifyService(store=store, batcher=batcher)
        clean_bales = batcher.synthesize_dataset(count=24, rule_version=1, base_ts=1760000100)
        # Inject one thickness-gauge distortion sentinel and one out-of-window record
        sentinel_bale = CorkBaleRecord(
            bale_code="CB-2026-SENT1",
            press_line="PL-01",
            steamed_at_s=1760000150,
            steam_min=72.0,
            press_mpa=3.1,
            pore_density=50.0,
            moisture_pct=14.0,
            cell_wall_um=1.9,
            thickness_raw_mm=-999.0,
            rebound_pct=78.0,
            rule_version=1,
        )
        late_bale = CorkBaleRecord(
            bale_code="CB-2026-LATE1",
            press_line="PL-02",
            steamed_at_s=1760001000,
            steam_min=70.0,
            press_mpa=3.2,
            pore_density=51.0,
            moisture_pct=14.2,
            cell_wall_um=1.92,
            thickness_raw_mm=24.5,
            rebound_pct=79.1,
            rule_version=1,
        )
        # Over-steamed brittle shard on PL-04 to demonstrate quarantine isolation
        brittle_bales = [
            CorkBaleRecord(
                bale_code=f"CB-2026-BR{idx:02d}",
                press_line="PL-04",
                steamed_at_s=1760000200 + idx * 10,
                steam_min=132.0,
                press_mpa=4.8,
                pore_density=68.0,
                moisture_pct=24.0,
                cell_wall_um=1.4,
                thickness_raw_mm=22.0,
                rebound_pct=53.5,
                rule_version=1,
            )
            for idx in range(4)
        ]
        window = SteamingWindow(window_start_s=1760000100, window_end_s=1760000600)
        report = verify.ingest_and_reconcile(
            records=[*clean_bales, sentinel_bale, late_bale],
            batch_id="demo-shift-01",
            window=window,
        )
        brittle_report = verify.ingest_and_reconcile(
            records=brittle_bales,
            batch_id="demo-shift-brittle",
            window=window,
        )
        eq_report = verify.verify_five_mode_equivalence(clean_bales, micro_size=5)
        return {
            "mode": "demo",
            "active_rule_version": report.active_rule_version,
            "batch_drift_sigma": report.drift_sigma,
            "rebound_mean": round(report.rebound_mean, 6),
            "rebound_variance": round(report.rebound_variance, 6),
            "valid_count": report.valid_count,
            "sentinel_isolated": report.sentinel_count,
            "window_rejected": report.window_rejected,
            "brittle_batch_quarantined": not brittle_report.accepted,
            "quarantine_count": len(store.list_quarantines()),
            "reconcile_digest": report.canonical_digest,
            "five_mode_equivalent": eq_report.all_equivalent,
            "five_mode_max_diff": eq_report.max_abs_diff,
        }
    finally:
        store.close()


def run_bench(items: int = 1000, batch_size: int = 32) -> dict[str, object]:
    """Run O(N) linear scalability benchmark."""
    store = BaleStoreService(db_path=":memory:")
    try:
        verify = CorkVerifyService(store=store)
        report = verify.run_linear_benchmark(items=items, batch_size=batch_size)
        return {"mode": "bench", **report.to_payload()}
    finally:
        store.close()


def run_fault_replay() -> dict[str, object]:
    """Replay five-mode equivalence and version-rollback dirty-batch isolation."""
    store = BaleStoreService(db_path=":memory:")
    try:
        batcher = BarkBatcherService()
        verify = CorkVerifyService(store=store, batcher=batcher)
        records = batcher.synthesize_dataset(count=29, rule_version=1)
        eq_report = verify.verify_five_mode_equivalence(records=records, micro_size=6)
        iso_report = verify.replay_version_isolation()
        return {
            "mode": "fault-replay",
            "five_mode_equivalence": eq_report.to_payload(),
            "version_isolation": iso_report.to_payload(),
        }
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cork_elastic",
        description="Natural cork bark steaming press rebound microbatch equivalence CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end cork press aggregation demo")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite database path")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1000, help="Number of cork bales")
    p_bench.add_argument("--batch-size", type=int, default=32, help="Microbatch mold capacity")

    sub.add_parser("fault-replay", help="Replay five-mode equivalence and rollback isolation")

    p_serve = sub.add_parser("serve", help="Run pure stdlib ThreadingHTTPServer")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=18614, help="Bind port")
    p_serve.add_argument(
        "--db-path",
        default=os.environ.get("CORK_DB_PATH", ":memory:"),
        help="SQLite WAL path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(
            json.dumps(
                run_bench(items=args.items, batch_size=args.batch_size),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        server, app = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
