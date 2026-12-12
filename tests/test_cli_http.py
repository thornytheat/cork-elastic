"""Integration tests for CLI commands and pure stdlib HTTP API endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from cork_elastic.bale_store.contracts import RuleProfile
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.cli import main as cli_main
from cork_elastic.http_api import CorkApiApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def _run_cli_json(self, argv: list[str]) -> dict[str, object]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        self.assertEqual(code, 0)
        return json.loads(buf.getvalue())

    def test_cli_demo_outputs_structured_reconciliation_diagnostics(self) -> None:
        payload = self._run_cli_json(["demo"])
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["active_rule_version"], 1)
        self.assertTrue(payload["five_mode_equivalent"])
        self.assertTrue(payload["brittle_batch_quarantined"])
        self.assertEqual(payload["sentinel_isolated"], 1)
        self.assertEqual(payload["window_rejected"], 1)
        self.assertGreaterEqual(int(payload["quarantine_count"]), 1)

    def test_cli_bench_outputs_throughput_p95_and_peak_memory(self) -> None:
        payload = self._run_cli_json(["bench", "--items", "128", "--batch-size", "32"])
        self.assertEqual(payload["mode"], "bench")
        self.assertEqual(payload["items"], 128)
        self.assertGreater(float(payload["throughput_items_per_s"]), 0.0)
        self.assertGreater(float(payload["peak_memory_kb"]), 0.0)

    def test_cli_fault_replay_confirms_equivalence_and_version_isolation(self) -> None:
        payload = self._run_cli_json(["fault-replay"])
        self.assertEqual(payload["mode"], "fault-replay")
        eq = payload["five_mode_equivalence"]
        iso = payload["version_isolation"]
        self.assertTrue(eq["all_equivalent"])
        self.assertTrue(eq["digests_identical"])
        self.assertTrue(iso["dirty_batch_rejected"])
        self.assertTrue(iso["weights_preserved"])

    def test_http_dispatch_all_business_endpoints_and_rollback(self) -> None:
        app = CorkApiApp(db_path=":memory:")
        try:
            st, health = app.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = app.dispatch("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            bales = BarkBatcherService().synthesize_dataset(count=10, rule_version=1)
            st, batch_resp = app.dispatch(
                "POST",
                "/api/bales/batches",
                {"batch_id": "http-b1", "records": [b.to_payload() for b in bales]},
            )
            self.assertEqual(st, 200)
            self.assertTrue(batch_resp["report"]["accepted"])

            st, cp_resp = app.dispatch("GET", "/api/bales/checkpoints?line_scope=global")
            self.assertEqual(st, 200)
            self.assertEqual(cp_resp["checkpoint"]["step_count"], 1)

            app.store.register_rule_version(RuleProfile(rule_version=2), activate=True)
            st, rb_resp = app.dispatch(
                "POST", "/api/bales/versions/rollback", {"target_version": 1}
            )
            self.assertEqual(st, 200)
            self.assertEqual(rb_resp["active_rule"]["rule_version"], 1)

            st, rec_resp = app.dispatch("POST", "/api/bales/reconcile", {"count": 12, "micro_size": 4})
            self.assertEqual(st, 200)
            self.assertTrue(rec_resp["reconcile"]["all_equivalent"])
        finally:
            app.close()

    def test_http_dispatch_error_status_codes(self) -> None:
        app = CorkApiApp(db_path=":memory:")
        try:
            st404, _ = app.dispatch("GET", "/unknown-endpoint")
            self.assertEqual(st404, 404)
            st400, _ = app.dispatch("POST", "/api/bales/batches", {"batch_id": ""})
            self.assertEqual(st400, 400)
            st409, _ = app.dispatch(
                "POST", "/api/bales/versions/rollback", {"target_version": 999}
            )
            self.assertEqual(st409, 409)
        finally:
            app.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
                self.assertEqual(data["active_rule_version"], 1)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/bales/reconcile",
                data=json.dumps({"count": 10, "micro_size": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["reconcile"]["all_equivalent"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()
