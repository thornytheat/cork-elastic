"""Independent unit tests for bark_batcher windowing, sharding, and mold padding."""

from __future__ import annotations

import unittest

from cork_elastic.bark_batcher.contracts import CorkBaleRecord, SteamingWindow
from cork_elastic.bark_batcher.service import BarkBatcherService


class TestBarkBatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BarkBatcherService()

    def _make_bale(self, code: str, ts: int, line: str = "PL-01") -> CorkBaleRecord:
        return CorkBaleRecord(
            bale_code=code,
            press_line=line,
            steamed_at_s=ts,
            steam_min=72.0,
            press_mpa=3.1,
            pore_density=51.0,
            moisture_pct=14.2,
            cell_wall_um=1.9,
            thickness_raw_mm=24.4,
            rebound_pct=79.0,
            rule_version=1,
        )

    def test_half_open_steaming_window_boundaries(self) -> None:
        window = SteamingWindow(window_start_s=1000, window_end_s=2000)
        records = [
            self._make_bale("CB-BEFORE", 999),
            self._make_bale("CB-START", 1000),
            self._make_bale("CB-MID", 1500),
            self._make_bale("CB-LAST", 1999),
            self._make_bale("CB-END", 2000),
            self._make_bale("CB-AFTER", 2001),
        ]
        kept, rejected = self.svc.filter_window(records, window)
        self.assertEqual([r.bale_code for r in kept], ["CB-START", "CB-MID", "CB-LAST"])
        self.assertEqual(rejected, 3)

    def test_invalid_window_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SteamingWindow(window_start_s=2000, window_end_s=2000)
        with self.assertRaises(ValueError):
            SteamingWindow(window_start_s=2100, window_end_s=2000)

    def test_microbatch_slicing_with_empty_mold_padding(self) -> None:
        records = self.svc.synthesize_dataset(count=10, rule_version=1)
        batches, rejected = self.svc.build_microbatches(
            records=records,
            batch_prefix="shift-a",
            micro_size=4,
            pad_to_capacity=True,
        )
        self.assertEqual(rejected, 0)
        self.assertEqual(len(batches), 3)
        self.assertEqual([len(b.records) for b in batches], [4, 4, 4])
        self.assertEqual([b.valid_slots for b in batches], [4, 4, 2])
        self.assertEqual([b.padded_slots for b in batches], [0, 0, 2])
        self.assertTrue(all(r.is_padding for r in batches[2].records[2:]))

    def test_press_shard_plan_routes_known_and_unknown_lines(self) -> None:
        records = [
            self._make_bale("CB-01", 1100, "PL-01"),
            self._make_bale("CB-02", 1120, "PL-02"),
            self._make_bale("CB-03", 1140, "PL-99"),
            self._make_bale("CB-04", 1160, "PL-03"),
        ]
        plan = self.svc.build_shard_plan(
            records=records,
            batch_prefix="run-1",
            shard_lines=("PL-01", "PL-02", "PL-03"),
            mold_capacity=4,
            pad_shards=True,
        )
        self.assertEqual(plan.total_input, 4)
        self.assertEqual(plan.in_window_count, 4)
        self.assertEqual(sum(s.valid_slots for s in plan.shards), 4)
        self.assertTrue(all(len(s.records) % 4 == 0 for s in plan.shards))
        self.assertEqual(plan.padded_slots, sum(s.padded_slots for s in plan.shards))

    def test_empty_mold_padding_slot_carries_decoy_values_flagged(self) -> None:
        slot = self.svc.make_padding_slot("PL-02", rule_version=2, slot_index=3)
        self.assertTrue(slot.is_padding)
        self.assertEqual(slot.bale_code, "")
        self.assertEqual(slot.press_line, "PL-02")
        self.assertGreater(slot.steam_min, 150.0)

    def test_synthesize_dataset_is_deterministic_and_roundtrips_payload(self) -> None:
        ds1 = self.svc.synthesize_dataset(count=7, rule_version=3)
        ds2 = self.svc.synthesize_dataset(count=7, rule_version=3)
        self.assertEqual(ds1, ds2)
        reconstructed = CorkBaleRecord.from_payload(ds1[0].to_payload())
        self.assertEqual(reconstructed, ds1[0])


if __name__ == "__main__":
    unittest.main()
