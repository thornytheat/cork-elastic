"""Service facade for cork bark intake, window filtering, and press sharding."""

from __future__ import annotations

from typing import Sequence

from .contracts import CorkBaleRecord, MoldBatch, PressShardPlan, SteamingWindow
from .mold_slicer import (
    build_press_shard_plan,
    filter_steaming_window,
    make_empty_mold_slot,
    slice_mold_microbatches,
    synthesize_cork_bales,
)


class BarkBatcherService:
    """Facade organizing steamed cork bales into windowed microbatches and press shards."""

    def filter_window(
        self,
        records: Sequence[CorkBaleRecord],
        window: SteamingWindow | None,
    ) -> tuple[list[CorkBaleRecord], int]:
        return filter_steaming_window(records, window)

    def make_padding_slot(
        self,
        press_line: str,
        rule_version: int = 1,
        slot_index: int = 0,
        steamed_at_s: int = 1760000000,
    ) -> CorkBaleRecord:
        return make_empty_mold_slot(
            press_line=press_line,
            rule_version=rule_version,
            slot_index=slot_index,
            steamed_at_s=steamed_at_s,
        )

    def build_microbatches(
        self,
        records: Sequence[CorkBaleRecord],
        batch_prefix: str,
        micro_size: int,
        pad_to_capacity: bool = False,
        window: SteamingWindow | None = None,
    ) -> tuple[list[MoldBatch], int]:
        return slice_mold_microbatches(
            records=records,
            batch_prefix=batch_prefix,
            micro_size=micro_size,
            pad_to_capacity=pad_to_capacity,
            window=window,
        )

    def build_shard_plan(
        self,
        records: Sequence[CorkBaleRecord],
        batch_prefix: str,
        shard_lines: Sequence[str] = ("PL-01", "PL-02", "PL-03"),
        mold_capacity: int = 8,
        pad_shards: bool = True,
        window: SteamingWindow | None = None,
    ) -> PressShardPlan:
        return build_press_shard_plan(
            records=records,
            batch_prefix=batch_prefix,
            shard_lines=shard_lines,
            mold_capacity=mold_capacity,
            pad_shards=pad_shards,
            window=window,
        )

    def synthesize_dataset(
        self,
        count: int,
        rule_version: int = 1,
        base_ts: int = 1760000000,
    ) -> list[CorkBaleRecord]:
        return synthesize_cork_bales(
            count=count,
            rule_version=rule_version,
            base_ts=base_ts,
        )
