"""Core slicing, window filtering, empty-mold padding, and sharding kernel."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from .contracts import CorkBaleRecord, MoldBatch, PressShardPlan, SteamingWindow


def filter_steaming_window(
    records: Sequence[CorkBaleRecord], window: SteamingWindow | None
) -> tuple[list[CorkBaleRecord], int]:
    """Filter non-padding bales by strict half-open steaming window [start, end)."""
    if window is None:
        return list(records), 0
    accepted: list[CorkBaleRecord] = []
    rejected = 0
    for rec in records:
        if rec.is_padding or window.contains(rec.steamed_at_s):
            accepted.append(rec)
        else:
            rejected += 1
    return accepted, rejected


def make_empty_mold_slot(
    press_line: str, rule_version: int, slot_index: int, steamed_at_s: int
) -> CorkBaleRecord:
    """Create an empty-mold filler row that carries non-zero decoy readings."""
    return CorkBaleRecord(
        "", press_line, steamed_at_s, 199.0 + float(slot_index), 9.5, 120.0, 45.0,
        5.5, 32.0, 15.0, rule_version, True,
    )


def slice_mold_microbatches(
    records: Sequence[CorkBaleRecord],
    batch_prefix: str,
    micro_size: int,
    pad_to_capacity: bool = False,
    window: SteamingWindow | None = None,
) -> tuple[list[MoldBatch], int]:
    """Slice cork bales into microbatches with optional empty-mold right-padding."""
    if micro_size <= 0:
        raise ValueError("micro_size must be positive")
    filtered, rejected = filter_steaming_window(records, window)
    if not filtered:
        return [], rejected
    batches: list[MoldBatch] = []
    for idx in range(0, len(filtered), micro_size):
        chunk = list(filtered[idx : idx + micro_size])
        valid_slots = sum(1 for item in chunk if not item.is_padding)
        padded_slots = len(chunk) - valid_slots
        if pad_to_capacity and len(chunk) < micro_size:
            need = micro_size - len(chunk)
            ref = chunk[0]
            chunk.extend(
                make_empty_mold_slot(ref.press_line, ref.rule_version, p, ref.steamed_at_s)
                for p in range(need)
            )
            padded_slots += need
        batches.append(
            MoldBatch(
                f"{batch_prefix}-mb-{idx // micro_size:04d}", chunk[0].press_line,
                tuple(chunk), valid_slots, padded_slots, rejected if idx == 0 else 0,
            )
        )
    return batches, rejected


def build_press_shard_plan(
    records: Sequence[CorkBaleRecord],
    batch_prefix: str,
    shard_lines: Sequence[str] = ("PL-01", "PL-02", "PL-03"),
    mold_capacity: int = 8,
    pad_shards: bool = True,
    window: SteamingWindow | None = None,
) -> PressShardPlan:
    """Distribute cork bales across hydraulic press lines with deterministic padding."""
    if not shard_lines:
        raise ValueError("shard_lines must not be empty")
    if mold_capacity <= 0:
        raise ValueError("mold_capacity must be positive")
    filtered, rejected = filter_steaming_window(records, window)
    buckets: dict[str, list[CorkBaleRecord]] = {line: [] for line in shard_lines}
    for rec in filtered:
        if rec.press_line in buckets:
            target = rec.press_line
        else:
            digest = hashlib.blake2b(rec.bale_code.encode("utf-8"), digest_size=4).digest()
            target = shard_lines[int.from_bytes(digest, "big") % len(shard_lines)]
        buckets[target].append(rec)

    shards: list[MoldBatch] = []
    total_padded = 0
    for s_idx, line in enumerate(shard_lines):
        rows = list(buckets[line])
        if not rows:
            continue
        valid_slots = sum(1 for item in rows if not item.is_padding)
        padded_slots = len(rows) - valid_slots
        if pad_shards and (len(rows) % mold_capacity != 0):
            add_n = mold_capacity - (len(rows) % mold_capacity)
            ref = rows[0]
            rows.extend(make_empty_mold_slot(line, ref.rule_version, p, ref.steamed_at_s) for p in range(add_n))
            padded_slots += add_n
        total_padded += padded_slots
        shards.append(
            MoldBatch(
                f"{batch_prefix}-{line}", line, tuple(rows), valid_slots,
                padded_slots, rejected if s_idx == 0 else 0,
            )
        )
    in_window_valid = sum(1 for r in filtered if not r.is_padding)
    return PressShardPlan(tuple(shards), len(records), in_window_valid, rejected, total_padded)


def synthesize_cork_bales(
    count: int,
    rule_version: int = 1,
    base_ts: int = 1760000000,
    press_lines: Sequence[str] = ("PL-01", "PL-02", "PL-03"),
) -> list[CorkBaleRecord]:
    """Generate deterministic natural cork bark bale records for verification."""
    records: list[CorkBaleRecord] = []
    for idx in range(count):
        phase = (idx * 17 + 5) % 29
        pore = 38.0 + (phase * 1.45) + 2.2 * math.sin(idx * 0.37)
        moisture = 10.5 + ((idx * 11) % 19) * 0.55
        press = 2.1 + ((idx * 7) % 13) * 0.24
        wall = 1.35 + ((idx * 5) % 11) * 0.12
        steam = 58.0 + ((idx * 13) % 23) * 1.5
        rebound = (
            79.2 - 0.08 * (pore - 52.0) + 0.35 * (moisture - 14.5)
            + 0.90 * (press - 3.2) + 2.10 * (wall - 1.95) - 0.06 * (steam - 72.0)
        )
        records.append(
            CorkBaleRecord(
                f"CB-2026-{idx + 1:05d}", press_lines[idx % len(press_lines)],
                base_ts + idx * 15, round(steam, 4), round(press, 4), round(pore, 4),
                round(moisture, 4), round(wall, 4), round(24.0 + 0.15 * (idx % 9), 4),
                round(rebound, 6), rule_version, False,
            )
        )
    return records
