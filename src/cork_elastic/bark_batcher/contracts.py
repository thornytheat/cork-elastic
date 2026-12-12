"""Data contracts for natural cork bark steaming intake and press sharding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorkBaleRecord:
    """Single natural cork bark bale measurement after boiling and pressing."""

    bale_code: str
    press_line: str
    steamed_at_s: int
    steam_min: float
    press_mpa: float
    pore_density: float
    moisture_pct: float
    cell_wall_um: float
    thickness_raw_mm: float
    rebound_pct: float
    rule_version: int = 1
    is_padding: bool = False

    def to_payload(self) -> dict[str, object]:
        return {
            "bale_code": self.bale_code,
            "press_line": self.press_line,
            "steamed_at_s": self.steamed_at_s,
            "steam_min": self.steam_min,
            "press_mpa": self.press_mpa,
            "pore_density": self.pore_density,
            "moisture_pct": self.moisture_pct,
            "cell_wall_um": self.cell_wall_um,
            "thickness_raw_mm": self.thickness_raw_mm,
            "rebound_pct": self.rebound_pct,
            "rule_version": self.rule_version,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> CorkBaleRecord:
        return cls(
            bale_code=str(payload["bale_code"]),
            press_line=str(payload.get("press_line", "PL-01")),
            steamed_at_s=int(payload["steamed_at_s"]),
            steam_min=float(payload["steam_min"]),
            press_mpa=float(payload["press_mpa"]),
            pore_density=float(payload["pore_density"]),
            moisture_pct=float(payload["moisture_pct"]),
            cell_wall_um=float(payload["cell_wall_um"]),
            thickness_raw_mm=float(payload["thickness_raw_mm"]),
            rebound_pct=float(payload["rebound_pct"]),
            rule_version=int(payload.get("rule_version", 1)),
            is_padding=bool(payload.get("is_padding", False)),
        )


@dataclass(frozen=True)
class SteamingWindow:
    """Half-open steaming completion window [window_start_s, window_end_s)."""

    window_start_s: int
    window_end_s: int

    def __post_init__(self) -> None:
        if self.window_end_s <= self.window_start_s:
            raise ValueError("window_end_s must be strictly greater than window_start_s")

    def contains(self, timestamp_s: int) -> bool:
        return self.window_start_s <= timestamp_s < self.window_end_s


@dataclass(frozen=True)
class MoldBatch:
    """Fixed-capacity press mold batch with explicit valid and padded counts."""

    batch_id: str
    press_line: str
    records: tuple[CorkBaleRecord, ...]
    valid_slots: int
    padded_slots: int
    window_rejected: int = 0


@dataclass(frozen=True)
class PressShardPlan:
    """Multi-press-line sharded execution plan produced from raw cork bales."""

    shards: tuple[MoldBatch, ...]
    total_input: int
    in_window_count: int
    window_rejected_count: int
    padded_slots: int
