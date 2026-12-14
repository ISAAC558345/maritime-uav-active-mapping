"""Per-packet delivery ledger implementing the sole team objective (Eq. 2).

Reward rule:
- Only the first complete shore delivery of packet ``p`` with
  ``delivery_time_s <= deadline_time_s`` (inclusive) credits
  ``importance * size_bits``.
- Duplicate deliveries, late deliveries, unuploaded cache items, map refreshes,
  and SNR improvements credit strictly ``0.0``.
- Undiscounted finite horizon (``gamma = 1.0``).
"""

from __future__ import annotations

from dataclasses import dataclass

from maritime_uav.core.errors import MissionStateError
from maritime_uav.core.types import DeliveryLedgerEntry
from maritime_uav.env.config import PacketSpec

_DEADLINE_EPS = 1e-12


@dataclass
class _MutablePacketLedgerEntry:
    spec: PacketSpec
    first_delivered_time_s: float | None = None
    on_time: bool = False
    reward_credited: float = 0.0
    delivery_attempt_count: int = 0


class PacketLedger:
    """Authoritative packet delivery and reward accountant across all rounds."""

    def __init__(self, packet_specs: tuple[PacketSpec, ...]) -> None:
        self._entries: dict[str, _MutablePacketLedgerEntry] = {
            spec.packet_id: _MutablePacketLedgerEntry(spec=spec) for spec in packet_specs
        }
        self._order: tuple[str, ...] = tuple(spec.packet_id for spec in packet_specs)
        self._total_reward_emitted: float = 0.0
        self._total_bits_emitted: int = 0

    def clone(self) -> PacketLedger:
        copy_ledger = PacketLedger(tuple(self._entries[pid].spec for pid in self._order))
        copy_ledger._total_reward_emitted = self._total_reward_emitted
        copy_ledger._total_bits_emitted = self._total_bits_emitted
        for pid, src in self._entries.items():
            dst = copy_ledger._entries[pid]
            dst.first_delivered_time_s = src.first_delivered_time_s
            dst.on_time = src.on_time
            dst.reward_credited = src.reward_credited
            dst.delivery_attempt_count = src.delivery_attempt_count
        return copy_ledger

    def record_shore_delivery(self, packet_id: str, complete_time_s: float) -> tuple[float, int]:
        """Record a complete shore upload and return ``(reward_delta, on_time_bits_delta)``."""

        if packet_id not in self._entries:
            raise MissionStateError(f"unknown_packet_id:{packet_id}")
        rec = self._entries[packet_id]
        rec.delivery_attempt_count += 1
        if rec.first_delivered_time_s is not None:
            # Duplicate arrival: never double-count across or within rounds
            return (0.0, 0)
        rec.first_delivered_time_s = float(complete_time_s)
        if complete_time_s <= rec.spec.deadline_time_s + _DEADLINE_EPS:
            rec.on_time = True
            credit = float(rec.spec.importance) * int(rec.spec.size_bits)
            rec.reward_credited = credit
            self._total_reward_emitted += credit
            self._total_bits_emitted += int(rec.spec.size_bits)
            return (credit, int(rec.spec.size_bits))
        rec.on_time = False
        rec.reward_credited = 0.0
        return (0.0, 0)

    def entries(self) -> tuple[DeliveryLedgerEntry, ...]:
        return tuple(
            DeliveryLedgerEntry(
                packet_id=rec.spec.packet_id,
                round_index=rec.spec.round_index,
                size_bits=rec.spec.size_bits,
                importance=rec.spec.importance,
                release_time_s=rec.spec.release_time_s,
                deadline_time_s=rec.spec.deadline_time_s,
                first_delivered_time_s=rec.first_delivered_time_s,
                on_time=rec.on_time,
                reward_credited=rec.reward_credited,
                delivery_attempt_count=rec.delivery_attempt_count,
            )
            for rec in (self._entries[pid] for pid in self._order)
        )

    def recompute_total_reward(self) -> float:
        """Recompute total episode reward strictly from per-packet first-arrival records."""

        total = 0.0
        for pid in self._order:
            rec = self._entries[pid]
            if (
                rec.first_delivered_time_s is not None
                and rec.first_delivered_time_s <= rec.spec.deadline_time_s + _DEADLINE_EPS
            ):
                total += float(rec.spec.importance) * int(rec.spec.size_bits)
        return total

    def total_reward_emitted(self) -> float:
        return self._total_reward_emitted

    def total_bits_emitted(self) -> int:
        return self._total_bits_emitted

    def is_reconciled(self, tol: float = 1e-12) -> bool:
        return abs(self._total_reward_emitted - self.recompute_total_reward()) <= tol
