"""Fixed-rate transfers inside one communication slot.

Duration is ``size_bits / bit_rate_bps``. A transfer is only tentative when
the whole packet fits in the time left before the reserved control summary
and the caller has already accepted the link gate. This module does not
advance wind, buoys, or residuals.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from maritime_uav.envs.errors import PhysicalStateError

RESULT_SUCCESS = "success"
RESULT_SLOT = "slot_insufficient"
RESULT_ENERGY = "energy_insufficient"
RESULT_RANGE = "out_of_service_range"
RESULT_CHANNEL = "channel_failure"
RESULT_RESERVED = "reserved"
RESULT_NOT_STARTED = "not_started"
RESULT_INTERRUPTED = "interrupted"
_TIME_EPS = 1e-12
_JOULE_TOL = 1e-9


def transmission_seconds(size_bits: int, bit_rate_bps: float) -> float:
    """Airtime of one complete packet at a fixed effective bit rate."""

    if type(size_bits) is not int or isinstance(size_bits, bool) or size_bits <= 0:
        raise PhysicalStateError("packet size must be a positive integer")
    if isinstance(bit_rate_bps, bool) or not isinstance(bit_rate_bps, (int, float)):
        raise PhysicalStateError("bit rate must be a real number")
    if bit_rate_bps <= 0.0:
        raise PhysicalStateError("bit rate must be positive")
    return size_bits / float(bit_rate_bps)


@dataclass(frozen=True, slots=True)
class TransferAsk:
    """One pilot, collection, upload, or the reserved control summary."""

    kind: str
    packet_id: str | None
    buoy_id: str | None
    size_bits: int
    snr_db: float | None
    in_range: bool
    direction: str | None
    transmitter_kind: str | None
    transmitter_id: str | None
    receiver_kind: str | None
    receiver_id: str | None
    buoy_tx_seconds: float
    occupy_seconds: float


@dataclass(frozen=True, slots=True)
class TransferOutcome:
    """Result of one ask. ``energy_j`` is the radio energy actually spent."""

    kind: str
    result: str
    packet_id: str | None
    buoy_id: str | None
    start_s: float
    end_s: float
    duration_s: float
    energy_j: float
    snr_db: float | None
    direction: str | None
    transmitter_kind: str | None
    transmitter_id: str | None
    receiver_kind: str | None
    receiver_id: str | None


def _seconds_before(start: float, end: float, cutoff_s: float | None) -> float:
    """Length of ``[start, end]`` that occurs before ``cutoff_s``.

    ``None`` keeps the whole interval. A cutoff at ``start`` contributes nothing.
    """

    if cutoff_s is None or cutoff_s >= end - _TIME_EPS:
        return end - start
    if cutoff_s <= start + _TIME_EPS:
        return 0.0
    return cutoff_s - start


def plan_slot(
    asks: tuple[TransferAsk, ...],
    *,
    slot_start_s: float,
    slot_duration_s: float,
    control_summary_s: float,
    snr_threshold_db: float,
    buoy_tx_power_w: float,
    uav_rf_power_w: float,
    buoy_energy_j: dict[str, float],
    cutoff_s: float | None = None,
    link_of: Callable[[TransferAsk], tuple[float | None, bool]] | None = None,
) -> tuple[tuple[TransferOutcome, ...], float]:
    """Walk asks in order. Return outcomes and the UAV radio energy in joules.

    Start times follow the full requested durations, so a later ask keeps the
    position it had on the schedule. ``cutoff_s`` is the caller's first
    envelope breach. An ask that starts at or after that time does not run.
    An ask that already started spends only the airtime that occurred. A pilot
    request does not use the buoy radio; only the reply that was actually on
    the air does. The buoy ledger is reduced by that executed reply. The gate
    still requires the buoy to hold the full requested reply before an ask is
    admitted. A remainder within ``1e-9`` J of that full reply is admitted,
    and a tinier negative ledger is stored as zero. A later rejection of the
    whole step discards the ledger. ``link_of`` is called only for an ask
    that starts, after the cutoff check and before range, SNR, and energy.
    """

    cursor = 0.0
    usable = slot_duration_s - control_summary_s
    outcomes: list[TransferOutcome] = []
    rf_j = 0.0
    for ask in asks:
        if ask.kind == "control_summary":
            continue
        start = slot_start_s + cursor
        end = start + ask.occupy_seconds
        if cutoff_s is not None and start >= cutoff_s - _TIME_EPS:
            cursor += ask.occupy_seconds
            outcomes.append(_outcome(ask, RESULT_NOT_STARTED, start, 0.0, 0.0))
            continue
        if cursor + ask.occupy_seconds > usable + 1e-9:
            outcomes.append(_outcome(ask, RESULT_SLOT, start, 0.0, 0.0))
            continue
        if link_of is not None:
            snr_db, in_range = link_of(ask)
            ask = replace(ask, snr_db=snr_db, in_range=in_range)
        if not ask.in_range:
            outcomes.append(_outcome(ask, RESULT_RANGE, start, 0.0, 0.0))
            continue
        if ask.snr_db is None or not math.isfinite(ask.snr_db):
            raise PhysicalStateError(f"{ask.kind} SNR is not finite")
        full_buoy = buoy_tx_power_w * ask.buoy_tx_seconds
        if ask.buoy_id is not None and full_buoy > 0.0:
            remaining = buoy_energy_j.get(ask.buoy_id)
            if remaining is None or remaining + _JOULE_TOL < full_buoy:
                outcomes.append(_outcome(ask, RESULT_ENERGY, start, 0.0, 0.0))
                continue
        cursor += ask.occupy_seconds
        occupy_ran = _seconds_before(start, end, cutoff_s)
        reply_ran = 0.0
        if ask.buoy_tx_seconds > 0.0:
            reply_start = end - ask.buoy_tx_seconds
            reply_ran = _seconds_before(reply_start, end, cutoff_s)
        buoy_joule = buoy_tx_power_w * reply_ran
        radio = uav_rf_power_w * occupy_ran if ask.kind == "upload" else 0.0
        if ask.buoy_id is not None and buoy_joule > 0.0:
            updated = buoy_energy_j[ask.buoy_id] - buoy_joule
            if -_JOULE_TOL < updated < 0.0:
                updated = 0.0
            buoy_energy_j[ask.buoy_id] = updated
        completed = occupy_ran >= ask.occupy_seconds - _TIME_EPS
        if completed:
            snr = ask.snr_db if ask.snr_db is not None else 0.0
            result = RESULT_SUCCESS if snr >= snr_threshold_db else RESULT_CHANNEL
            duration = ask.occupy_seconds
        else:
            result = RESULT_INTERRUPTED
            duration = occupy_ran
        spent = buoy_joule if ask.kind != "upload" else radio
        rf_j += radio
        outcomes.append(_outcome(ask, result, start, duration, spent))
    summary_start = slot_start_s + usable
    if cutoff_s is None or summary_start < cutoff_s - _TIME_EPS:
        outcomes.append(
            TransferOutcome(
                kind="control_summary",
                result=RESULT_RESERVED,
                packet_id=None,
                buoy_id=None,
                start_s=summary_start,
                end_s=summary_start + control_summary_s,
                duration_s=control_summary_s,
                energy_j=0.0,
                snr_db=None,
                direction=None,
                transmitter_kind=None,
                transmitter_id=None,
                receiver_kind=None,
                receiver_id=None,
            )
        )
    return (tuple(outcomes), rf_j)


def _outcome(
    ask: TransferAsk,
    result: str,
    start_s: float,
    duration_s: float,
    energy_j: float,
) -> TransferOutcome:
    return TransferOutcome(
        kind=ask.kind,
        result=result,
        packet_id=ask.packet_id,
        buoy_id=ask.buoy_id,
        start_s=start_s,
        end_s=start_s + duration_s,
        duration_s=duration_s,
        energy_j=energy_j,
        snr_db=ask.snr_db,
        direction=ask.direction,
        transmitter_kind=ask.transmitter_kind,
        transmitter_id=ask.transmitter_id,
        receiver_kind=ask.receiver_kind,
        receiver_id=ask.receiver_id,
    )
