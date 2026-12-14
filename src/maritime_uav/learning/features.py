"""Public-only feature extraction for shore history and joint candidates.

Strictly reads ``ShoreDecisionView``, public ``EventMissionConfig``,
``SpatiotemporalBeliefMap``, and ``JointCandidate`` objects. Hidden truth,
unreleased work orders, and RNG state are never referenced.
"""

from __future__ import annotations

import numpy as np

from maritime_uav.core.types import (
    EventKind,
    JointCandidate,
    ObservationStatus,
    PacketLocation,
    ShoreDecisionView,
)
from maritime_uav.env.config import EventMissionConfig
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap

_EVENT_KINDS: tuple[EventKind, ...] = (
    EventKind.ORDER_RELEASE,
    EventKind.SUMMARY_ARRIVAL,
    EventKind.COMMAND_ARRIVAL,
    EventKind.LEG_COMPLETE,
    EventKind.COMM_COMPLETE,
    EventKind.MISSION_END,
)

_CANDIDATE_CATEGORIES: tuple[str, ...] = (
    "direct_probe",
    "dedicated_probe",
    "service",
    "upload",
    "hold",
)

CANDIDATE_FEATURE_DIM: int = len(_CANDIDATE_CATEGORIES) + 7


def shore_state_feature_dim(config: EventMissionConfig) -> int:
    """Fixed-length state feature dimension for the given mission config."""

    # Global clock & summary stats (12) + per-UAV telemetry (6 * N) + per-buoy belief summary (4 * B)
    return 12 + 6 * len(config.uavs) + 4 * len(config.buoys)


def extract_shore_state_features(
    view: ShoreDecisionView,
    config: EventMissionConfig,
    mapper: SpatiotemporalBeliefMap,
) -> np.ndarray:
    """Encode shore-visible history into a finite float32 feature vector."""

    horizon = max(1.0, config.horizon_end_s)
    now = float(view.time_s)
    time_frac = now / horizon

    trigger_oh = [1.0 if view.trigger_event is k else 0.0 for k in _EVENT_KINDS]

    valid_summaries = sum(
        1 for s in view.arrived_summaries if s.status is ObservationStatus.VALID_READING
    )
    no_pilot_summaries = sum(
        1 for s in view.arrived_summaries if s.status is ObservationStatus.CONFIRMED_NO_PILOT
    )
    pending_summaries = float(view.pending_summary_count)

    at_buoy = [p for p in view.released_packets if p.location is PacketLocation.AT_BUOY]
    in_cache = [p for p in view.released_packets if p.location is PacketLocation.IN_UAV_CACHE]
    delivered = [p for p in view.released_packets if p.location is PacketLocation.AT_SHORE_BASE]
    min_dl_margin = min(
        ((p.deadline_time_s - now) / horizon for p in (at_buoy + in_cache)),
        default=1.0,
    )

    feats: list[float] = [
        time_frac,
        float(len(at_buoy)) / max(1.0, float(len(config.packets))),
        float(len(in_cache)) / max(1.0, float(len(config.packets))),
        float(len(delivered)) / max(1.0, float(len(config.packets))),
        float(np.clip(min_dl_margin, -1.0, 1.0)),
        float(min(10, valid_summaries)) / 10.0,
        float(min(10, no_pilot_summaries)) / 10.0,
        float(min(10, pending_summaries)) / 10.0,
    ]
    # Include trigger indicators (6 values, compressed to 4 core categories so total global = 12)
    feats.extend(
        [
            trigger_oh[0],  # order_release
            trigger_oh[1],  # summary_arrival
            max(trigger_oh[3], trigger_oh[4]),  # leg/comm complete
            float(len(view.demand_cues)) / 4.0,
        ]
    )

    # Per-UAV visible telemetry
    w = max(1.0, config.domain_width_m)
    h = max(1.0, config.domain_height_m)
    for uav, spec in zip(view.uavs, config.uavs, strict=True):
        is_locked = 1.0 if uav.busy_until_s > now + 1e-9 else 0.0
        rem_busy = max(0.0, uav.busy_until_s - now) / horizon
        feats.extend(
            [
                (uav.position.x_m - config.origin_x_m) / w,
                (config.origin_y_m - uav.position.y_m) / h,
                uav.battery_j / max(1.0, spec.battery_capacity_j),
                float(len(uav.cache_packet_ids)) / max(1.0, float(spec.cache_capacity_packets)),
                is_locked,
                rem_busy,
            ]
        )

    # Per-buoy shore map posterior summary across configured public service points
    for bspec in config.buoys:
        pts = config.buoy_service_points.get(bspec.buoy_id, ())
        if not pts:
            feats.extend([0.0, 1.0, 1.0, 0.0])
            continue
        means: list[float] = []
        vars_: list[float] = []
        ages: list[float] = []
        for pt in pts:
            m_db, v_db2, obs_t = mapper.link_residual_stats(
                view.belief, buoy_id=bspec.buoy_id, point_xy=pt
            )
            means.append(m_db)
            vars_.append(v_db2)
            ages.append(1.0 if obs_t is None else min(1.0, max(0.0, now - obs_t) / horizon))
        spread = (max(means) - min(means)) if len(means) > 1 else 0.0
        feats.extend(
            [
                float(np.mean(means)) / 10.0,
                float(np.mean(vars_)) / max(1.0, config.buoy_to_uav.residual_sigma_db ** 2),
                float(np.mean(ages)),
                float(spread) / 10.0,
            ]
        )

    arr = np.asarray(feats, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite shore state feature produced")
    return arr


def extract_candidate_features(
    candidates: tuple[JointCandidate, ...],
    *,
    max_candidates: int,
    horizon_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode legal candidates into padded ``(cand_feats[K, D], mask[K])`` arrays."""

    feats = np.zeros((max_candidates, CANDIDATE_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((max_candidates,), dtype=np.bool_)
    h = max(1.0, float(horizon_s))

    for idx, cand in enumerate(candidates[:max_candidates]):
        mask[idx] = True
        cat_oh = [1.0 if cand.category == cat else 0.0 for cat in _CANDIDATE_CATEGORIES]
        has_probe = 1.0 if cand.probe_message_key is not None else 0.0
        active_legs = sum(1 for a in cand.assignments if a.action_kind not in ("hold", "locked_continue"))
        mean_travel = (
            sum(a.estimated_travel_s for a in cand.assignments) / max(1, len(cand.assignments))
        )
        row = cat_oh + [
            cand.estimated_expected_delivery / 200.0,
            cand.extra_travel_s / h,
            float(np.clip(cand.min_deadline_margin_s / h, -1.0, 1.0)),
            cand.uncertainty_reduction,
            cand.coarse_score / 200.0,
            has_probe,
            float(active_legs) / max(1.0, float(len(cand.assignments))) + 0.0 * mean_travel,
        ]
        feats[idx] = np.asarray(row, dtype=np.float32)

    return feats, mask
