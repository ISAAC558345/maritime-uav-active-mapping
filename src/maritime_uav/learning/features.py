"""Public-only feature extraction for shore history, joint candidates, and probe targets.

Strict information boundary:
- Never reads ``len(config.packets)`` (which would leak unreleased future orders).
- Uses only public fleet/domain constants and fields inside ``ShoreDecisionView``.
- Encodes per-UAV action semantics (action type, continuous service waypoint,
  target buoy, probed buoy, travel duration, and reassignment/arrival margin) so
  swapping observers, users, or targets is naturally distinguishable by the policy.
"""

from __future__ import annotations

import numpy as np

from maritime_uav.core.types import (
    EventKind,
    JointCandidate,
    ObservationStatus,
    PacketLocation,
    ProbeSpec,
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

_UAV_ACTION_KINDS: tuple[str, ...] = (
    "hold",
    "locked_continue",
    "service_collect",
    "direct_with_probe",
    "dedicated_probe",
    "upload_shore",
)

GLOBAL_CANDIDATE_FEATURE_DIM: int = len(_CANDIDATE_CATEGORIES) + 6
PER_UAV_CANDIDATE_FEATURE_DIM: int = len(_UAV_ACTION_KINDS) + 7
PROBE_TARGET_FEATURE_DIM: int = 8


def candidate_feature_dim(config: EventMissionConfig | None = None, *, num_uavs: int = 2) -> int:
    n = len(config.uavs) if config is not None else int(num_uavs)
    return GLOBAL_CANDIDATE_FEATURE_DIM + n * PER_UAV_CANDIDATE_FEATURE_DIM


# Default 2-UAV constant for convenience; always prefer ``candidate_feature_dim(config)``
CANDIDATE_FEATURE_DIM: int = candidate_feature_dim(num_uavs=2)


def shore_state_feature_dim(config: EventMissionConfig) -> int:
    """Fixed-length state feature dimension for the given mission config."""

    return 12 + 6 * len(config.uavs) + 4 * len(config.buoys)


def extract_shore_state_features(
    view: ShoreDecisionView,
    config: EventMissionConfig,
    mapper: SpatiotemporalBeliefMap,
) -> np.ndarray:
    """Encode shore-visible history into a finite float32 vector with ZERO future leakage."""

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

    # Public fixed normalization constant independent of total (including unreleased) packets!
    public_pkt_scale = float(max(1, len(config.uavs) * 2))

    feats: list[float] = [
        time_frac,
        float(len(at_buoy)) / public_pkt_scale,
        float(len(in_cache)) / public_pkt_scale,
        float(len(delivered)) / public_pkt_scale,
        float(np.clip(min_dl_margin, -1.0, 1.0)),
        float(min(10, valid_summaries)) / 10.0,
        float(min(10, no_pilot_summaries)) / 10.0,
        float(min(10, pending_summaries)) / 10.0,
    ]
    feats.extend(
        [
            trigger_oh[0],  # order_release
            trigger_oh[1],  # summary_arrival
            max(trigger_oh[3], trigger_oh[4]),  # leg/comm complete
            float(len(view.demand_cues)) / 4.0,
        ]
    )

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


def _buoy_index_code(buoy_id: str | None, buoy_ids: tuple[str, ...]) -> float:
    if buoy_id is None:
        return 0.0
    if buoy_id in buoy_ids:
        return float(buoy_ids.index(buoy_id) + 1) / float(max(1, len(buoy_ids)))
    # Deterministic fallback hash if config was omitted
    return float((sum(ord(ch) for ch in buoy_id) % 16) + 1) / 16.0


def _uav_index_code(uav_id: str | None, uav_ids: tuple[str, ...]) -> float:
    if uav_id is None:
        return 0.0
    if uav_id in uav_ids:
        return float(uav_ids.index(uav_id) + 1) / float(max(1, len(uav_ids)))
    return float((sum(ord(ch) for ch in uav_id) % 8) + 1) / 8.0


def extract_candidate_features(
    candidates: tuple[JointCandidate, ...],
    *,
    max_candidates: int,
    horizon_s: float,
    config: EventMissionConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode legal candidates with full per-UAV scheduling semantics into ``(feats[K, D], mask[K])``."""

    if config is not None:
        uav_ids = tuple(u.uav_id for u in config.uavs)
        buoy_ids = tuple(b.buoy_id for b in config.buoys)
        origin_x = config.origin_x_m
        origin_y = config.origin_y_m
        width_m = max(1.0, config.domain_width_m)
        height_m = max(1.0, config.domain_height_m)
        num_uavs = len(uav_ids)
    else:
        num_uavs = len(candidates[0].assignments) if candidates else 2
        uav_ids = tuple(a.uav_id for a in candidates[0].assignments) if candidates else tuple(f"uav_{i}" for i in range(num_uavs))
        buoy_ids = tuple(
            sorted(
                {
                    bid
                    for c in candidates
                    for a in c.assignments
                    for bid in (a.target_buoy_id, a.probe_buoy_id)
                    if bid is not None
                }
            )
        )
        origin_x = 0.0
        origin_y = 1200.0
        width_m = 1200.0
        height_m = 1200.0

    feat_dim = candidate_feature_dim(num_uavs=num_uavs)
    feats = np.zeros((max_candidates, feat_dim), dtype=np.float32)
    mask = np.zeros((max_candidates,), dtype=np.bool_)
    h = max(1.0, float(horizon_s))

    for idx, cand in enumerate(candidates[:max_candidates]):
        mask[idx] = True
        cat_oh = [1.0 if cand.category == cat else 0.0 for cat in _CANDIDATE_CATEGORIES]
        active_legs = sum(1 for a in cand.assignments if a.action_kind not in ("hold", "locked_continue"))
        row: list[float] = cat_oh + [
            cand.estimated_expected_delivery / 200.0,
            cand.extra_travel_s / h,
            float(np.clip(cand.min_deadline_margin_s / h, -1.0, 1.0)),
            cand.uncertainty_reduction,
            cand.coarse_score / 200.0,
            float(len(cand.probe_specs)) / max(1.0, float(num_uavs)),
        ]
        # Per-UAV semantic features (observer, action kind, waypoint, buoy, probed buoy, user, timing)
        by_uav = {a.uav_id: a for a in cand.assignments}
        for uid in uav_ids:
            a = by_uav.get(uid)
            if a is None:
                row.extend([0.0] * PER_UAV_CANDIDATE_FEATURE_DIM)
                continue
            ak_oh = [1.0 if a.action_kind == ak else 0.0 for ak in _UAV_ACTION_KINDS]
            tx = (a.target_point.x_m - origin_x) / width_m
            ty = (origin_y - a.target_point.y_m) / height_m
            tb_code = _buoy_index_code(a.target_buoy_id, buoy_ids)
            pb_code = _buoy_index_code(a.probe_buoy_id, buoy_ids)
            pu_code = _uav_index_code(a.potential_user_uav_id, uav_ids)
            travel_norm = a.estimated_travel_s / h
            if a.latest_useful_time_s is not None:
                margin_or_arr = float(np.clip((a.latest_useful_time_s - a.estimated_arrival_s) / h, -1.0, 1.0))
            else:
                margin_or_arr = float(np.clip(a.estimated_arrival_s / h, 0.0, 1.5))
            row.extend(ak_oh + [tx, ty, tb_code, pb_code, pu_code, travel_norm, margin_or_arr])
        _ = active_legs
        feats[idx] = np.asarray(row, dtype=np.float32)

    return feats, mask


def extract_probe_target_features(
    probe: ProbeSpec,
    config: EventMissionConfig,
) -> np.ndarray:
    """Encode a designated probe target so ``f(u, a, probe)`` distinguishes multi-UAV probes."""

    uav_ids = tuple(u.uav_id for u in config.uavs)
    buoy_ids = tuple(b.buoy_id for b in config.buoys)
    h = max(1.0, config.horizon_end_s)
    w = max(1.0, config.domain_width_m)
    ht = max(1.0, config.domain_height_m)
    latest_norm = (
        0.0
        if probe.latest_useful_time_s is None
        else float(np.clip(probe.latest_useful_time_s / h, -1.0, 1.5))
    )
    arr = np.asarray(
        [
            _uav_index_code(probe.observer_id, uav_ids),
            _buoy_index_code(probe.probe_buoy_id, buoy_ids),
            _uav_index_code(probe.potential_user_uav_id, uav_ids),
            (probe.service_point.x_m - config.origin_x_m) / w,
            (config.origin_y_m - probe.service_point.y_m) / ht,
            1.0 if probe.is_dedicated_probe else 0.0,
            latest_norm,
            1.0,  # active target indicator
        ],
        dtype=np.float32,
    )
    return arr
