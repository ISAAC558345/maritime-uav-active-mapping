"""Legal joint candidate generation, canonical deduplication, and interpretable Top-K screening.

Strictly consumes only ``ShoreDecisionView``, public ``EventMissionConfig``, and
``SpatiotemporalBeliefMap``. Never accesses hidden wind/buoy/link truth,
unreleased future work orders, or simulator seeds.
"""

from __future__ import annotations

import itertools
import math
import time

from maritime_uav.core.types import (
    CandidateScreeningStats,
    DataPacket,
    JointCandidate,
    PacketLocation,
    Point2D,
    ProbeSpec,
    ShoreDecisionView,
    UAVLegAssignment,
    UAVTelemetry,
)
from maritime_uav.env.config import EventMissionConfig
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)


def _upload_point_toward_shore(pos: Point2D, shore: Point2D, max_range_m: float) -> Point2D:
    d = _dist(pos, shore)
    if d <= max_range_m - 1e-6:
        return pos
    target_r = max(10.0, 0.85 * max_range_m)
    ratio = (d - target_r) / d
    return Point2D(
        x_m=pos.x_m + ratio * (shore.x_m - pos.x_m),
        y_m=pos.y_m + ratio * (shore.y_m - pos.y_m),
    )


def _canonical_point_key(pt: Point2D) -> str:
    """Sub-millimetre canonical coordinate key used identically for dedup, IDs, and lookup."""

    return f"{pt.x_m:.3f},{pt.y_m:.3f}"


def canonical_assignment_key(assign: UAVLegAssignment) -> str:
    """Single canonical string key for one UAV assignment (preserves sub-metre precision)."""

    parts = [
        assign.uav_id,
        assign.action_kind,
        _canonical_point_key(assign.target_point),
    ]
    if assign.target_buoy_id is not None:
        parts.append(f"b={assign.target_buoy_id}")
    if assign.packet_id is not None:
        parts.append(f"p={assign.packet_id}")
    if assign.upload_packet_ids:
        parts.append(f"up={','.join(assign.upload_packet_ids)}")
    if assign.probe_buoy_id is not None:
        parts.append(f"pr={assign.probe_buoy_id}")
    if assign.potential_user_uav_id is not None:
        parts.append(f"u={assign.potential_user_uav_id}")
    return ":".join(parts)


def canonical_candidate_id(combo: tuple[UAVLegAssignment, ...]) -> str:
    """Canonical unique ID for a joint candidate (guaranteed 1-to-1 with deduplication key)."""

    return "|".join(canonical_assignment_key(a) for a in combo)


def _estimate_collect_prob(
    mapper: SpatiotemporalBeliefMap,
    view: ShoreDecisionView,
    config: EventMissionConfig,
    buoy_id: str,
    point: Point2D,
    arrival_time_s: float,
) -> tuple[float, float]:
    """Return ``(estimated_success_prob, prior_link_var_db2)`` from public belief only."""

    snr_mean, var_db2 = mapper.predict_link_snr_db(
        view.belief,
        buoy_id=buoy_id,
        point_xy=point,
        predict_time_s=max(float(view.belief.time_s or 0.0), arrival_time_s),
    )
    sigma = math.sqrt(max(1e-6, var_db2))
    prob = _normal_cdf((snr_mean - config.snr_threshold_db) / sigma)
    return (prob, var_db2)


def _estimate_leg_energy_j(
    config: EventMissionConfig,
    travel_s: float,
    work_s: float,
    rf_tx_s: float = 0.0,
) -> float:
    hover_w = config.rotor.profile_power_w + config.rotor.induced_power_w
    move_w = hover_w * 1.15
    return (
        move_w * travel_s
        + (hover_w + config.sensor_power_w + config.comm_device_power_w) * work_s
        + config.uav_rf_power_w * rf_tx_s
    )


def _latest_useful_reassignment_time(
    *,
    config: EventMissionConfig,
    peer_uav: UAVTelemetry | None,
    buoy_deadline_s: float,
    service_point: Point2D,
) -> float:
    """Compute latest time a summary can still inform peer reassignment before lock/upload.

    Accounts for downlink command delay, peer lock/travel, sensing, collection,
    and shore upload instead of blindly returning the raw packet deadline.
    """

    upload_pt = _upload_point_toward_shore(service_point, config.shore_xy, config.shore_upload_max_range_m)
    upload_travel_s = _dist(service_point, upload_pt) / config.ground_speed_mps
    min_peer_travel_s = (
        0.0
        if peer_uav is None
        else _dist(peer_uav.position, service_point) / config.ground_speed_mps
    )
    nominal_pkt_s = 100.0 / config.effective_bit_rate_bps
    service_tail_s = (
        min_peer_travel_s
        + config.sense_duration_s
        + nominal_pkt_s
        + upload_travel_s
        + nominal_pkt_s
        + config.downlink_command_delay_s
    )
    return min(buoy_deadline_s, buoy_deadline_s - service_tail_s)


class JointCandidateGenerator:
    """Deterministic generator and Top-K screener of legal centralized joint plans."""

    def __init__(self, config: EventMissionConfig, mapper: SpatiotemporalBeliefMap) -> None:
        self.config = config
        self.mapper = mapper

    def generate(
        self,
        view: ShoreDecisionView,
    ) -> tuple[tuple[JointCandidate, ...], CandidateScreeningStats]:
        t0 = time.perf_counter()
        now = view.time_s
        cfg = self.config

        # Packets already claimed by a currently locked UAV cannot be double-collected
        locked_claimed_packets: set[str] = {
            uav.locked_packet_id
            for uav in view.uavs
            if uav.busy_until_s > now + 1e-9
            and uav.locked_action_kind in ("service_collect", "direct_with_probe")
            and uav.locked_packet_id is not None
        }

        active_packets = tuple(
            p
            for p in view.released_packets
            if p.location is PacketLocation.AT_BUOY
            and p.deadline_time_s >= now - 1e-9
            and p.packet_id not in locked_claimed_packets
        )
        pkt_by_id = {p.packet_id: p for p in view.released_packets}

        # Publicly known buoys that another UAV may serve (released orders + public cues only)
        cue_buoys: dict[str, tuple[tuple[Point2D, ...], float]] = {}
        for p in active_packets:
            pts = cfg.buoy_service_points.get(p.source_buoy_id, ())
            if pts:
                prev_dl = cue_buoys[p.source_buoy_id][1] if p.source_buoy_id in cue_buoys else 0.0
                cue_buoys[p.source_buoy_id] = (pts, max(prev_dl, p.deadline_time_s))
        for cue in view.demand_cues:
            if cue.expected_deadline_time_s >= now - 1e-9:
                pts = cue.candidate_service_points or cfg.buoy_service_points.get(cue.buoy_id, ())
                if pts:
                    if cue.buoy_id not in cue_buoys:
                        cue_buoys[cue.buoy_id] = (pts, cue.expected_deadline_time_s)
                    else:
                        cue_buoys[cue.buoy_id] = (
                            cue_buoys[cue.buoy_id][0],
                            max(cue_buoys[cue.buoy_id][1], cue.expected_deadline_time_s),
                        )

        per_uav_options: list[list[UAVLegAssignment]] = []
        for uav in view.uavs:
            options = self._options_for_uav(
                uav,
                view=view,
                active_packets=active_packets,
                pkt_by_id=pkt_by_id,
                cue_buoys=cue_buoys,
            )
            per_uav_options.append(options)

        raw_combinations = list(itertools.product(*per_uav_options))
        raw_count = len(raw_combinations)

        # Deduplicate strictly by canonical_candidate_id so ID uniqueness is guaranteed 1-to-1
        dedup_map: dict[str, JointCandidate] = {}
        feasible_candidates: list[JointCandidate] = []

        for combo in raw_combinations:
            if not self._joint_is_consistent(combo):
                continue
            cid = canonical_candidate_id(combo)
            if cid in dedup_map:
                continue
            cand = self._score_candidate(combo, cid=cid, view=view, pkt_by_id=pkt_by_id)
            dedup_map[cid] = cand
            if cand.is_feasible:
                feasible_candidates.append(cand)

        if not feasible_candidates:
            fallback_combo = tuple(self._locked_or_hold(uav, view) for uav in view.uavs)
            cid = canonical_candidate_id(fallback_combo)
            fallback_cand = self._score_candidate(fallback_combo, cid=cid, view=view, pkt_by_id=pkt_by_id)
            feasible_candidates.append(fallback_cand)

        feasible_candidates.sort(
            key=lambda c: (-c.coarse_score, c.extra_travel_s, c.candidate_id)
        )

        # Top-K screening with optional reserved probe slots and explicit safe hold
        k_limit = cfg.max_candidates
        reserved = min(cfg.reserved_probe_slots, k_limit)
        if len(feasible_candidates) <= k_limit:
            kept = tuple(feasible_candidates)
        else:
            probe_pool = [
                c for c in feasible_candidates if c.category in ("dedicated_probe", "direct_probe")
            ]
            chosen: list[JointCandidate] = []
            chosen_ids: set[str] = set()
            ded_probes = [c for c in probe_pool if c.category == "dedicated_probe"]
            dir_probes = [c for c in probe_pool if c.category == "direct_probe"]
            interleaved_probes: list[JointCandidate] = []
            for dp, rp in itertools.zip_longest(dir_probes, ded_probes):
                if dp is not None:
                    interleaved_probes.append(dp)
                if rp is not None:
                    interleaved_probes.append(rp)
            for cand in interleaved_probes[:reserved]:
                chosen.append(cand)
                chosen_ids.add(cand.candidate_id)
            for cand in feasible_candidates:
                if len(chosen) >= k_limit:
                    break
                if cand.candidate_id not in chosen_ids:
                    chosen.append(cand)
                    chosen_ids.add(cand.candidate_id)
            if k_limit >= 2 and not any(c.category == "hold" for c in chosen):
                hold_cand = next((c for c in feasible_candidates if c.category == "hold"), None)
                if hold_cand is not None:
                    # Replace last non-reserved entry
                    chosen[-1] = hold_cand
            chosen.sort(key=lambda c: (-c.coarse_score, c.extra_travel_s, c.candidate_id))
            kept = tuple(chosen)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = CandidateScreeningStats(
            raw_count=raw_count,
            dedup_count=len(dedup_map),
            feasible_count=len(feasible_candidates),
            kept_count=len(kept),
            screening_time_ms=elapsed_ms,
        )
        return (kept, stats)

    def _locked_or_hold(self, uav: UAVTelemetry, view: ShoreDecisionView) -> UAVLegAssignment:
        if uav.busy_until_s > view.time_s + 1e-9 and uav.locked_target is not None:
            return UAVLegAssignment(
                uav_id=uav.uav_id,
                action_kind="locked_continue",
                target_point=uav.locked_target,
                packet_id=uav.locked_packet_id,
                estimated_travel_s=max(0.0, uav.busy_until_s - view.time_s),
                estimated_arrival_s=uav.busy_until_s,
            )
        return UAVLegAssignment(
            uav_id=uav.uav_id,
            action_kind="hold",
            target_point=uav.position,
            estimated_travel_s=0.0,
            estimated_arrival_s=min(view.horizon_end_s, view.time_s + self.config.hold_step_s),
        )

    def _options_for_uav(
        self,
        uav: UAVTelemetry,
        *,
        view: ShoreDecisionView,
        active_packets: tuple[DataPacket, ...],
        pkt_by_id: dict[str, DataPacket],
        cue_buoys: dict[str, tuple[tuple[Point2D, ...], float]],
    ) -> list[UAVLegAssignment]:
        cfg = self.config
        now = view.time_s
        depart_s = now + cfg.command_lead_time_s
        # Locked UAV MUST continue its committed leg without rewriting it
        if uav.busy_until_s > now + 1e-9 and uav.locked_target is not None:
            return [self._locked_or_hold(uav, view)]

        options: list[UAVLegAssignment] = []
        uav_spec = next(spec for spec in cfg.uavs if spec.uav_id == uav.uav_id)
        peer_uavs = [peer for peer in view.uavs if peer.uav_id != uav.uav_id]
        default_peer = peer_uavs[0] if peer_uavs else None
        default_peer_id = None if default_peer is None else default_peer.uav_id

        # 1. Upload cached non-expired packet(s) to shore (accounts for serial per-packet airtime)
        valid_cached = [
            pkt_by_id[pid]
            for pid in uav.cache_packet_ids
            if pid in pkt_by_id and pkt_by_id[pid].deadline_time_s >= depart_s - 1e-9
        ]
        if valid_cached:
            up_pt = _upload_point_toward_shore(uav.position, cfg.shore_xy, cfg.shore_upload_max_range_m)
            travel_s = _dist(uav.position, up_pt) / cfg.ground_speed_mps
            # Order cached packets by ascending deadline so urgent packets finish first
            ordered_upload = sorted(valid_cached, key=lambda p: (p.deadline_time_s, p.packet_id))
            # Keep only packets that can finish before their deadline (serial cursor)
            cursor_s = depart_s + travel_s
            viable_upload_ids: list[str] = []
            total_tx_s = 0.0
            for pkt in ordered_upload:
                tx_s = pkt.size_bits / cfg.effective_bit_rate_bps
                if cursor_s + tx_s <= min(pkt.deadline_time_s, cfg.horizon_end_s) + 1e-9:
                    viable_upload_ids.append(pkt.packet_id)
                    cursor_s += tx_s
                    total_tx_s += tx_s
            if not viable_upload_ids:
                # Still allow attempting first cached packet if within horizon
                first_pkt = ordered_upload[0]
                tx_s = first_pkt.size_bits / cfg.effective_bit_rate_bps
                if depart_s + travel_s + tx_s <= cfg.horizon_end_s + 1e-9:
                    viable_upload_ids = [first_pkt.packet_id]
                    cursor_s = depart_s + travel_s + tx_s
                    total_tx_s = tx_s
            if viable_upload_ids and _estimate_leg_energy_j(cfg, travel_s, total_tx_s, rf_tx_s=total_tx_s) <= uav.battery_j:
                options.append(
                    UAVLegAssignment(
                        uav_id=uav.uav_id,
                        action_kind="upload_shore",
                        target_point=up_pt,
                        packet_id=viable_upload_ids[0],
                        upload_packet_ids=tuple(viable_upload_ids),
                        estimated_travel_s=travel_s,
                        estimated_arrival_s=cursor_s,
                    )
                )

        # 2. Direct service / direct-with-probe for released packets at buoys
        if len(uav.cache_packet_ids) < uav_spec.cache_capacity_packets:
            for pkt in active_packets:
                pts = cfg.buoy_service_points.get(pkt.source_buoy_id, ())
                if not pts:
                    continue
                direct_travel = min(_dist(uav.position, p) / cfg.ground_speed_mps for p in pts)
                for pt in pts:
                    travel_s = _dist(uav.position, pt) / cfg.ground_speed_mps
                    airtime_s = cfg.sense_duration_s + pkt.size_bits / cfg.effective_bit_rate_bps
                    finish_collect_s = depart_s + travel_s + airtime_s
                    if finish_collect_s > min(pkt.deadline_time_s, cfg.horizon_end_s) + 1e-9:
                        continue
                    if _estimate_leg_energy_j(cfg, travel_s, airtime_s) > uav.battery_j:
                        continue
                    # Plain service_collect
                    options.append(
                        UAVLegAssignment(
                            uav_id=uav.uav_id,
                            action_kind="service_collect",
                            target_point=pt,
                            target_buoy_id=pkt.source_buoy_id,
                            packet_id=pkt.packet_id,
                            estimated_travel_s=travel_s,
                            extra_travel_s=max(0.0, travel_s - direct_travel),
                            estimated_arrival_s=finish_collect_s,
                        )
                    )
                    # Direct route with en-route/co-located opportunistic probe of another buoy
                    probe_extra_s = cfg.pilot_duration_s + cfg.control_summary_duration_s
                    if _estimate_leg_energy_j(cfg, travel_s, airtime_s + probe_extra_s) > uav.battery_j:
                        continue
                    for other_bid, (_other_pts, other_dl) in sorted(cue_buoys.items()):
                        if other_bid == pkt.source_buoy_id:
                            continue
                        buoy_spec = next(b for b in cfg.buoys if b.buoy_id == other_bid)
                        anchor_pt = Point2D(buoy_spec.anchor_x_m, buoy_spec.anchor_y_m)
                        if _dist(pt, anchor_pt) <= cfg.service_max_range_m:
                            latest_useful = _latest_useful_reassignment_time(
                                config=cfg,
                                peer_uav=default_peer,
                                buoy_deadline_s=other_dl,
                                service_point=pt,
                            )
                            pid_str = (
                                f"probe:d{view.decision_index}:{uav.uav_id}:dir:{other_bid}:{_canonical_point_key(pt)}"
                            )
                            options.append(
                                UAVLegAssignment(
                                    uav_id=uav.uav_id,
                                    action_kind="direct_with_probe",
                                    target_point=pt,
                                    target_buoy_id=pkt.source_buoy_id,
                                    packet_id=pkt.packet_id,
                                    probe_buoy_id=other_bid,
                                    potential_user_uav_id=default_peer_id,
                                    latest_useful_time_s=latest_useful,
                                    estimated_travel_s=travel_s,
                                    extra_travel_s=max(0.0, travel_s - direct_travel),
                                    estimated_arrival_s=finish_collect_s + probe_extra_s,
                                    probe_id=pid_str,
                                )
                            )
                            break

        # 3. Dedicated probe toward another buoy's highest-uncertainty candidate service point
        for other_bid, (other_pts, other_dl) in sorted(cue_buoys.items()):
            if not other_pts or depart_s + cfg.sense_duration_s + cfg.pilot_duration_s >= other_dl:
                continue
            best_pt = max(
                other_pts,
                key=lambda p: self.mapper.link_residual_stats(
                    view.belief, buoy_id=other_bid, point_xy=p
                )[1],
            )
            travel_s = _dist(uav.position, best_pt) / cfg.ground_speed_mps
            probe_work_s = cfg.sense_duration_s + cfg.pilot_duration_s + cfg.control_summary_duration_s
            summary_arr_s = depart_s + travel_s + probe_work_s + cfg.uplink_summary_delay_s
            if summary_arr_s > min(other_dl, cfg.horizon_end_s):
                continue
            if _estimate_leg_energy_j(cfg, travel_s, probe_work_s) > uav.battery_j:
                continue
            own_ref = min(
                (
                    _dist(uav.position, pt) / cfg.ground_speed_mps
                    for pkt in active_packets
                    for pt in cfg.buoy_service_points.get(pkt.source_buoy_id, ())
                ),
                default=0.0,
            )
            latest_useful = _latest_useful_reassignment_time(
                config=cfg,
                peer_uav=default_peer,
                buoy_deadline_s=other_dl,
                service_point=best_pt,
            )
            pid_str = f"probe:d{view.decision_index}:{uav.uav_id}:ded:{other_bid}:{_canonical_point_key(best_pt)}"
            options.append(
                UAVLegAssignment(
                    uav_id=uav.uav_id,
                    action_kind="dedicated_probe",
                    target_point=best_pt,
                    target_buoy_id=other_bid,
                    probe_buoy_id=other_bid,
                    potential_user_uav_id=default_peer_id,
                    latest_useful_time_s=latest_useful,
                    estimated_travel_s=travel_s,
                    extra_travel_s=max(0.0, travel_s - own_ref),
                    estimated_arrival_s=depart_s + travel_s + probe_work_s,
                    probe_id=pid_str,
                )
            )

        # 4. Always include hold so every valid state has a well-defined legal action
        options.append(
            UAVLegAssignment(
                uav_id=uav.uav_id,
                action_kind="hold",
                target_point=uav.position,
                estimated_travel_s=0.0,
                estimated_arrival_s=min(cfg.horizon_end_s, depart_s + cfg.hold_step_s),
            )
        )
        return options

    def _joint_is_consistent(self, combo: tuple[UAVLegAssignment, ...]) -> bool:
        claimed_collect_packets: set[str] = set()
        for a in combo:
            if a.action_kind in ("service_collect", "direct_with_probe") and a.packet_id is not None:
                if a.packet_id in claimed_collect_packets:
                    return False
                claimed_collect_packets.add(a.packet_id)
        return True

    def _score_candidate(
        self,
        combo: tuple[UAVLegAssignment, ...],
        *,
        cid: str,
        view: ShoreDecisionView,
        pkt_by_id: dict[str, DataPacket],
    ) -> JointCandidate:
        cfg = self.config
        now = view.time_s
        depart_s = now + cfg.command_lead_time_s
        exp_delivery = 0.0
        extra_travel = 0.0
        min_margin = cfg.horizon_end_s - now
        unc_red = 0.0
        has_dedicated = False
        has_direct_probe = False
        has_upload = False
        has_service = False
        probe_specs: list[ProbeSpec] = []

        for a in combo:
            extra_travel += a.extra_travel_s
            if a.action_kind == "upload_shore":
                has_upload = True
                upload_ids = a.upload_packet_ids or ((a.packet_id,) if a.packet_id else ())
                cursor_s = depart_s + a.estimated_travel_s
                for pid in upload_ids:
                    if pid not in pkt_by_id:
                        continue
                    pkt = pkt_by_id[pid]
                    tx_s = pkt.size_bits / cfg.effective_bit_rate_bps
                    arr_t = cursor_s + tx_s
                    cursor_s = arr_t
                    margin = pkt.deadline_time_s - arr_t
                    min_margin = min(min_margin, margin)
                    if margin >= -1e-9:
                        snr_s, var_s = self.mapper.predict_shore_snr_db(
                            view.belief, point_xy=a.target_point, predict_time_s=max(now, arr_t)
                        )
                        prob = _normal_cdf((snr_s - cfg.snr_threshold_db) / math.sqrt(max(1e-6, var_s)))
                        exp_delivery += pkt.importance * pkt.size_bits * prob
            elif a.action_kind in ("service_collect", "direct_with_probe") and a.packet_id in pkt_by_id:
                has_service = True
                pkt = pkt_by_id[a.packet_id]
                arr_t = depart_s + a.estimated_travel_s + cfg.sense_duration_s
                prob, var_db2 = _estimate_collect_prob(
                    self.mapper, view, cfg, pkt.source_buoy_id, a.target_point, arr_t
                )
                upload_pt = _upload_point_toward_shore(a.target_point, cfg.shore_xy, cfg.shore_upload_max_range_m)
                pkt_tx_s = pkt.size_bits / cfg.effective_bit_rate_bps
                extra_probe_s = (
                    cfg.pilot_duration_s + cfg.control_summary_duration_s
                    if a.action_kind == "direct_with_probe"
                    else 0.0
                )
                upload_t = (
                    arr_t
                    + pkt_tx_s
                    + extra_probe_s
                    + _dist(a.target_point, upload_pt) / cfg.ground_speed_mps
                    + pkt_tx_s
                )
                margin = pkt.deadline_time_s - upload_t
                min_margin = min(min_margin, margin)
                exp_delivery += 0.65 * pkt.importance * pkt.size_bits * prob
                unc_red += var_db2 / (var_db2 + cfg.pilot_noise_db ** 2 + 1e-6)
                if a.action_kind == "direct_with_probe" and a.probe_buoy_id is not None and a.probe_id is not None:
                    has_direct_probe = True
                    _, p_var, _ = self.mapper.link_residual_stats(
                        view.belief, buoy_id=a.probe_buoy_id, point_xy=a.target_point
                    )
                    unc_red += p_var / (p_var + cfg.pilot_noise_db ** 2 + 1e-6)
                    probe_specs.append(
                        ProbeSpec(
                            probe_id=a.probe_id,
                            origin_decision_index=view.decision_index,
                            observer_id=a.uav_id,
                            probe_buoy_id=a.probe_buoy_id,
                            service_point=a.target_point,
                            potential_user_uav_id=a.potential_user_uav_id,
                            latest_useful_time_s=a.latest_useful_time_s,
                            is_dedicated_probe=False,
                        )
                    )
            elif a.action_kind == "dedicated_probe" and a.probe_buoy_id is not None and a.probe_id is not None:
                has_dedicated = True
                _, p_var, _ = self.mapper.link_residual_stats(
                    view.belief, buoy_id=a.probe_buoy_id, point_xy=a.target_point
                )
                unc_red += p_var / (p_var + cfg.pilot_noise_db ** 2 + 1e-6)
                if a.latest_useful_time_s is not None:
                    summary_arr = (
                        depart_s
                        + a.estimated_travel_s
                        + cfg.sense_duration_s
                        + cfg.pilot_duration_s
                        + cfg.control_summary_duration_s
                        + cfg.uplink_summary_delay_s
                    )
                    min_margin = min(min_margin, a.latest_useful_time_s - summary_arr)
                probe_specs.append(
                    ProbeSpec(
                        probe_id=a.probe_id,
                        origin_decision_index=view.decision_index,
                        observer_id=a.uav_id,
                        probe_buoy_id=a.probe_buoy_id,
                        service_point=a.target_point,
                        potential_user_uav_id=a.potential_user_uav_id,
                        latest_useful_time_s=a.latest_useful_time_s,
                        is_dedicated_probe=True,
                    )
                )

        if has_dedicated:
            category = "dedicated_probe"
        elif has_direct_probe:
            category = "direct_probe"
        elif has_upload:
            category = "upload"
        elif has_service:
            category = "service"
        else:
            category = "hold"

        coarse_score = (
            exp_delivery
            + 12.0 * unc_red
            + 0.05 * max(-60.0, min(60.0, min_margin))
            - 0.35 * extra_travel
        )
        # Preserve multi-probe traceability: probe_specs holds ALL probes in deterministic order
        probe_specs_tuple = tuple(probe_specs)
        probe_key = ";".join(ps.probe_id for ps in probe_specs_tuple) if probe_specs_tuple else None

        return JointCandidate(
            candidate_id=cid,
            label=category,
            category=category,
            assignments=combo,
            estimated_expected_delivery=float(exp_delivery),
            extra_travel_s=float(extra_travel),
            min_deadline_margin_s=float(min_margin),
            uncertainty_reduction=float(unc_red),
            coarse_score=float(coarse_score),
            probe_specs=probe_specs_tuple,
            probe_message_key=probe_key,
            is_feasible=True,
        )
