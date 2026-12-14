"""Legal joint candidate generation, feasibility filtering, and interpretable Top-K screening.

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


def _estimate_leg_energy_j(config: EventMissionConfig, travel_s: float, work_s: float) -> float:
    hover_w = config.rotor.profile_power_w + config.rotor.induced_power_w
    # Conservative nominal power bound using public rotor specs only (no true wind)
    move_w = hover_w * 1.15
    return move_w * travel_s + (hover_w + config.sensor_power_w + config.comm_device_power_w) * work_s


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
        active_packets = tuple(
            p
            for p in view.released_packets
            if p.location is PacketLocation.AT_BUOY and p.deadline_time_s >= now - 1e-9
        )
        pkt_by_id = {p.packet_id: p for p in view.released_packets}

        # Publicly known buoys that another UAV may serve (from released orders or public demand cues)
        cue_buoys: dict[str, tuple[tuple[Point2D, ...], float]] = {}
        for p in active_packets:
            pts = cfg.buoy_service_points.get(p.source_buoy_id, ())
            if pts:
                cue_buoys[p.source_buoy_id] = (pts, p.deadline_time_s)
        for cue in view.demand_cues:
            if cue.expected_deadline_time_s >= now - 1e-9 and cue.buoy_id not in cue_buoys:
                pts = cue.candidate_service_points or cfg.buoy_service_points.get(cue.buoy_id, ())
                if pts:
                    cue_buoys[cue.buoy_id] = (pts, cue.expected_deadline_time_s)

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

        dedup_map: dict[tuple, JointCandidate] = {}
        feasible_candidates: list[JointCandidate] = []

        for combo in raw_combinations:
            if not self._joint_is_consistent(combo):
                continue
            sig = tuple(
                (
                    a.uav_id,
                    a.action_kind,
                    round(a.target_point.x_m, 2),
                    round(a.target_point.y_m, 2),
                    a.packet_id,
                    a.probe_buoy_id,
                )
                for a in combo
            )
            if sig in dedup_map:
                continue
            cand = self._score_candidate(combo, view=view, pkt_by_id=pkt_by_id)
            dedup_map[sig] = cand
            if cand.is_feasible:
                feasible_candidates.append(cand)

        if not feasible_candidates:
            # Always guarantee at least one well-defined legal hold/continue candidate
            fallback_combo = tuple(self._locked_or_hold(uav, view) for uav in view.uavs)
            fallback_cand = self._score_candidate(fallback_combo, view=view, pkt_by_id=pkt_by_id)
            feasible_candidates.append(fallback_cand)

        feasible_candidates.sort(
            key=lambda c: (-c.coarse_score, c.extra_travel_s, c.candidate_id)
        )

        # Top-K screening with optional reserved slots for probing candidates (direct_probe / dedicated_probe)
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
            # Reserve top probe candidates (ensure both dedicated and direct probes can survive when present)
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
            # Always keep one explicit "hold" candidate in Top-K when available so the policy
            # can legally wait for an incoming summary or upcoming order release.
            if k_limit >= 2 and not any(c.category == "hold" for c in chosen):
                hold_cand = next((c for c in feasible_candidates if c.category == "hold"), None)
                if hold_cand is not None:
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
                estimated_travel_s=max(0.0, uav.busy_until_s - view.time_s),
            )
        return UAVLegAssignment(
            uav_id=uav.uav_id,
            action_kind="hold",
            target_point=uav.position,
            estimated_travel_s=0.0,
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
        # Locked UAV MUST continue its committed leg without rewriting it
        if uav.busy_until_s > now + 1e-9 and uav.locked_target is not None:
            return [self._locked_or_hold(uav, view)]

        options: list[UAVLegAssignment] = []
        uav_spec = next(spec for spec in cfg.uavs if spec.uav_id == uav.uav_id)
        peer_ids = [peer.uav_id for peer in view.uavs if peer.uav_id != uav.uav_id]
        default_peer = peer_ids[0] if peer_ids else None

        # 1. Upload cached non-expired packet(s) to shore
        valid_cached = [
            pkt_by_id[pid]
            for pid in uav.cache_packet_ids
            if pid in pkt_by_id and pkt_by_id[pid].deadline_time_s >= now - 1e-9
        ]
        if valid_cached:
            up_pt = _upload_point_toward_shore(uav.position, cfg.shore_xy, cfg.shore_upload_max_range_m)
            travel_s = _dist(uav.position, up_pt) / cfg.ground_speed_mps
            work_s = sum(p.size_bits / cfg.effective_bit_rate_bps for p in valid_cached)
            if _estimate_leg_energy_j(cfg, travel_s, work_s) <= uav.battery_j:
                options.append(
                    UAVLegAssignment(
                        uav_id=uav.uav_id,
                        action_kind="upload_shore",
                        target_point=up_pt,
                        packet_id=valid_cached[0].packet_id,
                        estimated_travel_s=travel_s,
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
                    if now + travel_s + airtime_s > pkt.deadline_time_s + 1e-9:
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
                        )
                    )
                    # Direct route with en-route/co-located opportunistic probe of another buoy (if within range)
                    for other_bid, (_other_pts, other_dl) in cue_buoys.items():
                        if other_bid == pkt.source_buoy_id:
                            continue
                        buoy_spec = next(b for b in cfg.buoys if b.buoy_id == other_bid)
                        anchor_pt = Point2D(buoy_spec.anchor_x_m, buoy_spec.anchor_y_m)
                        if _dist(pt, anchor_pt) <= cfg.service_max_range_m:
                            options.append(
                                UAVLegAssignment(
                                    uav_id=uav.uav_id,
                                    action_kind="direct_with_probe",
                                    target_point=pt,
                                    target_buoy_id=pkt.source_buoy_id,
                                    packet_id=pkt.packet_id,
                                    probe_buoy_id=other_bid,
                                    potential_user_uav_id=default_peer,
                                    latest_useful_time_s=other_dl,
                                    estimated_travel_s=travel_s,
                                    extra_travel_s=max(0.0, travel_s - direct_travel),
                                )
                            )
                            break

        # 3. Dedicated probe toward another buoy's candidate service point (to inform peer / next round)
        for other_bid, (other_pts, other_dl) in cue_buoys.items():
            if not other_pts or now + cfg.sense_duration_s + cfg.pilot_duration_s >= other_dl:
                continue
            # Prefer the highest-uncertainty candidate service point for dedicated probing
            best_pt = max(
                other_pts,
                key=lambda p: self.mapper.link_residual_stats(
                    view.belief, buoy_id=other_bid, point_xy=p
                )[1],
            )
            travel_s = _dist(uav.position, best_pt) / cfg.ground_speed_mps
            probe_work_s = cfg.sense_duration_s + cfg.pilot_duration_s + cfg.control_summary_duration_s
            if now + travel_s + probe_work_s + cfg.uplink_summary_delay_s > min(other_dl, cfg.horizon_end_s):
                continue
            if _estimate_leg_energy_j(cfg, travel_s, probe_work_s) > uav.battery_j:
                continue
            # Extra travel relative to nearest active packet service point (or 0 if no own packet)
            own_ref = min(
                (
                    _dist(uav.position, pt) / cfg.ground_speed_mps
                    for pkt in active_packets
                    for pt in cfg.buoy_service_points.get(pkt.source_buoy_id, ())
                ),
                default=0.0,
            )
            options.append(
                UAVLegAssignment(
                    uav_id=uav.uav_id,
                    action_kind="dedicated_probe",
                    target_point=best_pt,
                    target_buoy_id=other_bid,
                    probe_buoy_id=other_bid,
                    potential_user_uav_id=default_peer,
                    latest_useful_time_s=other_dl,
                    estimated_travel_s=travel_s,
                    extra_travel_s=max(0.0, travel_s - own_ref),
                )
            )

        # 4. Always include hold so every valid state has a well-defined legal action
        options.append(
            UAVLegAssignment(
                uav_id=uav.uav_id,
                action_kind="hold",
                target_point=uav.position,
                estimated_travel_s=0.0,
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
        view: ShoreDecisionView,
        pkt_by_id: dict[str, DataPacket],
    ) -> JointCandidate:
        cfg = self.config
        now = view.time_s
        exp_delivery = 0.0
        extra_travel = 0.0
        min_margin = cfg.horizon_end_s - now
        unc_red = 0.0
        has_dedicated = False
        has_direct_probe = False
        has_upload = False
        has_service = False
        probe_key: str | None = None

        parts: list[str] = []
        for a in combo:
            extra_travel += a.extra_travel_s
            parts.append(
                f"{a.uav_id}:{a.action_kind}:{int(round(a.target_point.x_m))},{int(round(a.target_point.y_m))}"
                + (f":{a.packet_id}" if a.packet_id else "")
                + (f":probe={a.probe_buoy_id}" if a.probe_buoy_id else "")
            )
            if a.action_kind == "upload_shore" and a.packet_id in pkt_by_id:
                has_upload = True
                uav = next(u for u in view.uavs if u.uav_id == a.uav_id)
                for pid in uav.cache_packet_ids:
                    if pid in pkt_by_id:
                        pkt = pkt_by_id[pid]
                        arr_t = now + a.estimated_travel_s + pkt.size_bits / cfg.effective_bit_rate_bps
                        margin = pkt.deadline_time_s - arr_t
                        min_margin = min(min_margin, margin)
                        if margin >= 0.0:
                            snr_s, var_s = self.mapper.predict_shore_snr_db(
                                view.belief, point_xy=a.target_point, predict_time_s=max(now, arr_t)
                            )
                            prob = _normal_cdf((snr_s - cfg.snr_threshold_db) / math.sqrt(max(1e-6, var_s)))
                            exp_delivery += pkt.importance * pkt.size_bits * prob
            elif a.action_kind in ("service_collect", "direct_with_probe") and a.packet_id in pkt_by_id:
                has_service = True
                pkt = pkt_by_id[a.packet_id]
                arr_t = now + a.estimated_travel_s + cfg.sense_duration_s
                prob, var_db2 = _estimate_collect_prob(
                    self.mapper, view, cfg, pkt.source_buoy_id, a.target_point, arr_t
                )
                upload_pt = _upload_point_toward_shore(a.target_point, cfg.shore_xy, cfg.shore_upload_max_range_m)
                upload_t = (
                    arr_t
                    + pkt.size_bits / cfg.effective_bit_rate_bps
                    + _dist(a.target_point, upload_pt) / cfg.ground_speed_mps
                    + pkt.size_bits / cfg.effective_bit_rate_bps
                )
                margin = pkt.deadline_time_s - upload_t
                min_margin = min(min_margin, margin)
                exp_delivery += 0.65 * pkt.importance * pkt.size_bits * prob
                unc_red += var_db2 / (var_db2 + cfg.pilot_noise_db ** 2 + 1e-6)
                if a.action_kind == "direct_with_probe" and a.probe_buoy_id is not None:
                    has_direct_probe = True
                    _, p_var, _ = self.mapper.link_residual_stats(
                        view.belief, buoy_id=a.probe_buoy_id, point_xy=a.target_point
                    )
                    unc_red += p_var / (p_var + cfg.pilot_noise_db ** 2 + 1e-6)
                    probe_key = f"d{view.decision_index}:{a.uav_id}:{a.probe_buoy_id}"
            elif a.action_kind == "dedicated_probe" and a.probe_buoy_id is not None:
                has_dedicated = True
                _, p_var, _ = self.mapper.link_residual_stats(
                    view.belief, buoy_id=a.probe_buoy_id, point_xy=a.target_point
                )
                unc_red += p_var / (p_var + cfg.pilot_noise_db ** 2 + 1e-6)
                if a.latest_useful_time_s is not None:
                    min_margin = min(
                        min_margin,
                        a.latest_useful_time_s - (now + a.estimated_travel_s + cfg.sense_duration_s + cfg.pilot_duration_s),
                    )
                probe_key = f"d{view.decision_index}:{a.uav_id}:{a.probe_buoy_id}"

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

        # Interpretable coarse score combining expected delivery, uncertainty reduction, deadline margin, and extra travel
        coarse_score = (
            exp_delivery
            + 12.0 * unc_red
            + 0.05 * max(-60.0, min(60.0, min_margin))
            - 0.35 * extra_travel
        )
        cid = "|".join(parts)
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
            probe_message_key=probe_key,
            is_feasible=True,
        )
