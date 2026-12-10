"""E07-v1: Four-arm layer ablation (both_masked, radar_only, pilot_only, both_visible).

Separates the contributions of UAV-0's step-0 target radar (10 s) and step-0
target uplink pilot (12 s) to the 16 s shore service-cell selection (P vs Q)
and subsequent on-time weighted delivery:

- ``both_masked``: reused from frozen E06 ``masked`` arm (commit ``7c7729f``).
- ``radar_only``: newly executed with ``mask_target_radar=False, mask_target_uplink_pilot=True``.
- ``pilot_only``: newly executed with ``mask_target_radar=True, mask_target_uplink_pilot=False``.
- ``both_visible``: reused from frozen E06 ``visible`` arm (commit ``7c7729f``).

All four arms share identical exogenous worlds (seeds 100..599), fixed routes
(``detour`` and ``direct``), two deadlines (``deadline_5`` primary, ``deadline_7``
control), step-0 physical execution/costs, and live collection-phase same-frame
radar beam alignment.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from maritime_uav.core.types import (
    MapLayerKind,
    Observation,
    ObservationBatch,
    ObservationSource,
    format_buoy_subject,
)
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.experiments.e01_cross_uav_reuse import (
    _environment_metadata,
    _git_head_sha,
    _git_is_dirty,
    _repo_relative_path,
)
from maritime_uav.experiments.e05_detour_delivery import (
    DeadlineCondition,
    E05Config,
    GroupRunRecord,
    _compare_nested,
    _coord_label,
    _fmt_num,
    _fmt_pct,
    _max_world_snapshot_diff,
    deserialize_public_observation,
    load_e05_config,
    load_git_file_text,
    read_e05_selection_observations_jsonl,
    run_e05_group,
    select_service_cell_public,
)
from maritime_uav.experiments.e06_selection_ablation import (
    E06Config,
    RouteCondition,
    _summarize_alignment_traces,
    load_e06_config,
    mask_step0_target_observations,
    verify_e06_masked_offline_replay,
    verify_e06_visible_csv_against_e05_baseline,
)
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior

E07_ALL_ARMS: tuple[str, ...] = ("both_masked", "radar_only", "pilot_only", "both_visible")
E07_NEW_ARMS: tuple[str, ...] = ("radar_only", "pilot_only")
E06_BASELINE_COMMIT = "7c7729f8046aae5d79d865a8c5de7946fbf46ae4"
E05_V1_1_BASELINE_COMMIT = "a1ea2ad42ac08f28508cb45a4d182e0de382d8fe"


@dataclass(frozen=True, slots=True)
class E07Config:
    """Validated E07 configuration wrapping E05-v1.1 and E06 configs."""

    task_version: str
    experiment_id: str
    description: str
    config_relpath: str
    config_sha256: str
    e05_config: E05Config
    e06_config: E06Config
    e05_baseline_commit: str
    e06_baseline_commit: str
    e05_paired_csv_relpath: str
    e05_observations_jsonl_relpath: str
    e06_paired_csv_relpath: str
    float_tolerance: float
    primary_deadline_id: str
    primary_route_id: str
    routes: tuple[RouteCondition, ...]
    natural_missing_pilot_seeds_detour: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FrozenArmSnapshot:
    """One arm (both_masked or both_visible) extracted from verified frozen E06 paired.csv."""

    arm_id: str
    masked_obs_ids: str
    selector_used_obs_ids: str
    residual_mean_P_db: float
    residual_mean_Q_db: float
    score_P_db: float
    score_Q_db: float
    chosen_label: str
    chosen_cell: str
    probe_baseline_at_pilot_db: float | None
    pilot_innovation_db: float | None
    target_collected: bool
    target_collect_step: int | None
    target_collect_snr_db: float | None
    target_align_radars: str
    target_align_local_radar_used: bool
    target_delivered_on_time: bool
    target_delivery_step: int | None
    target_delivery_complete_time_s: float | None
    target_final_location: str
    target_expired: bool
    J_target: float
    other_collected: bool
    other_delivered_on_time: bool
    other_delivery_step: int | None
    other_delivery_complete_time_s: float | None
    other_final_location: str
    other_expired: bool
    other_align_radars: str
    other_align_local_radar_used: bool
    J_other: float
    J_team: float
    team_propulsion_j: float
    team_sensor_j: float
    team_comm_device_j: float
    team_rf_j: float
    team_buoy_tx_j: float
    team_total_energy_j: float
    team_active_energy_j: float
    team_waiting_energy_j: float


@dataclass(frozen=True, slots=True)
class E07PairedCase:
    """One four-arm E07 row for ``(deadline_id, route_id, seed)``."""

    case_id: str
    deadline_id: str
    route_id: str
    seed: int
    uav0_deadline_step: int
    uav1_deadline_step: int
    e05_selection_record_key: str
    probe_cell: str
    step0_pilot_attempt_result: str
    step0_pilot_obs_received: bool
    step0_target_radar_obs_received: bool
    step0_pre_selection_total_energy_j: float
    pre_selection_all_arms_identical: bool
    pre_selection_energy_max_diff_j: float
    # both_masked (frozen E06 masked)
    both_masked_selector_used_obs_ids: str
    both_masked_residual_mean_P_db: float
    both_masked_residual_mean_Q_db: float
    both_masked_score_P_db: float
    both_masked_score_Q_db: float
    both_masked_chosen_label: str
    both_masked_chosen_cell: str
    both_masked_target_collected: bool
    both_masked_target_collect_snr_db: float | None
    both_masked_target_align_radars: str
    both_masked_target_delivered_on_time: bool
    both_masked_target_delivery_step: int | None
    both_masked_target_delivery_complete_time_s: float | None
    both_masked_J_target: float
    both_masked_other_delivered_on_time: bool
    both_masked_other_delivery_complete_time_s: float | None
    both_masked_J_other: float
    both_masked_J_team: float
    both_masked_team_propulsion_j: float
    both_masked_team_sensor_j: float
    both_masked_team_comm_device_j: float
    both_masked_team_rf_j: float
    both_masked_team_buoy_tx_j: float
    both_masked_team_total_energy_j: float
    both_masked_team_active_energy_j: float
    both_masked_team_waiting_energy_j: float
    # radar_only (new E07 rollout)
    radar_only_masked_obs_ids: str
    radar_only_selector_used_obs_ids: str
    radar_only_probe_baseline_at_pilot_db: float | None
    radar_only_pilot_innovation_db: float | None
    radar_only_residual_mean_P_db: float
    radar_only_residual_mean_Q_db: float
    radar_only_score_P_db: float
    radar_only_score_Q_db: float
    radar_only_chosen_label: str
    radar_only_chosen_cell: str
    radar_only_target_collected: bool
    radar_only_target_collect_snr_db: float | None
    radar_only_target_align_radars: str
    radar_only_target_align_local_radar_used: bool
    radar_only_target_delivered_on_time: bool
    radar_only_target_delivery_step: int | None
    radar_only_target_delivery_complete_time_s: float | None
    radar_only_J_target: float
    radar_only_other_delivered_on_time: bool
    radar_only_other_delivery_complete_time_s: float | None
    radar_only_other_align_radars: str
    radar_only_other_align_local_radar_used: bool
    radar_only_J_other: float
    radar_only_J_team: float
    radar_only_team_propulsion_j: float
    radar_only_team_sensor_j: float
    radar_only_team_comm_device_j: float
    radar_only_team_rf_j: float
    radar_only_team_buoy_tx_j: float
    radar_only_team_total_energy_j: float
    radar_only_team_active_energy_j: float
    radar_only_team_waiting_energy_j: float
    # pilot_only (new E07 rollout)
    pilot_only_masked_obs_ids: str
    pilot_only_selector_used_obs_ids: str
    pilot_only_probe_baseline_at_pilot_db: float | None
    pilot_only_pilot_innovation_db: float | None
    pilot_only_residual_mean_P_db: float
    pilot_only_residual_mean_Q_db: float
    pilot_only_score_P_db: float
    pilot_only_score_Q_db: float
    pilot_only_chosen_label: str
    pilot_only_chosen_cell: str
    pilot_only_target_collected: bool
    pilot_only_target_collect_snr_db: float | None
    pilot_only_target_align_radars: str
    pilot_only_target_align_local_radar_used: bool
    pilot_only_target_delivered_on_time: bool
    pilot_only_target_delivery_step: int | None
    pilot_only_target_delivery_complete_time_s: float | None
    pilot_only_J_target: float
    pilot_only_other_delivered_on_time: bool
    pilot_only_other_delivery_complete_time_s: float | None
    pilot_only_other_align_radars: str
    pilot_only_other_align_local_radar_used: bool
    pilot_only_J_other: float
    pilot_only_J_team: float
    pilot_only_team_propulsion_j: float
    pilot_only_team_sensor_j: float
    pilot_only_team_comm_device_j: float
    pilot_only_team_rf_j: float
    pilot_only_team_buoy_tx_j: float
    pilot_only_team_total_energy_j: float
    pilot_only_team_active_energy_j: float
    pilot_only_team_waiting_energy_j: float
    # both_visible (frozen E06 visible)
    both_visible_selector_used_obs_ids: str
    both_visible_probe_baseline_at_pilot_db: float | None
    both_visible_pilot_innovation_db: float | None
    both_visible_residual_mean_P_db: float
    both_visible_residual_mean_Q_db: float
    both_visible_score_P_db: float
    both_visible_score_Q_db: float
    both_visible_chosen_label: str
    both_visible_chosen_cell: str
    both_visible_target_collected: bool
    both_visible_target_collect_snr_db: float | None
    both_visible_target_align_radars: str
    both_visible_target_delivered_on_time: bool
    both_visible_target_delivery_step: int | None
    both_visible_target_delivery_complete_time_s: float | None
    both_visible_J_target: float
    both_visible_other_delivered_on_time: bool
    both_visible_other_delivery_complete_time_s: float | None
    both_visible_J_other: float
    both_visible_J_team: float
    both_visible_team_propulsion_j: float
    both_visible_team_sensor_j: float
    both_visible_team_comm_device_j: float
    both_visible_team_rf_j: float
    both_visible_team_buoy_tx_j: float
    both_visible_team_total_energy_j: float
    both_visible_team_active_energy_j: float
    both_visible_team_waiting_energy_j: float
    # Key contrasts & audits
    probe_baseline_shift_vis_minus_pilot_db: float | None
    delta_J_team_pilot_minus_masked: float
    delta_J_team_vis_minus_pilot: float
    delta_J_team_radar_minus_masked: float
    delta_J_team_vis_minus_radar: float
    interaction_J_team: float
    selection_changed_pilot_vs_masked: bool
    selection_changed_vis_vs_pilot: bool
    selection_changed_radar_vs_masked: bool
    selection_changed_vis_vs_radar: bool
    same_selection_pairs_all_exact: bool
    same_selection_pairs_max_diff: float
    exogenous_world_max_diff_new_arms: float
    status: str
    failure_reason: str

    def to_csv_row(self) -> dict[str, str]:
        def fmt(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, float):
                return f"{value:.12f}"
            return str(value)

        return {field: fmt(getattr(self, field)) for field in E07_PAIRED_CSV_FIELDS}


E07_PAIRED_CSV_FIELDS: tuple[str, ...] = tuple(E07PairedCase.__dataclass_fields__.keys())


@dataclass(frozen=True, slots=True)
class E07RunResult:
    """In-memory result of a complete E07 run."""

    config: E07Config
    cases: tuple[E07PairedCase, ...]
    summary: dict[str, Any]


def load_e07_config(
    config_path: str | Path,
    *,
    repo_root: Path | None = None,
    seed_count_override: int | None = None,
    bootstrap_resamples_override: int | None = None,
) -> E07Config:
    """Load and validate ``configs/scenarios/e07.yaml``."""

    path = Path(config_path).resolve()
    raw_bytes = path.read_bytes()
    config_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PhysicalConfigError("E07 config root must be a YAML mapping")

    refs = doc.get("references")
    if not isinstance(refs, Mapping):
        raise PhysicalConfigError("E07 config missing references section")
    base_root = repo_root if repo_root is not None else path.parents[2]
    e05_config = load_e05_config(
        base_root / str(refs["e05_config_path"]),
        repo_root=base_root,
        seed_count_override=seed_count_override,
        bootstrap_resamples_override=bootstrap_resamples_override,
    )
    e06_config = load_e06_config(
        base_root / str(refs["e06_config_path"]),
        repo_root=base_root,
        seed_count_override=seed_count_override,
        bootstrap_resamples_override=bootstrap_resamples_override,
    )

    ev = doc.get("evaluation")
    if not isinstance(ev, Mapping):
        raise PhysicalConfigError("E07 config missing evaluation section")
    routes = tuple(
        RouteCondition(route_id=str(item["id"]), label=str(item["label"]))
        for item in ev["routes"]
    )
    missing_seeds = tuple(int(s) for s in ev.get("natural_missing_pilot_seeds_detour", ()))

    return E07Config(
        task_version=str(doc["task_version"]),
        experiment_id=str(doc["experiment_id"]),
        description=str(doc.get("description", "")),
        config_relpath=_repo_relative_path(path, base_root),
        config_sha256=config_sha256,
        e05_config=e05_config,
        e06_config=e06_config,
        e05_baseline_commit=str(refs["e05_baseline_commit"]),
        e06_baseline_commit=str(refs["e06_baseline_commit"]),
        e05_paired_csv_relpath=str(refs["e05_paired_csv"]),
        e05_observations_jsonl_relpath=str(refs["e05_observations_jsonl"]),
        e06_paired_csv_relpath=str(refs["e06_paired_csv"]),
        float_tolerance=float(refs.get("float_tolerance", 1e-12)),
        primary_deadline_id=str(ev["primary_deadline_id"]),
        primary_route_id=str(ev["primary_route_id"]),
        routes=routes,
        natural_missing_pilot_seeds_detour=missing_seeds,
    )


def compute_probe_baseline_and_innovation(
    mapper: SpatiotemporalBeliefMap,
    initial_belief: Any,
    selector_input_obs: Sequence[Observation],
    *,
    target_buoy_id: str,
    selection_time_s: float = 16.0,
) -> tuple[float | None, float | None, float | None]:
    """Compute the exact probe-cell propagation baseline and innovation when fusing the target pilot.

    Uses the exact chronological update order of ``SpatiotemporalBeliefMap`` so
    any assimilated target radar (at 10 s) updates the buoy position belief
    before the 12 s pilot's propagation baseline is evaluated. Returns
    ``(None, None, None)`` when no target uplink pilot observation is present.
    """

    eligible = sorted(
        (
            o
            for o in selector_input_obs
            if o.time_s is not None
            and o.time_s <= selection_time_s + 1e-9
            and (o.received_time_s is None or o.received_time_s <= selection_time_s + 1e-9)
        ),
        key=lambda item: (
            float(item.time_s or 0.0),
            item.layer.value,
            item.observation_id,
        ),
    )

    pilot_idx: int | None = None
    for idx, obs in enumerate(eligible):
        if (
            obs.layer is MapLayerKind.LINK
            and obs.source is ObservationSource.COMM_PILOT
            and obs.link_direction == "buoy_to_uav"
            and obs.transmitter_id == target_buoy_id
        ):
            pilot_idx = idx
            break

    if pilot_idx is None:
        return (None, None, None)

    pilot_obs = eligible[pilot_idx]
    assert pilot_obs.observer_cell is not None and pilot_obs.time_s is not None
    pre_obs = tuple(eligible[:pilot_idx])
    belief_pre = (
        mapper.update(initial_belief, ObservationBatch(pre_obs))
        if pre_obs
        else initial_belief
    )
    belief_at_pilot = mapper.predict_time(belief_pre, float(pilot_obs.time_s))

    field_index = next(
        idx
        for idx, item in enumerate(belief_at_pilot.link_fields)
        if item.direction == "buoy_to_uav" and item.remote_id == target_buoy_id
    )
    field = belief_at_pilot.link_fields[field_index]
    cell_index = field.cells.index(pilot_obs.observer_cell)
    baseline_db = float(mapper._baseline(belief_at_pilot, field_index, cell_index))
    noisy_snr_db = float(pilot_obs.value[0])
    innovation_db = noisy_snr_db - (baseline_db + float(field.mean_db[cell_index]))
    return (baseline_db, noisy_snr_db, float(innovation_db))


def _opt_float(text: str) -> float | None:
    return None if text == "" else float(text)


def _opt_int(text: str) -> int | None:
    return None if text == "" else int(text)


def _load_frozen_e06_arms(
    config: E07Config,
    *,
    repo_root: Path,
    mapper: SpatiotemporalBeliefMap,
    initial_belief: Any,
    e05_obs_records: Mapping[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    """Load, verify, and index frozen E06 ``both_masked`` and ``both_visible`` arms."""

    e06_text = load_git_file_text(
        repo_root, config.e06_baseline_commit, config.e06_paired_csv_relpath
    )
    if e06_text is None:
        e06_text = (repo_root / config.e06_paired_csv_relpath).read_text(encoding="utf-8")
    e06_rows = list(csv.DictReader(io.StringIO(e06_text)))

    # Filter E06 rows to configured seeds (supports smoke tests with --seed-count)
    allowed_seeds = set(config.e05_config.seeds)
    allowed_deadlines = {d.deadline_id for d in config.e05_config.deadlines}
    allowed_routes = {rt.route_id for rt in config.routes}
    filtered_e06_rows = [
        r
        for r in e06_rows
        if int(r["seed"]) in allowed_seeds
        and r["deadline_id"] in allowed_deadlines
        and r["route_id"] in allowed_routes
    ]

    # Verify frozen E06 visible arm against frozen E05-v1.1 paired.csv (all 52 columns)
    e05_text = load_git_file_text(
        repo_root, config.e05_baseline_commit, config.e05_paired_csv_relpath
    )
    if e05_text is None:
        e05_text = (repo_root / config.e05_paired_csv_relpath).read_text(encoding="utf-8")
    vis_audit = verify_e06_visible_csv_against_e05_baseline(
        e05_text,
        filtered_e06_rows,
        baseline_commit=config.e05_baseline_commit,
        float_tol=config.float_tolerance,
    )

    # Also verify full archived E06 masked offline replay & key binding on disk
    e06_csv_disk = repo_root / config.e06_paired_csv_relpath
    e05_jsonl_disk = repo_root / config.e05_observations_jsonl_relpath
    e06_archive_audit: dict[str, Any] = {
        "e06_baseline_commit": config.e06_baseline_commit,
        "e05_baseline_commit": config.e05_baseline_commit,
        "visible_vs_e05_52col": vis_audit,
    }
    if e06_csv_disk.exists() and e05_jsonl_disk.exists():
        # Verify full archive (2,000 rows) only when full seeds are loaded, or check filtered keys
        if len(filtered_e06_rows) == len(e06_rows):
            full_e06_masked = verify_e06_masked_offline_replay(
                config.e06_config,
                e06_csv_disk,
                e05_jsonl_disk,
                float_tol=config.float_tolerance,
            )
            e06_archive_audit["masked_offline_replay"] = full_e06_masked
            e06_archive_audit["all_verified"] = bool(
                vis_audit["matched"] and full_e06_masked["matched"]
            )
        else:
            e06_archive_audit["all_verified"] = bool(vis_audit["matched"])
    else:
        e06_archive_audit["all_verified"] = bool(vis_audit["matched"])

    if not e06_archive_audit["all_verified"]:
        raise RuntimeError(f"Frozen E06 baseline audit failed: {e06_archive_audit}")

    # Index frozen arms and compute both_visible probe baseline/innovation from public JSONL
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    baseline_cache: dict[str, tuple[float | None, float | None, float | None]] = {}

    for row in filtered_e06_rows:
        did = row["deadline_id"]
        rid = row["route_id"]
        seed = int(row["seed"])
        fk = row["e05_selection_record_key"]
        rec = e05_obs_records[fk]
        if int(rec["seed"]) != seed or str(rec["group_id"]) != rid or did not in rec["deadlines"]:
            raise ValueError(f"Foreign key mismatch in E06 row {row['case_id']}: {fk}")

        if fk not in baseline_cache:
            raw_obs = tuple(deserialize_public_observation(item) for item in rec["observations"])
            baseline_cache[fk] = compute_probe_baseline_and_innovation(
                mapper,
                initial_belief,
                raw_obs,
                target_buoy_id=config.e05_config.target_buoy_id,
                selection_time_s=config.e05_config.selection_time_s,
            )
        vis_probe_base, _vis_noisy, vis_innov = baseline_cache[fk]

        def _extract(prefix: str, arm_id: str, p_base: float | None, p_innov: float | None) -> FrozenArmSnapshot:
            return FrozenArmSnapshot(
                arm_id=arm_id,
                masked_obs_ids=row[f"{prefix}_masked_obs_ids"],
                selector_used_obs_ids=row[f"{prefix}_selector_used_obs_ids"],
                residual_mean_P_db=float(row[f"{prefix}_residual_mean_P_db"]),
                residual_mean_Q_db=float(row[f"{prefix}_residual_mean_Q_db"]),
                score_P_db=float(row[f"{prefix}_score_P_db"]),
                score_Q_db=float(row[f"{prefix}_score_Q_db"]),
                chosen_label=row[f"{prefix}_chosen_label"],
                chosen_cell=row[f"{prefix}_chosen_cell"],
                probe_baseline_at_pilot_db=p_base,
                pilot_innovation_db=p_innov,
                target_collected=(row[f"{prefix}_target_collected"] == "true"),
                target_collect_step=_opt_int(row[f"{prefix}_target_collect_step"]),
                target_collect_snr_db=_opt_float(row[f"{prefix}_target_collect_snr_db"]),
                target_align_radars=row[f"{prefix}_target_align_radars"],
                target_align_local_radar_used=(row[f"{prefix}_target_align_local_radar_used"] == "true"),
                target_delivered_on_time=(row[f"{prefix}_target_delivered_on_time"] == "true"),
                target_delivery_step=_opt_int(row[f"{prefix}_target_delivery_step"]),
                target_delivery_complete_time_s=_opt_float(row[f"{prefix}_target_delivery_complete_time_s"]),
                target_final_location=row[f"{prefix}_target_final_location"],
                target_expired=(row[f"{prefix}_target_expired"] == "true"),
                J_target=float(row[f"{prefix}_J_target"]),
                other_collected=(row[f"{prefix}_other_collected"] == "true"),
                other_delivered_on_time=(row[f"{prefix}_other_delivered_on_time"] == "true"),
                other_delivery_step=_opt_int(row[f"{prefix}_other_delivery_step"]),
                other_delivery_complete_time_s=_opt_float(row[f"{prefix}_other_delivery_complete_time_s"]),
                other_final_location=row[f"{prefix}_other_final_location"],
                other_expired=(row[f"{prefix}_other_expired"] == "true"),
                other_align_radars=row[f"{prefix}_other_align_radars"],
                other_align_local_radar_used=(row[f"{prefix}_other_align_local_radar_used"] == "true"),
                J_other=float(row[f"{prefix}_J_other"]),
                J_team=float(row[f"{prefix}_J_team"]),
                team_propulsion_j=float(row[f"{prefix}_team_propulsion_j"]),
                team_sensor_j=float(row[f"{prefix}_team_sensor_j"]),
                team_comm_device_j=float(row[f"{prefix}_team_comm_device_j"]),
                team_rf_j=float(row[f"{prefix}_team_rf_j"]),
                team_buoy_tx_j=float(row[f"{prefix}_team_buoy_tx_j"]),
                team_total_energy_j=float(row[f"{prefix}_team_total_energy_j"]),
                team_active_energy_j=float(row[f"{prefix}_team_active_energy_j"]),
                team_waiting_energy_j=float(row[f"{prefix}_team_waiting_energy_j"]),
            )

        pre_total_e = (
            float(row["step0_pre_selection_propulsion_j"])
            + float(row["step0_pre_selection_sensor_j"])
            + float(row["step0_pre_selection_comm_device_j"])
            + float(row["step0_pre_selection_rf_j"])
            + float(row["step0_pre_selection_buoy_tx_j"])
        )
        indexed[(did, rid, seed)] = {
            "e06_row": row,
            "pre_total_energy_j": pre_total_e,
            "both_masked": _extract("masked", "both_masked", None, None),
            "both_visible": _extract("visible", "both_visible", vis_probe_base, vis_innov),
        }

    return indexed, e06_archive_audit


def _arm_same_selection_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, bool]:
    exact = (
        a["target_collected"] == b["target_collected"]
        and a["target_delivered_on_time"] == b["target_delivered_on_time"]
        and a["target_delivery_step"] == b["target_delivery_step"]
        and a["other_delivered_on_time"] == b["other_delivered_on_time"]
        and a["other_delivery_step"] == b["other_delivery_step"]
    )
    max_diff = max(
        abs(a["J_team"] - b["J_team"]),
        abs(a["J_target"] - b["J_target"]),
        abs(a["J_other"] - b["J_other"]),
        abs(a["team_propulsion_j"] - b["team_propulsion_j"]),
        abs(a["team_sensor_j"] - b["team_sensor_j"]),
        abs(a["team_comm_device_j"] - b["team_comm_device_j"]),
        abs(a["team_rf_j"] - b["team_rf_j"]),
        abs(a["team_buoy_tx_j"] - b["team_buoy_tx_j"]),
        abs(a["team_total_energy_j"] - b["team_total_energy_j"]),
        abs(a["team_active_energy_j"] - b["team_active_energy_j"]),
        abs(a["team_waiting_energy_j"] - b["team_waiting_energy_j"]),
    )
    for k in ("target_collect_snr_db", "target_delivery_complete_time_s", "other_delivery_complete_time_s"):
        va, vb = a[k], b[k]
        if (va is None) != (vb is None):
            exact = False
        elif va is not None and vb is not None:
            max_diff = max(max_diff, abs(va - vb))
    return (float(max_diff), bool(exact and max_diff <= 1e-9))


def evaluate_e07_unit(
    config: E07Config,
    deadline: DeadlineCondition,
    route: RouteCondition,
    *,
    seed: int,
    frozen_entry: Mapping[str, Any],
    prior: MapPrior,
    mapper: SpatiotemporalBeliefMap,
    initial_belief: Any,
) -> E07PairedCase:
    """Execute ``radar_only`` and ``pilot_only`` and pair with frozen ``both_masked`` & ``both_visible``."""

    e05 = config.e05_config
    e06_row: Mapping[str, str] = frozen_entry["e06_row"]
    bm: FrozenArmSnapshot = frozen_entry["both_masked"]
    bv: FrozenArmSnapshot = frozen_entry["both_visible"]

    def _radar_only_filter(
        shore_obs: tuple[Observation, ...],
    ) -> tuple[tuple[Observation, ...], tuple[str, ...]]:
        return mask_step0_target_observations(
            shore_obs,
            masked_observer_id="uav_0",
            masked_step=0,
            target_buoy_id=e05.target_buoy_id,
            mask_target_radar=False,
            mask_target_uplink_pilot=True,
        )

    def _pilot_only_filter(
        shore_obs: tuple[Observation, ...],
    ) -> tuple[tuple[Observation, ...], tuple[str, ...]]:
        return mask_step0_target_observations(
            shore_obs,
            masked_observer_id="uav_0",
            masked_step=0,
            target_buoy_id=e05.target_buoy_id,
            mask_target_radar=True,
            mask_target_uplink_pilot=False,
        )

    ro: GroupRunRecord = run_e05_group(
        e05,
        deadline,
        seed=seed,
        group_id=route.route_id,
        prior=prior,
        mapper=mapper,
        initial_belief=initial_belief,
        selection_observation_filter=_radar_only_filter,
    )
    po: GroupRunRecord = run_e05_group(
        e05,
        deadline,
        seed=seed,
        group_id=route.route_id,
        prior=prior,
        mapper=mapper,
        initial_belief=initial_belief,
        selection_observation_filter=_pilot_only_filter,
    )

    # Probe baseline & innovation for new arms
    ro_kept, _ = _radar_only_filter(ro.step0_emitted_observations)
    po_kept, _ = _pilot_only_filter(po.step0_emitted_observations)
    ro_probe_base, _, ro_innov = compute_probe_baseline_and_innovation(
        mapper,
        initial_belief,
        ro_kept,
        target_buoy_id=e05.target_buoy_id,
        selection_time_s=e05.selection_time_s,
    )
    po_probe_base, _, po_innov = compute_probe_baseline_and_innovation(
        mapper,
        initial_belief,
        po_kept,
        target_buoy_id=e05.target_buoy_id,
        selection_time_s=e05.selection_time_s,
    )

    ro_t_align, ro_t_local = _summarize_alignment_traces(
        ro.alignment_traces,
        uav_id=e05.uav1_id,
        buoy_id=e05.target_buoy_id,
        collect_step=ro.target_packet.collect_step,
    )
    ro_o_align, ro_o_local = _summarize_alignment_traces(
        ro.alignment_traces,
        uav_id=e05.uav0_id,
        buoy_id=e05.other_buoy_id,
        collect_step=ro.other_packet.collect_step,
    )
    po_t_align, po_t_local = _summarize_alignment_traces(
        po.alignment_traces,
        uav_id=e05.uav1_id,
        buoy_id=e05.target_buoy_id,
        collect_step=po.target_packet.collect_step,
    )
    po_o_align, po_o_local = _summarize_alignment_traces(
        po.alignment_traces,
        uav_id=e05.uav0_id,
        buoy_id=e05.other_buoy_id,
        collect_step=po.other_packet.collect_step,
    )

    # Pre-selection step-0 equality across new arms and frozen E06
    ro_pre_e = (
        ro.step0_pre_selection_propulsion_j
        + ro.step0_pre_selection_sensor_j
        + ro.step0_pre_selection_comm_device_j
        + ro.step0_pre_selection_rf_j
        + ro.step0_pre_selection_buoy_tx_j
    )
    po_pre_e = (
        po.step0_pre_selection_propulsion_j
        + po.step0_pre_selection_sensor_j
        + po.step0_pre_selection_comm_device_j
        + po.step0_pre_selection_rf_j
        + po.step0_pre_selection_buoy_tx_j
    )
    e06_pre_e = float(frozen_entry["pre_total_energy_j"])
    pre_energy_max_diff = max(
        abs(ro_pre_e - po_pre_e),
        abs(ro_pre_e - e06_pre_e),
        abs(po_pre_e - e06_pre_e),
    )
    pre_obs_identical = (
        ro.step0_emitted_observations == po.step0_emitted_observations
        and ";".join(ro.step0_emitted_obs_ids) == e06_row["step0_emitted_obs_ids"]
        and ";".join(ro.step0_shore_available_obs_ids) == e06_row["step0_shore_available_obs_ids"]
        and ro.step0_pilot_attempt_result == e06_row["step0_pilot_attempt_result"]
    )
    world_diff_new = _max_world_snapshot_diff(ro.world_snapshots, po.world_snapshots)

    # Same-selection pairwise identity across ALL 4 arms
    def _arm_dict_from_run(rec: GroupRunRecord) -> dict[str, Any]:
        return {
            "chosen": rec.decision.chosen_label,
            "target_collected": rec.target_packet.collected,
            "target_collect_snr_db": rec.target_packet.collect_snr_db,
            "target_delivered_on_time": rec.target_packet.delivered_on_time,
            "target_delivery_step": rec.target_packet.delivery_step,
            "target_delivery_complete_time_s": rec.target_packet.delivery_complete_time_s,
            "other_delivered_on_time": rec.other_packet.delivered_on_time,
            "other_delivery_step": rec.other_packet.delivery_step,
            "other_delivery_complete_time_s": rec.other_packet.delivery_complete_time_s,
            "J_target": rec.target_packet.weighted_bits_on_time,
            "J_other": rec.other_packet.weighted_bits_on_time,
            "J_team": rec.j_team,
            "team_propulsion_j": rec.team_propulsion_j,
            "team_sensor_j": rec.team_sensor_j,
            "team_comm_device_j": rec.team_comm_device_j,
            "team_rf_j": rec.team_rf_j,
            "team_buoy_tx_j": rec.team_buoy_tx_j,
            "team_total_energy_j": rec.team_total_energy_j,
            "team_active_energy_j": rec.team_active_energy_j,
            "team_waiting_energy_j": rec.team_waiting_energy_j,
        }

    def _arm_dict_from_frozen(snap: FrozenArmSnapshot) -> dict[str, Any]:
        return {
            "chosen": snap.chosen_label,
            "target_collected": snap.target_collected,
            "target_collect_snr_db": snap.target_collect_snr_db,
            "target_delivered_on_time": snap.target_delivered_on_time,
            "target_delivery_step": snap.target_delivery_step,
            "target_delivery_complete_time_s": snap.target_delivery_complete_time_s,
            "other_delivered_on_time": snap.other_delivered_on_time,
            "other_delivery_step": snap.other_delivery_step,
            "other_delivery_complete_time_s": snap.other_delivery_complete_time_s,
            "J_target": snap.J_target,
            "J_other": snap.J_other,
            "J_team": snap.J_team,
            "team_propulsion_j": snap.team_propulsion_j,
            "team_sensor_j": snap.team_sensor_j,
            "team_comm_device_j": snap.team_comm_device_j,
            "team_rf_j": snap.team_rf_j,
            "team_buoy_tx_j": snap.team_buoy_tx_j,
            "team_total_energy_j": snap.team_total_energy_j,
            "team_active_energy_j": snap.team_active_energy_j,
            "team_waiting_energy_j": snap.team_waiting_energy_j,
        }

    arm_dicts = [
        _arm_dict_from_frozen(bm),
        _arm_dict_from_run(ro),
        _arm_dict_from_run(po),
        _arm_dict_from_frozen(bv),
    ]
    same_sel_exact = True
    same_sel_max_diff = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            if arm_dicts[i]["chosen"] == arm_dicts[j]["chosen"]:
                d_ij, ok_ij = _arm_same_selection_diff(arm_dicts[i], arm_dicts[j])
                same_sel_max_diff = max(same_sel_max_diff, d_ij)
                if not ok_ij:
                    same_sel_exact = False

    base_shift = (
        None
        if (bv.probe_baseline_at_pilot_db is None or po_probe_base is None)
        else float(bv.probe_baseline_at_pilot_db - po_probe_base)
    )

    d_pilot_masked = po.j_team - bm.J_team
    d_vis_pilot = bv.J_team - po.j_team
    d_radar_masked = ro.j_team - bm.J_team
    d_vis_radar = bv.J_team - ro.j_team
    interaction = bv.J_team - po.j_team - ro.j_team + bm.J_team

    reasons: list[str] = []
    if ro.status != "ok":
        reasons.append(f"radar_only:{ro.failure_reason}")
    if po.status != "ok":
        reasons.append(f"pilot_only:{po.failure_reason}")
    if not pre_obs_identical or pre_energy_max_diff > 1e-9:
        reasons.append(f"pre_sel_mismatch:{pre_obs_identical}:{pre_energy_max_diff}")
    if world_diff_new > 1e-12:
        reasons.append(f"world_diff:{world_diff_new}")
    if not same_sel_exact:
        reasons.append(f"same_sel_diff:{same_sel_max_diff}")

    return E07PairedCase(
        case_id=f"{deadline.deadline_id}_{route.route_id}_seed{seed:04d}",
        deadline_id=deadline.deadline_id,
        route_id=route.route_id,
        seed=seed,
        uav0_deadline_step=deadline.uav0_deadline_step,
        uav1_deadline_step=deadline.uav1_deadline_step,
        e05_selection_record_key=e06_row["e05_selection_record_key"],
        probe_cell=e06_row["probe_cell"],
        step0_pilot_attempt_result=ro.step0_pilot_attempt_result,
        step0_pilot_obs_received=ro.step0_pilot_obs_received,
        step0_target_radar_obs_received=ro.step0_target_radar_obs_received,
        step0_pre_selection_total_energy_j=ro_pre_e,
        pre_selection_all_arms_identical=bool(pre_obs_identical and pre_energy_max_diff <= 1e-9),
        pre_selection_energy_max_diff_j=float(pre_energy_max_diff),
        # both_masked
        both_masked_selector_used_obs_ids=bm.selector_used_obs_ids,
        both_masked_residual_mean_P_db=bm.residual_mean_P_db,
        both_masked_residual_mean_Q_db=bm.residual_mean_Q_db,
        both_masked_score_P_db=bm.score_P_db,
        both_masked_score_Q_db=bm.score_Q_db,
        both_masked_chosen_label=bm.chosen_label,
        both_masked_chosen_cell=bm.chosen_cell,
        both_masked_target_collected=bm.target_collected,
        both_masked_target_collect_snr_db=bm.target_collect_snr_db,
        both_masked_target_align_radars=bm.target_align_radars,
        both_masked_target_delivered_on_time=bm.target_delivered_on_time,
        both_masked_target_delivery_step=bm.target_delivery_step,
        both_masked_target_delivery_complete_time_s=bm.target_delivery_complete_time_s,
        both_masked_J_target=bm.J_target,
        both_masked_other_delivered_on_time=bm.other_delivered_on_time,
        both_masked_other_delivery_complete_time_s=bm.other_delivery_complete_time_s,
        both_masked_J_other=bm.J_other,
        both_masked_J_team=bm.J_team,
        both_masked_team_propulsion_j=bm.team_propulsion_j,
        both_masked_team_sensor_j=bm.team_sensor_j,
        both_masked_team_comm_device_j=bm.team_comm_device_j,
        both_masked_team_rf_j=bm.team_rf_j,
        both_masked_team_buoy_tx_j=bm.team_buoy_tx_j,
        both_masked_team_total_energy_j=bm.team_total_energy_j,
        both_masked_team_active_energy_j=bm.team_active_energy_j,
        both_masked_team_waiting_energy_j=bm.team_waiting_energy_j,
        # radar_only
        radar_only_masked_obs_ids=";".join(ro.step0_masked_obs_ids),
        radar_only_selector_used_obs_ids=";".join(ro.step0_selector_used_obs_ids),
        radar_only_probe_baseline_at_pilot_db=ro_probe_base,
        radar_only_pilot_innovation_db=ro_innov,
        radar_only_residual_mean_P_db=ro.decision.residual_mean_p_db,
        radar_only_residual_mean_Q_db=ro.decision.residual_mean_q_db,
        radar_only_score_P_db=ro.decision.score_p_db,
        radar_only_score_Q_db=ro.decision.score_q_db,
        radar_only_chosen_label=ro.decision.chosen_label,
        radar_only_chosen_cell=_coord_label(ro.decision.chosen_cell),
        radar_only_target_collected=ro.target_packet.collected,
        radar_only_target_collect_snr_db=ro.target_packet.collect_snr_db,
        radar_only_target_align_radars=ro_t_align,
        radar_only_target_align_local_radar_used=ro_t_local,
        radar_only_target_delivered_on_time=ro.target_packet.delivered_on_time,
        radar_only_target_delivery_step=ro.target_packet.delivery_step,
        radar_only_target_delivery_complete_time_s=ro.target_packet.delivery_complete_time_s,
        radar_only_J_target=ro.target_packet.weighted_bits_on_time,
        radar_only_other_delivered_on_time=ro.other_packet.delivered_on_time,
        radar_only_other_delivery_complete_time_s=ro.other_packet.delivery_complete_time_s,
        radar_only_other_align_radars=ro_o_align,
        radar_only_other_align_local_radar_used=ro_o_local,
        radar_only_J_other=ro.other_packet.weighted_bits_on_time,
        radar_only_J_team=ro.j_team,
        radar_only_team_propulsion_j=ro.team_propulsion_j,
        radar_only_team_sensor_j=ro.team_sensor_j,
        radar_only_team_comm_device_j=ro.team_comm_device_j,
        radar_only_team_rf_j=ro.team_rf_j,
        radar_only_team_buoy_tx_j=ro.team_buoy_tx_j,
        radar_only_team_total_energy_j=ro.team_total_energy_j,
        radar_only_team_active_energy_j=ro.team_active_energy_j,
        radar_only_team_waiting_energy_j=ro.team_waiting_energy_j,
        # pilot_only
        pilot_only_masked_obs_ids=";".join(po.step0_masked_obs_ids),
        pilot_only_selector_used_obs_ids=";".join(po.step0_selector_used_obs_ids),
        pilot_only_probe_baseline_at_pilot_db=po_probe_base,
        pilot_only_pilot_innovation_db=po_innov,
        pilot_only_residual_mean_P_db=po.decision.residual_mean_p_db,
        pilot_only_residual_mean_Q_db=po.decision.residual_mean_q_db,
        pilot_only_score_P_db=po.decision.score_p_db,
        pilot_only_score_Q_db=po.decision.score_q_db,
        pilot_only_chosen_label=po.decision.chosen_label,
        pilot_only_chosen_cell=_coord_label(po.decision.chosen_cell),
        pilot_only_target_collected=po.target_packet.collected,
        pilot_only_target_collect_snr_db=po.target_packet.collect_snr_db,
        pilot_only_target_align_radars=po_t_align,
        pilot_only_target_align_local_radar_used=po_t_local,
        pilot_only_target_delivered_on_time=po.target_packet.delivered_on_time,
        pilot_only_target_delivery_step=po.target_packet.delivery_step,
        pilot_only_target_delivery_complete_time_s=po.target_packet.delivery_complete_time_s,
        pilot_only_J_target=po.target_packet.weighted_bits_on_time,
        pilot_only_other_delivered_on_time=po.other_packet.delivered_on_time,
        pilot_only_other_delivery_complete_time_s=po.other_packet.delivery_complete_time_s,
        pilot_only_other_align_radars=po_o_align,
        pilot_only_other_align_local_radar_used=po_o_local,
        pilot_only_J_other=po.other_packet.weighted_bits_on_time,
        pilot_only_J_team=po.j_team,
        pilot_only_team_propulsion_j=po.team_propulsion_j,
        pilot_only_team_sensor_j=po.team_sensor_j,
        pilot_only_team_comm_device_j=po.team_comm_device_j,
        pilot_only_team_rf_j=po.team_rf_j,
        pilot_only_team_buoy_tx_j=po.team_buoy_tx_j,
        pilot_only_team_total_energy_j=po.team_total_energy_j,
        pilot_only_team_active_energy_j=po.team_active_energy_j,
        pilot_only_team_waiting_energy_j=po.team_waiting_energy_j,
        # both_visible
        both_visible_selector_used_obs_ids=bv.selector_used_obs_ids,
        both_visible_probe_baseline_at_pilot_db=bv.probe_baseline_at_pilot_db,
        both_visible_pilot_innovation_db=bv.pilot_innovation_db,
        both_visible_residual_mean_P_db=bv.residual_mean_P_db,
        both_visible_residual_mean_Q_db=bv.residual_mean_Q_db,
        both_visible_score_P_db=bv.score_P_db,
        both_visible_score_Q_db=bv.score_Q_db,
        both_visible_chosen_label=bv.chosen_label,
        both_visible_chosen_cell=bv.chosen_cell,
        both_visible_target_collected=bv.target_collected,
        both_visible_target_collect_snr_db=bv.target_collect_snr_db,
        both_visible_target_align_radars=bv.target_align_radars,
        both_visible_target_delivered_on_time=bv.target_delivered_on_time,
        both_visible_target_delivery_step=bv.target_delivery_step,
        both_visible_target_delivery_complete_time_s=bv.target_delivery_complete_time_s,
        both_visible_J_target=bv.J_target,
        both_visible_other_delivered_on_time=bv.other_delivered_on_time,
        both_visible_other_delivery_complete_time_s=bv.other_delivery_complete_time_s,
        both_visible_J_other=bv.J_other,
        both_visible_J_team=bv.J_team,
        both_visible_team_propulsion_j=bv.team_propulsion_j,
        both_visible_team_sensor_j=bv.team_sensor_j,
        both_visible_team_comm_device_j=bv.team_comm_device_j,
        both_visible_team_rf_j=bv.team_rf_j,
        both_visible_team_buoy_tx_j=bv.team_buoy_tx_j,
        both_visible_team_total_energy_j=bv.team_total_energy_j,
        both_visible_team_active_energy_j=bv.team_active_energy_j,
        both_visible_team_waiting_energy_j=bv.team_waiting_energy_j,
        # Contrasts & audits
        probe_baseline_shift_vis_minus_pilot_db=base_shift,
        delta_J_team_pilot_minus_masked=d_pilot_masked,
        delta_J_team_vis_minus_pilot=d_vis_pilot,
        delta_J_team_radar_minus_masked=d_radar_masked,
        delta_J_team_vis_minus_radar=d_vis_radar,
        interaction_J_team=interaction,
        selection_changed_pilot_vs_masked=(po.decision.chosen_label != bm.chosen_label),
        selection_changed_vis_vs_pilot=(bv.chosen_label != po.decision.chosen_label),
        selection_changed_radar_vs_masked=(ro.decision.chosen_label != bm.chosen_label),
        selection_changed_vis_vs_radar=(bv.chosen_label != ro.decision.chosen_label),
        same_selection_pairs_all_exact=same_sel_exact,
        same_selection_pairs_max_diff=float(same_sel_max_diff),
        exogenous_world_max_diff_new_arms=float(world_diff_new),
        status="ok" if not reasons else "failed",
        failure_reason=";".join(reasons),
    )


def _bootstrap_vector_bundle(
    vectors: Mapping[str, Sequence[float]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Joint world-seed bootstrap over any bundle of equal-length per-seed series."""

    keys = list(vectors.keys())
    if not keys:
        return {}
    arrays = {k: np.asarray(vectors[k], dtype=float) for k in keys}
    n = int(arrays[keys[0]].size)
    if n == 0:
        return {
            k: {
                "n": 0,
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "ci_low": None,
                "ci_high": None,
                "all_zero": False,
            }
            for k in keys
        }

    rng = np.random.default_rng(seed)
    boot_means = {k: np.empty(resamples, dtype=float) for k in keys}
    chunk = 2000
    offset = 0
    while offset < resamples:
        k_chunk = min(chunk, resamples - offset)
        idx = rng.integers(0, n, size=(k_chunk, n))
        for key in keys:
            boot_means[key][offset : offset + k_chunk] = arrays[key][idx].mean(axis=1)
        offset += k_chunk

    alpha = 1.0 - confidence
    q = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        arr = arrays[key]
        lo, hi = np.percentile(boot_means[key], q)
        out[key] = {
            "n": n,
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "all_zero": bool(np.all(arr == 0.0)),
        }
    return out


def _summarize_contrast(
    rows: Sequence[E07PairedCase],
    *,
    arm_a: str,
    arm_b: str,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Summarize pairwise contrast ``arm_a - arm_b`` across all 500 worlds."""

    d_team = [getattr(r, f"{arm_a}_J_team") - getattr(r, f"{arm_b}_J_team") for r in rows]
    d_target = [getattr(r, f"{arm_a}_J_target") - getattr(r, f"{arm_b}_J_target") for r in rows]
    d_other = [getattr(r, f"{arm_a}_J_other") - getattr(r, f"{arm_b}_J_other") for r in rows]
    d_pq = [
        (getattr(r, f"{arm_a}_score_P_db") - getattr(r, f"{arm_a}_score_Q_db"))
        - (getattr(r, f"{arm_b}_score_P_db") - getattr(r, f"{arm_b}_score_Q_db"))
        for r in rows
    ]
    d_snr = [
        (getattr(r, f"{arm_a}_target_collect_snr_db") or 0.0)
        - (getattr(r, f"{arm_b}_target_collect_snr_db") or 0.0)
        for r in rows
    ]
    bundle = _bootstrap_vector_bundle(
        {
            "team": d_team,
            "target_uav1": d_target,
            "other_uav0": d_other,
            "score_diff_P_minus_Q_db": d_pq,
            "target_collect_snr_db": d_snr,
        },
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )

    sel_changed = sum(
        1 for r in rows if getattr(r, f"{arm_a}_chosen_label") != getattr(r, f"{arm_b}_chosen_label")
    )
    deliv_changed = sum(1 for v in d_target if abs(v) > 1e-9)

    fail_to_pass = 0
    pass_to_fail = 0
    both_pass = 0
    both_fail = 0
    for r in rows:
        a_ok = bool(getattr(r, f"{arm_a}_target_collected"))
        b_ok = bool(getattr(r, f"{arm_b}_target_collected"))
        if a_ok and b_ok:
            both_pass += 1
        elif (not a_ok) and (not b_ok):
            both_fail += 1
        elif a_ok and (not b_ok):
            fail_to_pass += 1
        else:
            pass_to_fail += 1

    def _wtl(vals: Sequence[float]) -> dict[str, int]:
        return {
            "arm_a_wins": sum(1 for v in vals if v > 1e-9),
            "ties": sum(1 for v in vals if abs(v) <= 1e-9),
            "arm_a_losses": sum(1 for v in vals if v < -1e-9),
        }

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "delta_J_team": bundle["team"],
        "delta_J_target": bundle["target_uav1"],
        "delta_J_other": bundle["other_uav0"],
        "delta_score_diff_P_minus_Q_db": bundle["score_diff_P_minus_Q_db"],
        "delta_score_diff_max_abs_db": float(max((abs(v) for v in d_pq), default=0.0)),
        "delta_target_collect_snr_db": bundle["target_collect_snr_db"],
        "selection_changed_count": sel_changed,
        "selection_changed_rate": sel_changed / len(rows) if rows else None,
        "delivery_changed_count": deliv_changed,
        "win_tie_loss_team": _wtl(d_team),
        "win_tie_loss_target": _wtl(d_target),
        "win_tie_loss_other": _wtl(d_other),
        "threshold_crossings_0db": {
            "fail_to_pass": fail_to_pass,
            "pass_to_fail": pass_to_fail,
            "both_pass": both_pass,
            "both_fail": both_fail,
        },
    }


def _summarize_interaction(
    rows: Sequence[E07PairedCase],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Summarize paired interaction ``both_visible - pilot_only - radar_only + both_masked``."""

    i_team = [r.interaction_J_team for r in rows]
    i_target = [
        r.both_visible_J_target - r.pilot_only_J_target - r.radar_only_J_target + r.both_masked_J_target
        for r in rows
    ]
    i_other = [
        r.both_visible_J_other - r.pilot_only_J_other - r.radar_only_J_other + r.both_masked_J_other
        for r in rows
    ]
    i_pq = [
        (r.both_visible_score_P_db - r.both_visible_score_Q_db)
        - (r.pilot_only_score_P_db - r.pilot_only_score_Q_db)
        - (r.radar_only_score_P_db - r.radar_only_score_Q_db)
        + (r.both_masked_score_P_db - r.both_masked_score_Q_db)
        for r in rows
    ]
    i_snr = [
        (r.both_visible_target_collect_snr_db or 0.0)
        - (r.pilot_only_target_collect_snr_db or 0.0)
        - (r.radar_only_target_collect_snr_db or 0.0)
        + (r.both_masked_target_collect_snr_db or 0.0)
        for r in rows
    ]
    bundle = _bootstrap_vector_bundle(
        {
            "team": i_team,
            "target_uav1": i_target,
            "other_uav0": i_other,
            "score_diff_P_minus_Q_db": i_pq,
            "target_collect_snr_db": i_snr,
        },
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return {
        "formula": "both_visible - pilot_only - radar_only + both_masked",
        "delta_J_team": bundle["team"],
        "delta_J_target": bundle["target_uav1"],
        "delta_J_other": bundle["other_uav0"],
        "delta_score_diff_P_minus_Q_db": bundle["score_diff_P_minus_Q_db"],
        "delta_score_diff_max_abs_db": float(max((abs(v) for v in i_pq), default=0.0)),
        "delta_target_collect_snr_db": bundle["target_collect_snr_db"],
        "nonzero_team_worlds": sum(1 for v in i_team if abs(v) > 1e-9),
        "positive_team_worlds": sum(1 for v in i_team if v > 1e-9),
        "negative_team_worlds": sum(1 for v in i_team if v < -1e-9),
    }


def _summarize_e07_route(
    config: E07Config,
    route: RouteCondition,
    rows: Sequence[E07PairedCase],
) -> dict[str, Any]:
    e05 = config.e05_config
    valid = [r for r in rows if r.status == "ok"]
    n = len(valid)

    def _mean(vals: Sequence[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    arms_summary: dict[str, Any] = {}
    for arm in E07_ALL_ARMS:
        j_team = [getattr(r, f"{arm}_J_team") for r in valid]
        j_target = [getattr(r, f"{arm}_J_target") for r in valid]
        j_other = [getattr(r, f"{arm}_J_other") for r in valid]
        snrs = [
            getattr(r, f"{arm}_target_collect_snr_db")
            for r in valid
            if getattr(r, f"{arm}_target_collect_snr_db") is not None
        ]
        m_team = _mean(j_team)
        arms_summary[arm] = {
            "mean_J_team": m_team,
            "headroom_to_200_bits": None if m_team is None else float(200.0 - m_team),
            "mean_J_target": _mean(j_target),
            "mean_J_other": _mean(j_other),
            "chosen_P_count": sum(1 for r in valid if getattr(r, f"{arm}_chosen_label") == "P"),
            "chosen_Q_count": sum(1 for r in valid if getattr(r, f"{arm}_chosen_label") == "Q"),
            "target_delivered_count": sum(
                1 for r in valid if getattr(r, f"{arm}_target_delivered_on_time")
            ),
            "target_delivery_rate": (
                sum(1 for r in valid if getattr(r, f"{arm}_target_delivered_on_time")) / n
                if n
                else None
            ),
            "other_delivered_count": sum(
                1 for r in valid if getattr(r, f"{arm}_other_delivered_on_time")
            ),
            "target_collect_snr_mean_db": _mean(snrs),
            "energy_mean_j": {
                "team_propulsion_j": _mean([getattr(r, f"{arm}_team_propulsion_j") for r in valid]),
                "team_sensor_j": _mean([getattr(r, f"{arm}_team_sensor_j") for r in valid]),
                "team_comm_device_j": _mean([getattr(r, f"{arm}_team_comm_device_j") for r in valid]),
                "team_rf_j": _mean([getattr(r, f"{arm}_team_rf_j") for r in valid]),
                "team_buoy_tx_j": _mean([getattr(r, f"{arm}_team_buoy_tx_j") for r in valid]),
                "team_total_energy_j": _mean([getattr(r, f"{arm}_team_total_energy_j") for r in valid]),
                "team_active_energy_j": _mean([getattr(r, f"{arm}_team_active_energy_j") for r in valid]),
                "team_waiting_energy_j": _mean([getattr(r, f"{arm}_team_waiting_energy_j") for r in valid]),
            },
        }

    base_shifts = [
        r.probe_baseline_shift_vis_minus_pilot_db
        for r in valid
        if r.probe_baseline_shift_vis_minus_pilot_db is not None
    ]
    innov_shifts = [
        r.both_visible_pilot_innovation_db - r.pilot_only_pilot_innovation_db
        for r in valid
        if (
            r.both_visible_pilot_innovation_db is not None
            and r.pilot_only_pilot_innovation_db is not None
        )
    ]

    # Every world where ANY of the 4 arms differs in delivery
    any_delivery_changed_cases = [
        {
            "case_id": r.case_id,
            "deadline_id": r.deadline_id,
            "route_id": r.route_id,
            "seed": r.seed,
            "uav1_deadline_step": r.uav1_deadline_step,
            "arms": {
                arm: {
                    "chosen_label": getattr(r, f"{arm}_chosen_label"),
                    "chosen_cell": getattr(r, f"{arm}_chosen_cell"),
                    "target_collected": getattr(r, f"{arm}_target_collected"),
                    "target_collect_snr_db": getattr(r, f"{arm}_target_collect_snr_db"),
                    "target_delivered_on_time": getattr(r, f"{arm}_target_delivered_on_time"),
                    "target_delivery_step": getattr(r, f"{arm}_target_delivery_step"),
                    "target_delivery_complete_time_s": getattr(
                        r, f"{arm}_target_delivery_complete_time_s"
                    ),
                    "J_team": getattr(r, f"{arm}_J_team"),
                }
                for arm in E07_ALL_ARMS
            },
        }
        for r in valid
        if len(
            {
                getattr(r, f"{arm}_J_team")
                for arm in E07_ALL_ARMS
            }
        )
        > 1
    ]

    # Check if radar_only == both_masked across all 500 worlds
    first_ro_bm_diff = next(
        (
            {
                "seed": r.seed,
                "radar_only_chosen": r.radar_only_chosen_label,
                "both_masked_chosen": r.both_masked_chosen_label,
                "score_P_diff": abs(r.radar_only_score_P_db - r.both_masked_score_P_db),
                "score_Q_diff": abs(r.radar_only_score_Q_db - r.both_masked_score_Q_db),
            }
            for r in valid
            if r.radar_only_chosen_label != r.both_masked_chosen_label
            or abs(r.radar_only_score_P_db - r.both_masked_score_P_db) > 1e-12
            or abs(r.radar_only_score_Q_db - r.both_masked_score_Q_db) > 1e-12
            or abs(r.radar_only_J_team - r.both_masked_J_team) > 1e-9
        ),
        None,
    )

    return {
        "route_id": route.route_id,
        "label": route.label,
        "sample_counts": {"planned": len(rows), "valid": n, "failed": len(rows) - n},
        "arms": arms_summary,
        "probe_baseline_diagnostics_when_pilot_present": {
            "count": len(base_shifts),
            "baseline_shift_vis_minus_pilot_mean_db": _mean(base_shifts),
            "baseline_shift_vis_minus_pilot_std_db": (
                float(np.std(base_shifts, ddof=1)) if len(base_shifts) > 1 else 0.0
            ),
            "baseline_shift_vis_minus_pilot_max_abs_db": (
                float(max(abs(v) for v in base_shifts)) if base_shifts else 0.0
            ),
            "innovation_shift_vis_minus_pilot_max_abs_db": (
                float(max(abs(v) for v in innov_shifts)) if innov_shifts else 0.0
            ),
        },
        "radar_only_vs_both_masked_equivalence": {
            "identical_across_all_worlds": first_ro_bm_diff is None,
            "first_divergence": first_ro_bm_diff,
        },
        "contrasts": {
            "pilot_only_minus_both_masked": _summarize_contrast(
                valid,
                arm_a="pilot_only",
                arm_b="both_masked",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
            "both_visible_minus_pilot_only": _summarize_contrast(
                valid,
                arm_a="both_visible",
                arm_b="pilot_only",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
            "radar_only_minus_both_masked": _summarize_contrast(
                valid,
                arm_a="radar_only",
                arm_b="both_masked",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
            "both_visible_minus_radar_only": _summarize_contrast(
                valid,
                arm_a="both_visible",
                arm_b="radar_only",
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
            "interaction": _summarize_interaction(
                valid,
                resamples=e05.bootstrap_resamples,
                confidence=e05.bootstrap_confidence,
                seed=e05.bootstrap_seed,
            ),
        },
        "delivery_changed_cases": any_delivery_changed_cases,
    }


def run_e07(
    config: E07Config,
    *,
    repo_root: Path,
) -> E07RunResult:
    """Execute E07 (4,000 new rollouts for radar_only + pilot_only, paired with frozen E06)."""

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    e05_obs_records = read_e05_selection_observations_jsonl(
        repo_root / config.e05_observations_jsonl_relpath
    )
    frozen_e06, e06_archive_audit = _load_frozen_e06_arms(
        config,
        repo_root=repo_root,
        mapper=mapper,
        initial_belief=initial_belief,
        e05_obs_records=e05_obs_records,
    )

    all_cases: list[E07PairedCase] = []
    by_dl_rt: dict[str, dict[str, list[E07PairedCase]]] = {
        d.deadline_id: {rt.route_id: [] for rt in config.routes} for d in e05.deadlines
    }

    for deadline in e05.deadlines:
        for route in config.routes:
            for seed in e05.seeds:
                unit = evaluate_e07_unit(
                    config,
                    deadline,
                    route,
                    seed=seed,
                    frozen_entry=frozen_e06[(deadline.deadline_id, route.route_id, seed)],
                    prior=prior,
                    mapper=mapper,
                    initial_belief=initial_belief,
                )
                all_cases.append(unit)
                by_dl_rt[deadline.deadline_id][route.route_id].append(unit)

    deadline_summaries: dict[str, Any] = {}
    for d in e05.deadlines:
        deadline_summaries[d.deadline_id] = {
            "deadline_id": d.deadline_id,
            "label": d.label,
            "uav0_deadline_step": d.uav0_deadline_step,
            "uav1_deadline_step": d.uav1_deadline_step,
            "routes": {
                rt.route_id: _summarize_e07_route(config, rt, by_dl_rt[d.deadline_id][rt.route_id])
                for rt in config.routes
            },
        }

    # Unique delivery-changed worlds across deadlines (same seed in deadline_5 & 7 = 1 world)
    unique_changed_worlds = sorted(
        {
            (c.route_id, c.seed)
            for c in all_cases
            if len({c.both_masked_J_team, c.radar_only_J_team, c.pilot_only_J_team, c.both_visible_J_team}) > 1
        }
    )

    # Audit the 4 natural missing-pilot worlds on detour
    missing_pilot_audit_rows = [
        {
            "case_id": c.case_id,
            "seed": c.seed,
            "deadline_id": c.deadline_id,
            "pilot_obs_received": c.step0_pilot_obs_received,
            "radar_obs_received": c.step0_target_radar_obs_received,
            "radar_only_used_ids": c.radar_only_selector_used_obs_ids,
            "pilot_only_used_ids": c.pilot_only_selector_used_obs_ids,
            "all_four_chose_P": (
                c.both_masked_chosen_label
                == c.radar_only_chosen_label
                == c.pilot_only_chosen_label
                == c.both_visible_chosen_label
                == "P"
            ),
        }
        for c in all_cases
        if c.route_id == "detour" and c.seed in config.natural_missing_pilot_seeds_detour
    ]

    valid_total = sum(1 for c in all_cases if c.status == "ok")
    max_world_diff = max((c.exogenous_world_max_diff_new_arms for c in all_cases), default=0.0)
    max_pre_e_diff = max((c.pre_selection_energy_max_diff_j for c in all_cases), default=0.0)
    all_pre_ok = all(c.pre_selection_all_arms_identical for c in all_cases)
    all_same_sel_ok = all(c.same_selection_pairs_all_exact for c in all_cases)
    max_same_sel_diff = max((c.same_selection_pairs_max_diff for c in all_cases), default=0.0)
    all_local_align = all(
        c.radar_only_target_align_local_radar_used
        and c.radar_only_other_align_local_radar_used
        and c.pilot_only_target_align_local_radar_used
        and c.pilot_only_other_align_local_radar_used
        for c in all_cases
    )

    summary: dict[str, Any] = {
        "task_version": config.task_version,
        "experiment_id": config.experiment_id,
        "status": "completed" if valid_total == len(all_cases) else "completed_with_failures",
        "code_sha": _git_head_sha(repo_root),
        "working_tree_dirty": _git_is_dirty(repo_root),
        "config_relpath": config.config_relpath,
        "config_sha256": config.config_sha256,
        "arm_provenance": {
            "both_masked": f"reused_from_frozen_E06:{config.e06_baseline_commit}",
            "both_visible": f"reused_from_frozen_E06:{config.e06_baseline_commit}",
            "radar_only": "newly_executed_in_E07",
            "pilot_only": "newly_executed_in_E07",
            "e05_public_observations_commit": config.e05_baseline_commit,
        },
        "environment": _environment_metadata(),
        "seeds": {"start": e05.seeds[0], "end": e05.seeds[-1], "count": len(e05.seeds)},
        "bootstrap": {
            "resamples": e05.bootstrap_resamples,
            "confidence_level": e05.bootstrap_confidence,
            "seed": e05.bootstrap_seed,
        },
        "sample_counts": {
            "total_four_arm_units": len(all_cases),
            "valid_units": valid_total,
            "failed_units": len(all_cases) - valid_total,
            "new_rollouts_executed": len(all_cases) * 2,
            "reused_frozen_e06_rollouts": len(all_cases) * 2,
            "unique_delivery_changed_route_worlds": [
                {"route_id": rid, "seed": s} for rid, s in unique_changed_worlds
            ],
        },
        "verifications": {
            "frozen_e06_archive_audit": e06_archive_audit,
            "pre_selection_identity_all_four_arms": {
                "matched": bool(all_pre_ok),
                "max_energy_diff_j": float(max_pre_e_diff),
            },
            "exogenous_world_aligned_new_arms": {
                "matched": bool(max_world_diff <= 1e-12),
                "max_abs_diff": float(max_world_diff),
            },
            "same_selection_outcome_and_energy_all_four_arms": {
                "all_exact": bool(all_same_sel_ok),
                "max_abs_diff": float(max_same_sel_diff),
            },
            "new_arms_local_same_frame_alignment_active": {
                "all_used_local_same_frame_radar": bool(all_local_align),
            },
            "natural_missing_pilot_worlds_audit": {
                "checked_rows": len(missing_pilot_audit_rows),
                "all_missing_pilot_and_chose_P": all(
                    (not item["pilot_obs_received"])
                    and item["radar_obs_received"]
                    and item["pilot_only_used_ids"] == ""
                    and item["all_four_chose_P"]
                    for item in missing_pilot_audit_rows
                ),
                "details": missing_pilot_audit_rows,
            },
        },
        "primary_deadline_id": config.primary_deadline_id,
        "primary_route_id": config.primary_route_id,
        "deadlines": deadline_summaries,
    }

    return E07RunResult(config=config, cases=tuple(all_cases), summary=summary)


def verify_e07_offline_replay(
    config: E07Config,
    e07_paired_csv_path: str | Path,
    e05_observations_jsonl_path: str | Path,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Offline replay of all 2,000 ``radar_only`` and 2,000 ``pilot_only`` selections from frozen E05 JSONL."""

    e05 = config.e05_config
    prior = MapPrior.from_mission(e05.base_scenario)
    mapper = SpatiotemporalBeliefMap(prior)
    initial_belief = mapper.initial_belief()

    obs_records = read_e05_selection_observations_jsonl(e05_observations_jsonl_path)
    with Path(e07_paired_csv_path).open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))

    target_subject = format_buoy_subject(e05.target_buoy_id)
    fk_mismatches: list[str] = []
    seen_ids: set[str] = set()
    arm_reports: dict[str, dict[str, Any]] = {}

    for arm_id, mask_radar, mask_pilot in (
        ("radar_only", False, True),
        ("pilot_only", True, False),
    ):
        score_max = 0.0
        base_max = 0.0
        innov_max = 0.0
        sel_mm: list[str] = []
        used_mm: list[str] = []
        masked_mm: list[str] = []
        leaks = 0

        for row in csv_rows:
            cid = row["case_id"]
            if arm_id == "radar_only":
                if cid in seen_ids:
                    fk_mismatches.append(f"dup:{cid}")
                    continue
                seen_ids.add(cid)
            key = row["e05_selection_record_key"]
            if key not in obs_records:
                if arm_id == "radar_only":
                    fk_mismatches.append(f"missing_fk:{cid}:{key}")
                continue
            rec = obs_records[key]
            if (
                int(rec["seed"]) != int(row["seed"])
                or str(rec["group_id"]) != str(row["route_id"])
                or row["deadline_id"] not in rec.get("deadlines", ())
            ):
                if arm_id == "radar_only":
                    fk_mismatches.append(f"fk_mismatch:{cid}:{key}")
                continue

            raw_obs = tuple(deserialize_public_observation(item) for item in rec["observations"])
            kept, masked_ids = mask_step0_target_observations(
                raw_obs,
                masked_observer_id="uav_0",
                masked_step=0,
                target_buoy_id=e05.target_buoy_id,
                mask_target_radar=mask_radar,
                mask_target_uplink_pilot=mask_pilot,
            )
            if mask_radar:
                leaks += sum(1 for o in kept if o.subject_id == target_subject)
            if mask_pilot:
                leaks += sum(
                    1
                    for o in kept
                    if o.layer is MapLayerKind.LINK and o.transmitter_id == e05.target_buoy_id
                )

            dec = select_service_cell_public(
                mapper,
                initial_belief,
                kept,
                target_buoy_id=e05.target_buoy_id,
                candidate_p=e05.candidate_p_cell,
                candidate_q=e05.candidate_q_cell,
                selection_time_s=e05.selection_time_s,
                predict_time_s=e05.uav1_collect_time_s,
            )
            p_base, _, p_innov = compute_probe_baseline_and_innovation(
                mapper,
                initial_belief,
                kept,
                target_buoy_id=e05.target_buoy_id,
                selection_time_s=e05.selection_time_s,
            )

            dp = abs(dec.score_p_db - float(row[f"{arm_id}_score_P_db"]))
            dq = abs(dec.score_q_db - float(row[f"{arm_id}_score_Q_db"]))
            score_max = max(score_max, dp, dq)
            if dec.chosen_label != row[f"{arm_id}_chosen_label"]:
                sel_mm.append(f"{cid}:{dec.chosen_label}!={row[f'{arm_id}_chosen_label']}")
            if ";".join(dec.used_observation_ids) != row[f"{arm_id}_selector_used_obs_ids"]:
                used_mm.append(f"{cid}")
            if ";".join(masked_ids) != row[f"{arm_id}_masked_obs_ids"]:
                masked_mm.append(f"{cid}")

            csv_base = _opt_float(row[f"{arm_id}_probe_baseline_at_pilot_db"])
            csv_innov = _opt_float(row[f"{arm_id}_pilot_innovation_db"])
            if (p_base is None) != (csv_base is None):
                sel_mm.append(f"{cid}:probe_base_null_mismatch")
            elif p_base is not None and csv_base is not None:
                base_max = max(base_max, abs(p_base - csv_base))
            if (p_innov is None) != (csv_innov is None):
                sel_mm.append(f"{cid}:pilot_innov_null_mismatch")
            elif p_innov is not None and csv_innov is not None:
                innov_max = max(innov_max, abs(p_innov - csv_innov))

        arm_reports[arm_id] = {
            "matched": (
                leaks == 0
                and len(sel_mm) == 0
                and len(used_mm) == 0
                and len(masked_mm) == 0
                and score_max <= float_tol
                and base_max <= float_tol
                and innov_max <= float_tol
            ),
            "rows_checked": len(csv_rows),
            "score_max_abs_diff_db": float(score_max),
            "probe_baseline_max_abs_diff_db": float(base_max),
            "pilot_innovation_max_abs_diff_db": float(innov_max),
            "selection_mismatch_count": len(sel_mm),
            "used_obs_id_mismatch_count": len(used_mm),
            "masked_obs_id_mismatch_count": len(masked_mm),
            "masked_layer_leak_count": int(leaks),
        }

    return {
        "matched": len(fk_mismatches) == 0 and all(r["matched"] for r in arm_reports.values()),
        "float_tolerance_db": float(float_tol),
        "foreign_key_mismatch_count": len(fk_mismatches),
        "foreign_key_mismatches_sample": fk_mismatches[:10],
        "arms": arm_reports,
    }


def compare_e07_runs(
    first: E07RunResult,
    second: E07RunResult,
    *,
    float_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify full 2,000-row CSV and recursive summary consistency across reruns."""

    row_mismatches: list[str] = []
    row_max_diff = 0.0
    if len(first.cases) != len(second.cases):
        row_mismatches.append(f"row_count:{len(first.cases)}!={len(second.cases)}")
    else:
        for left, right in zip(first.cases, second.cases, strict=True):
            for field in E07_PAIRED_CSV_FIELDS:
                lv = getattr(left, field)
                rv = getattr(right, field)
                if isinstance(lv, bool) or isinstance(rv, bool):
                    if lv != rv:
                        row_mismatches.append(f"{left.case_id}.{field}:{lv}!={rv}")
                elif isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                    diff = abs(float(lv) - float(rv))
                    row_max_diff = max(row_max_diff, diff)
                    if diff > float_tol or math.isnan(diff):
                        row_mismatches.append(f"{left.case_id}.{field}:{lv}!={rv}(diff={diff})")
                elif lv != rv:
                    row_mismatches.append(f"{left.case_id}.{field}:{lv!r}!={rv!r}")

    sum_mismatches: list[str] = []
    sum_max_diff = [0.0]
    _compare_nested(
        first.summary,
        second.summary,
        path="",
        float_tol=float_tol,
        skip_keys=frozenset({"rerun_consistency", "run_metadata", "offline_new_arms_replay"}),
        mismatches=sum_mismatches,
        max_diff=sum_max_diff,
    )
    return {
        "matched": len(row_mismatches) == 0 and len(sum_mismatches) == 0,
        "rows_checked": len(first.cases),
        "fields_per_row_checked": len(E07_PAIRED_CSV_FIELDS),
        "row_max_abs_diff": float(row_max_diff),
        "summary_max_abs_diff": float(sum_max_diff[0]),
        "row_mismatch_count": len(row_mismatches),
        "summary_mismatch_count": len(sum_mismatches),
        "row_mismatches_sample": row_mismatches[:10],
        "summary_mismatches_sample": sum_mismatches[:10],
    }


def write_e07_paired_csv(cases: Sequence[E07PairedCase], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(E07_PAIRED_CSV_FIELDS))
        writer.writeheader()
        for item in cases:
            writer.writerow(item.to_csv_row())


def write_e07_summary_json(summary: Mapping[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def render_e07_report_md(
    result: E07RunResult,
    *,
    reproduce_command: str,
    verify_command: str = (
        "python scripts/verify_e07_layer_ablation.py "
        "--config configs/scenarios/e07.yaml "
        "--paired-csv docs/experiments/results/E07/paired.csv"
    ),
    pytest_summary: str = "not_recorded_in_cli",
) -> str:
    """Render the Chinese E07 report strictly from observed data."""

    s = result.summary
    ver = s["verifications"]
    sc = s["sample_counts"]
    env_meta = s["environment"]
    boot = s["bootstrap"]
    rerun = s.get("rerun_consistency")
    offline = s.get("offline_new_arms_replay")

    d5_det = s["deadlines"]["deadline_5"]["routes"]["detour"]
    d5_dir = s["deadlines"]["deadline_5"]["routes"]["direct"]
    c_pm = d5_det["contrasts"]["pilot_only_minus_both_masked"]
    c_vp = d5_det["contrasts"]["both_visible_minus_pilot_only"]
    c_rm = d5_det["contrasts"]["radar_only_minus_both_masked"]
    c_vr = d5_det["contrasts"]["both_visible_minus_radar_only"]
    c_int = d5_det["contrasts"]["interaction"]

    d5_dir_pm = d5_dir["contrasts"]["pilot_only_minus_both_masked"]
    d5_dir_vp = d5_dir["contrasts"]["both_visible_minus_pilot_only"]
    d5_dir_rm = d5_dir["contrasts"]["radar_only_minus_both_masked"]

    pbd_det = d5_det["probe_baseline_diagnostics_when_pilot_present"]
    pbd_dir = d5_dir["probe_baseline_diagnostics_when_pilot_present"]

    lines: list[str] = [
        "# E07 实验报告：区分目标雷达和链路导频对服务选点的贡献",
        "",
        "## 1. 核心结论摘要",
        "",
        "### 测试内容",
        (
            f"在 E05-v1.1（公开观测 `{s['arm_provenance']['e05_public_observations_commit'][:7]}`）与 "
            f"E06（冻结结果 `{result.config.e06_baseline_commit[:7]}`）的相同物理参数、500 个独立世界（种子 `100..599`）、"
            f"两条固定路线（绕行 `detour`、直达 `direct`）和两档截止期（`deadline_5`、`deadline_7`）上，"
            f"构成完整 2×2 图层消融四组对照（共 `2,000` 个四组配对单元）："
            f"复用冻结 E06 的**两者均屏蔽**（`both_masked`）与**雷达和导频**（`both_visible`）两组（4,000 次历史执行），"
            f"新执行**仅雷达**（`radar_only`，仅屏蔽目标导频）与**仅导频**（`pilot_only`，仅屏蔽目标雷达）各 2,000 次（共 `4,000` 次新执行）。"
            f"所有组照常完成步 0 飞行与探测，采集阶段继续保留历史共享雷达与本机同帧雷达波束对准。"
        ),
        "",
        "### 主要发现（分别回答估计、选择与准时交付）",
        (
            f"- **仅雷达（`radar_only` vs `both_masked`）**：在两条路线、两档截止期的全部 `2,000` 个单元中，仅雷达组与两者均屏蔽组**完全相同**"
            f"（绕行改选 `{c_rm['selection_changed_count']}/500`、直达改选 `{d5_dir_rm['selection_changed_count']}/500`，"
            f"`Δ(score_P - score_Q)` 最大绝对差 `{c_rm['delta_score_diff_max_abs_db']:.3e} dB`，准时交付差均为 `0.0`）。"
            f"**公式解释**：当前 16 s 选点器按 `score(c) = SNR_anchor(c) + E[r(c, 30s) | obs]` 计算 P、Q 分数；"
            f"雷达仅更新浮标位置后验 `belief.buoys`，不触发 `SpatiotemporalBeliefMap._fuse_link`，"
            f"因此目标链路残差均值在 P、Q 均恒保持先验 `0.0 dB`，且 P、Q 距锚点同为 500 m 使 `SNR_anchor(P) == SNR_anchor(Q)`，平局固定选 P。"
        ),
        (
            f"- **仅导频单独效应（`pilot_only − both_masked`，主场景截止步 5 · 绕行）**："
            f"改选服务点 **`{c_pm['selection_changed_count']}/500`**（{_fmt_pct(c_pm['selection_changed_rate'])}），"
            f"改变准时交付 **`{c_pm['delivery_changed_count']}`** 次（胜/平/负 = `{c_pm['win_tie_loss_team']['arm_a_wins']} / {c_pm['win_tie_loss_team']['ties']} / {c_pm['win_tie_loss_team']['arm_a_losses']}`），"
            f"全队 `ΔJ_team = {_fmt_num(c_pm['delta_J_team']['mean'], 4, signed=True)}` "
            f"（95% CI `[{_fmt_num(c_pm['delta_J_team']['ci_low'], 4, signed=True)}, {_fmt_num(c_pm['delta_J_team']['ci_high'], 4, signed=True)}]`），"
            f"目标采集 SNR 配对差 `{_fmt_num(c_pm['delta_target_collect_snr_db']['mean'], 4, signed=True)} dB` "
            f"（95% CI `[{_fmt_num(c_pm['delta_target_collect_snr_db']['ci_low'], 4, signed=True)}, {_fmt_num(c_pm['delta_target_collect_snr_db']['ci_high'], 4, signed=True)}]`）。"
            f"直达路线改选 `{d5_dir_pm['selection_changed_count']}/500`，改变交付 `{d5_dir_pm['delivery_changed_count']}` 次。"
        ),
        (
            f"- **已有导频时雷达的增量效应（`both_visible − pilot_only`，主场景截止步 5 · 绕行）**："
            f"雷达更新 10 s 浮标位置后，确实改变了 12 s 探测点传播基线与导频新息（绕行探测点基线最大变化 "
            f"`{pbd_det['baseline_shift_vis_minus_pilot_max_abs_db']:.6f} dB`，直达 `{pbd_dir['baseline_shift_vis_minus_pilot_max_abs_db']:.6f} dB`），"
            f"从而使 30 s 的 `P−Q` 预测分差产生最大 `{c_vp['delta_score_diff_max_abs_db']:.6f} dB`（直达 `{d5_dir_vp['delta_score_diff_max_abs_db']:.6f} dB`）的微小校正；"
            f"在绕行路线中仅改变选点 **`{c_vp['selection_changed_count']}/500`** 次、改变准时交付 **`{c_vp['delivery_changed_count']}`** 次"
            f"（`ΔJ_team = {_fmt_num(c_vp['delta_J_team']['mean'], 4, signed=True)}` 95% CI "
            f"`[{_fmt_num(c_vp['delta_J_team']['ci_low'], 4, signed=True)}, {_fmt_num(c_vp['delta_J_team']['ci_high'], 4, signed=True)}]`），"
            f"直达路线改变选点 **`{d5_dir_vp['selection_changed_count']}/500`** 次、改变交付 **`{d5_dir_vp['delivery_changed_count']}`** 次。"
        ),
        (
            f"- **交互项（`both_visible − pilot_only − radar_only + both_masked`，主场景绕行）**："
            f"`ΔJ_team = {_fmt_num(c_int['delta_J_team']['mean'], 4, signed=True)}` "
            f"（95% CI `[{_fmt_num(c_int['delta_J_team']['ci_low'], 4, signed=True)}, {_fmt_num(c_int['delta_J_team']['ci_high'], 4, signed=True)}]`），"
            f"非零交付世界数 `{c_int['nonzero_team_worlds']}`，`Δ(score_P - score_Q)` 交互最大绝对差 `{c_int['delta_score_diff_max_abs_db']:.6f} dB`。"
            f"可见在当前 16 s 选点规则下，**服务点改派几乎完全由链路导频驱动**；目标雷达仅通过微调 12 s 探测点传播基线对极少数临界世界产生弱交互校正。"
        ),
        "",
        "### 对应问题",
        (
            "本实验回应 R1 的图层归因问题（E07）：把 E06 观察到的 16 s 选点改派效应进一步拆解为"
            "链路导频单独贡献、目标雷达单独贡献以及两者在同化链条中的耦合交互贡献。"
        ),
        "",
        "### 证据边界",
        (
            "- 本实验仅衡量首帧目标雷达与目标导频经由 **16 s 岸站选点器** 产生的效应；所有四组在采集阶段均保留历史共享雷达与本机同帧雷达波束对准，因此采集对准层面的雷达贡献不由本轮估计（见 E04）。\n"
            "- 测风观测未进入 16 s 选点器，其潜在价值亦不在本轮估计范围内；风场仅通过相同外生过程影响推进能耗。\n"
            "- 结论受当前锚点基线 + 残差均值选点规则与高余量信道（屏蔽组已达 198.8 / 200 比特）约束；若未来选点器直接纳入浮标位置几何预测或处于低余量边缘信道，雷达对选点的权重可能改变。"
        ),
        "",
        "## 2. 数据来源、代码追溯与完整核验",
        "",
        "| 项目 | 记录值 |",
        "| --- | --- |",
        f"| 任务版本 | `{s['task_version']}` |",
        f"| 代码提交 SHA | `{s['code_sha']}`（working_tree_dirty=`{s['working_tree_dirty']}`） |",
        f"| E07 配置 | `{s['config_relpath']}`（SHA-256: `{s['config_sha256']}`） |",
        f"| 复用冻结组（`both_masked` / `both_visible`） | E06 冻结提交 `{result.config.e06_baseline_commit}`（4,000 次执行，按种子/路线/截止期核验关联） |",
        f"| 新执行组（`radar_only` / `pilot_only`） | 本次真实执行各 2,000 次（共 `4,000` 次新执行），外键关联 E05-v1.1 `{result.config.e05_baseline_commit}` |",
        f"| 样本与 Bootstrap | 500 独立世界（`100..599`）× 2 路线 × 2 截止期 = `2,000` 四组单元；共同索引重采样 `{boot['resamples']}` 次，seed `{boot['seed']}` |",
        f"| 运行环境 | Python `{env_meta['python_version']}`，NumPy `{env_meta['numpy_version']}`，PyYAML `{env_meta['pyyaml_version']}`，OS `{env_meta['platform']}` |",
        f"| 自动化测试 | `{pytest_summary}` |",
        f"| 实验复现命令 | `{reproduce_command}` |",
        f"| 离线核验命令 | `{verify_command}` |",
        "",
        "### 核验结果",
        "",
        "| 核验项 | 结果 | 关键数值 |",
        "| --- | --- | --- |",
        f"| E06 归档补强核验（52 列 E05 基线 + 2,000 外键绑定 + 屏蔽重放） | `{'PASS' if ver['frozen_e06_archive_audit']['all_verified'] else 'FAIL'}` | vis_rows=`{ver['frozen_e06_archive_audit']['visible_vs_e05_52col']['rows_matched']}/{ver['frozen_e06_archive_audit']['visible_vs_e05_52col']['rows_checked']}`, max_diff=`{ver['frozen_e06_archive_audit']['visible_vs_e05_52col']['max_abs_diff']:.3e}` |",
        f"| 四组选点前首帧观测与开销全同 | `{'PASS' if ver['pre_selection_identity_all_four_arms']['matched'] else 'FAIL'}` | max_energy_diff=`{ver['pre_selection_identity_all_four_arms']['max_energy_diff_j']:.3e} J` |",
        f"| 新执行两组步末外生世界对齐（16..128 s） | `{'PASS' if ver['exogenous_world_aligned_new_arms']['matched'] else 'FAIL'}` | max_abs_diff=`{ver['exogenous_world_aligned_new_arms']['max_abs_diff']:.3e}` |",
        f"| 同路线同选点四组逐包结果与能耗完全一致 | `{'PASS' if ver['same_selection_outcome_and_energy_all_four_arms']['all_exact'] else 'FAIL'}` | max_abs_diff=`{ver['same_selection_outcome_and_energy_all_four_arms']['max_abs_diff']:.3e}` |",
        f"| 采集阶段本机同帧雷达波束对准保持启用 | `{'PASS' if ver['new_arms_local_same_frame_alignment_active']['all_used_local_same_frame_radar'] else 'FAIL'}` | 全部 4,000 次新执行均启用本机同帧雷达对准 |",
        f"| 4 个自然缺导频世界（132/150/547/584，绕行 8 行）核对 | `{'PASS' if ver['natural_missing_pilot_worlds_audit']['all_missing_pilot_and_chose_P'] else 'FAIL'}` | 均无导频、保留雷达、`pilot_only` 输入为空、四组均选 P |",
    ]
    if offline is not None:
        ro_off = offline["arms"]["radar_only"]
        po_off = offline["arms"]["pilot_only"]
        lines.append(
            f"| 新两组离线公开观测重放（仅读 E05 JSONL） | `{'PASS' if offline['matched'] else 'FAIL'}` | "
            f"fk_mm=`{offline['foreign_key_mismatch_count']}`, "
            f"radar_only_max=`{ro_off['score_max_abs_diff_db']:.3e}`, pilot_only_max=`{po_off['score_max_abs_diff_db']:.3e}`, "
            f"base_max=`{po_off['probe_baseline_max_abs_diff_db']:.3e}`, leaks=`{ro_off['masked_layer_leak_count'] + po_off['masked_layer_leak_count']}` |"
        )
    if rerun is not None:
        lines.append(
            f"| 二次正式复跑一致性（2,000 行全字段 + 全摘要） | `{'PASS' if rerun['matched'] else 'FAIL'}` | "
            f"rows={rerun['rows_checked']}x{rerun['fields_per_row_checked']}, "
            f"row_max_diff=`{rerun['row_max_abs_diff']:.3e}`, summary_max_diff=`{rerun['summary_max_abs_diff']:.3e}` |"
        )

    lines.extend(["", "## 3. 五项预指定配对对比（按截止期与路线分列）", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 对比项 | `ΔJ_team` (95% CI) | `ΔJ_target` / `ΔJ_other` | 改选次数 | `Δ(score_P−Q)` 最大差 (dB) | `ΔSNR` 均值 (95% CI, dB) | 0 dB 跨门限 (+/−) | 交付胜/平/负 |",
            "| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    contrast_labels = (
        ("pilot_only_minus_both_masked", "仅导频 − 两者屏蔽"),
        ("both_visible_minus_pilot_only", "两者可见 − 仅导频"),
        ("radar_only_minus_both_masked", "仅雷达 − 两者屏蔽"),
        ("both_visible_minus_radar_only", "两者可见 − 仅雷达"),
    )
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for ckey, clabel in contrast_labels:
                c = rs["contrasts"][ckey]
                jt = c["delta_J_team"]
                snr = c["delta_target_collect_snr_db"]
                tc = c["threshold_crossings_0db"]
                w = c["win_tie_loss_team"]
                lines.append(
                    f"| {d.deadline_id} | `{rt.route_id}` | {clabel} | "
                    f"`{_fmt_num(jt['mean'], 3, signed=True)}` `[{_fmt_num(jt['ci_low'], 3, signed=True)}, {_fmt_num(jt['ci_high'], 3, signed=True)}]` | "
                    f"`{_fmt_num(c['delta_J_target']['mean'], 3, signed=True)}` / `{_fmt_num(c['delta_J_other']['mean'], 3, signed=True)}` | "
                    f"`{c['selection_changed_count']}` | `{c['delta_score_diff_max_abs_db']:.6f}` | "
                    f"`{_fmt_num(snr['mean'], 4, signed=True)}` `[{_fmt_num(snr['ci_low'], 4, signed=True)}, {_fmt_num(snr['ci_high'], 4, signed=True)}]` | "
                    f"`+{tc['fail_to_pass']} / -{tc['pass_to_fail']}` | "
                    f"`{w['arm_a_wins']} / {w['ties']} / {w['arm_a_losses']}` |"
                )
            ci = rs["contrasts"]["interaction"]
            it = ci["delta_J_team"]
            isnr = ci["delta_target_collect_snr_db"]
            lines.append(
                f"| {d.deadline_id} | `{rt.route_id}` | **配对交互项** | "
                f"`{_fmt_num(it['mean'], 3, signed=True)}` `[{_fmt_num(it['ci_low'], 3, signed=True)}, {_fmt_num(it['ci_high'], 3, signed=True)}]` | "
                f"`{_fmt_num(ci['delta_J_target']['mean'], 3, signed=True)}` / `{_fmt_num(ci['delta_J_other']['mean'], 3, signed=True)}` | "
                f"— | `{ci['delta_score_diff_max_abs_db']:.6f}` | "
                f"`{_fmt_num(isnr['mean'], 4, signed=True)}` `[{_fmt_num(isnr['ci_low'], 4, signed=True)}, {_fmt_num(isnr['ci_high'], 4, signed=True)}]` | "
                f"— | `+{ci['positive_team_worlds']} / -{ci['negative_team_worlds']}` (非零 `{ci['nonzero_team_worlds']}`) |"
            )

    lines.extend(["", "## 4. 四组原值表现、选点分布与分项能耗", ""])
    lines.extend(
        [
            "| 截止期 | 路线 | 组别 | 全队均分（距 200 余量） | 二号机送达率 | 选 P / Q | 目标采集均 SNR (dB) | 推进能耗 (J) | 全窗总能耗 (J) | 活跃 / 等待 (J) |",
            "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
        ]
    )
    arm_cn = {
        "both_masked": "两者均屏蔽 (E06)",
        "radar_only": "仅雷达 (E07)",
        "pilot_only": "仅导频 (E07)",
        "both_visible": "雷达和导频 (E06)",
    }
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            rs = ds["routes"][rt.route_id]
            for arm in E07_ALL_ARMS:
                a = rs["arms"][arm]
                em = a["energy_mean_j"]
                lines.append(
                    f"| {d.deadline_id} | `{rt.route_id}` | {arm_cn[arm]} | "
                    f"`{_fmt_num(a['mean_J_team'], 2)}` (`{_fmt_num(a['headroom_to_200_bits'], 2)}`) | "
                    f"`{_fmt_pct(a['target_delivery_rate'])}` ({a['target_delivered_count']}/500) | "
                    f"`{a['chosen_P_count']} / {a['chosen_Q_count']}` | "
                    f"`{_fmt_num(a['target_collect_snr_mean_db'], 4)}` | "
                    f"`{_fmt_num(em['team_propulsion_j'], 2)}` | `{_fmt_num(em['team_total_energy_j'], 2)}` | "
                    f"`{_fmt_num(em['team_active_energy_j'], 2)}` / `{_fmt_num(em['team_waiting_energy_j'], 2)}` |"
                )

    lines.extend(["", "## 5. 改变准时交付的独立世界明细", ""])
    unique_w = sc["unique_delivery_changed_route_worlds"]
    lines.append(
        f"注：两档截止期共用同一批世界，重复出现的同一种子计为同一世界。本批共有 **`{len(unique_w)}`** 个独立的（路线，世界种子）在四组间出现准时交付差异。"
    )
    lines.extend(
        [
            "",
            "| 路线 | 种子 | 截止期 | 两者均屏蔽（选点/采集SNR/到岸） | 仅雷达 | 仅导频 | 雷达和导频 |",
            "| --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    any_chg = False
    for d in result.config.e05_config.deadlines:
        ds = s["deadlines"][d.deadline_id]
        for rt in result.config.routes:
            for item in ds["routes"][rt.route_id]["delivery_changed_cases"]:
                any_chg = True
                cells = []
                for arm in E07_ALL_ARMS:
                    ad = item["arms"][arm]
                    status_txt = (
                        f"到岸步{ad['target_delivery_step']}({ad['target_delivery_complete_time_s']:.1f}s)"
                        if ad["target_delivered_on_time"]
                        else "过期"
                    )
                    cells.append(
                        f"`{ad['chosen_label']}` / `{_fmt_num(ad['target_collect_snr_db'], 2)} dB` / {status_txt}"
                    )
                lines.append(
                    f"| `{item['route_id']}` | `{item['seed']}` | `{item['deadline_id']}` | "
                    + " | ".join(cells)
                    + " |"
                )
    if not any_chg:
        lines.append("| — | — | — | 无差异世界 | — | — | — |")

    lines.extend(
        [
            "",
            "## 6. 产物清单",
            "",
            "- `docs/experiments/results/E07/report.md`：本实验报告（E07-v1）。",
            "- `docs/experiments/results/E07/summary.json`：四组原值、五项预指定配对对比、95% Bootstrap 区间、基线核验与复跑校验结果。",
            f"- `docs/experiments/results/E07/paired.csv`：共 `{len(result.cases)}` 行四组配对明细（500 种子 × 2 路线 × 2 截止期，{len(E07_PAIRED_CSV_FIELDS)} 列），含 E05-v1.1 外键、探测点预测基线与导频新息、四组选点/采集/到岸与分项能耗。",
            "",
        ]
    )
    return "\n".join(lines)
