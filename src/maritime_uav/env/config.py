"""Configuration schema and YAML loader for event-driven multi-UAV missions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from maritime_uav.core.errors import ConfigError
from maritime_uav.core.types import DemandCue, Point2D
from maritime_uav.physics.links import LinkClassParameters
from maritime_uav.physics.propulsion import RotorParameters, derive_hover_parameters
from maritime_uav.physics.world import BuoySpec


@dataclass(frozen=True, slots=True)
class UAVSpec:
    """Initial continuous-space configuration for one UAV."""

    uav_id: str
    start_point: Point2D
    fallback_point: Point2D
    battery_capacity_j: float = 1_200_000.0
    cache_capacity_packets: int = 4
    fallback_action_kind: str = "service_collect"
    fallback_buoy_id: str | None = None


@dataclass(frozen=True, slots=True)
class PacketSpec:
    """One work-order packet released at ``release_time_s`` with absolute deadline."""

    packet_id: str
    round_index: int
    source_buoy_id: str
    size_bits: int
    importance: float
    release_time_s: float
    deadline_time_s: float


@dataclass(frozen=True, slots=True)
class EventMissionConfig:
    """Complete parameterized configuration for continuous-waypoint event-driven missions.

    All timing boundaries (release times, command lead time, control delays,
    deadlines, horizon) are explicit configuration parameters; no fixed 16 s or
    17 s timestamps are hardcoded.
    """

    scenario_id: str
    description: str
    # Spatial domain & decoupled grids
    origin_x_m: float
    origin_y_m: float
    domain_width_m: float
    domain_height_m: float
    physics_support_step_m: float
    map_cell_size_m: float
    altitude_m: float
    shore_xy: Point2D
    shore_antenna_height_m: float
    buoy_antenna_height_m: float
    # Vehicles, buoys, candidate service points, orders, public cues
    uavs: tuple[UAVSpec, ...]
    buoys: tuple[BuoySpec, ...]
    buoy_service_points: dict[str, tuple[Point2D, ...]]
    packets: tuple[PacketSpec, ...]
    demand_cues: tuple[DemandCue, ...]
    # Motion, sensing, communication, and control timing parameters
    horizon_end_s: float
    ground_speed_mps: float
    max_physics_dt_s: float
    sense_duration_s: float
    radar_sample_offset_s: float
    pilot_duration_s: float
    effective_bit_rate_bps: float
    snr_threshold_db: float
    radar_max_slant_range_m: float
    radar_min_horizontal_m: float
    service_max_range_m: float
    shore_upload_max_range_m: float
    uplink_summary_delay_s: float
    downlink_command_delay_s: float
    control_summary_duration_s: float
    hold_step_s: float
    # Power & noise parameters
    rotor: RotorParameters
    sensor_power_w: float
    comm_device_power_w: float
    uav_rf_power_w: float
    buoy_tx_power_w: float
    wind_mean_east_mps: float
    wind_mean_north_mps: float
    wind_sigma_mps: float
    wind_length_m: float
    wind_tau_s: float
    wind_noise_mps: float
    radar_range_noise_m: float
    radar_azimuth_noise_rad: float
    pilot_noise_db: float
    buoy_to_uav: LinkClassParameters
    uav_to_shore: LinkClassParameters
    link_min_distance_m: float
    link_max_distance_m: float
    # Explicit command lead time (t_lock = t_decision + command_lead_time_s)
    # Allows positive downlink_command_delay_s <= command_lead_time_s to arrive on time.
    command_lead_time_s: float = 0.0
    # Candidate screening parameters
    max_candidates: int = 12
    reserved_probe_slots: int = 2
    max_decisions: int = 40

    def physics_support_points(self) -> tuple[tuple[float, float], ...]:
        """Fixed physical support lattice independent of ``map_cell_size_m``."""

        step = self.physics_support_step_m
        cols = max(1, math.ceil(self.domain_width_m / step))
        rows = max(1, math.ceil(self.domain_height_m / step))
        pts: list[tuple[float, float]] = []
        for r in range(rows):
            for c in range(cols):
                x = self.origin_x_m + (c + 0.5) * step
                y = self.origin_y_m - (r + 0.5) * step
                pts.append((x, y))
        return tuple(pts)

    def validate(self) -> None:
        if self.domain_width_m <= 0.0 or self.domain_height_m <= 0.0:
            raise ConfigError("domain dimensions must be positive")
        if self.physics_support_step_m <= 0.0 or self.map_cell_size_m <= 0.0:
            raise ConfigError("grid steps must be positive")
        if self.ground_speed_mps <= 0.0 or self.horizon_end_s <= 0.0:
            raise ConfigError("ground_speed_mps and horizon_end_s must be positive")
        if self.uplink_summary_delay_s < 0.0 or self.downlink_command_delay_s < 0.0:
            raise ConfigError("control message delays must be non-negative")
        if self.command_lead_time_s < 0.0:
            raise ConfigError("command_lead_time_s must be non-negative")
        if not self.uavs or not self.buoys:
            raise ConfigError("scenario requires at least one UAV and one buoy")
        if self.max_candidates < 1:
            raise ConfigError("max_candidates must be >= 1")
        buoy_ids = {b.buoy_id for b in self.buoys}
        for pkt in self.packets:
            if pkt.source_buoy_id not in buoy_ids:
                raise ConfigError(f"packet {pkt.packet_id} references unknown buoy {pkt.source_buoy_id}")
            if pkt.deadline_time_s < pkt.release_time_s:
                raise ConfigError(f"packet {pkt.packet_id} deadline precedes release")
            if pkt.size_bits <= 0 or pkt.importance < 0.0:
                raise ConfigError(f"packet {pkt.packet_id} has invalid size or importance")


def _link_params(raw: dict[str, Any]) -> LinkClassParameters:
    return LinkClassParameters(
        frequency_hz=float(raw["frequency_hz"]),
        bandwidth_hz=float(raw["bandwidth_hz"]),
        tx_power_dbm=float(raw["tx_power_dbm"]),
        tx_gain_dbi=float(raw["tx_gain_dbi"]),
        rx_gain_dbi=float(raw["rx_gain_dbi"]),
        noise_figure_db=float(raw["noise_figure_db"]),
        temperature_k=float(raw["temperature_k"]),
        beta_rad=math.radians(float(raw["beta_deg"])),
        attenuation_max_db=float(raw["attenuation_max_db"]),
        other_loss_db=float(raw["other_loss_db"]),
        residual_sigma_db=float(raw["residual_sigma_db"]),
        residual_length_m=float(raw["residual_length_m"]),
        residual_tau_s=float(raw["residual_tau_s"]),
    )


def _rotor_params(raw: dict[str, Any]) -> RotorParameters:
    p0, pi, v0 = derive_hover_parameters(
        weight_n=float(raw["weight_n"]),
        profile_drag_coefficient=float(raw["profile_drag_coefficient"]),
        induced_correction=float(raw["induced_correction"]),
        air_density_kgpm3=float(raw["air_density_kgpm3"]),
        solidity=float(raw["solidity"]),
        disk_area_m2=float(raw["disk_area_m2"]),
        tip_speed_mps=float(raw["tip_speed_mps"]),
    )
    return RotorParameters(
        profile_power_w=p0,
        induced_power_w=pi,
        tip_speed_mps=float(raw["tip_speed_mps"]),
        induced_velocity_mps=v0,
        fuselage_drag_ratio=float(raw["fuselage_drag_ratio"]),
        air_density_kgpm3=float(raw["air_density_kgpm3"]),
        solidity=float(raw["solidity"]),
        disk_area_m2=float(raw["disk_area_m2"]),
    )


def load_event_mission_config(path: str | Path) -> EventMissionConfig:
    """Load and validate an ``EventMissionConfig`` YAML file."""

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"invalid YAML config in {path}")
    domain = raw["domain"]
    timing = raw["timing"]
    radio = raw["radio"]
    wind = raw["wind"]
    power = raw["power"]
    noise = raw["noise"]
    screening = raw.get("screening", {})

    uavs = tuple(
        UAVSpec(
            uav_id=str(u["uav_id"]),
            start_point=Point2D(float(u["start_xy"][0]), float(u["start_xy"][1])),
            fallback_point=Point2D(float(u["fallback_xy"][0]), float(u["fallback_xy"][1])),
            battery_capacity_j=float(u.get("battery_capacity_j", 1_200_000.0)),
            cache_capacity_packets=int(u.get("cache_capacity_packets", 4)),
            fallback_action_kind=str(u.get("fallback_action_kind", "service_collect")),
            fallback_buoy_id=(
                None if u.get("fallback_buoy_id") is None else str(u["fallback_buoy_id"])
            ),
        )
        for u in raw["uavs"]
    )
    buoys = tuple(
        BuoySpec(
            buoy_id=str(b["buoy_id"]),
            anchor_x_m=float(b["anchor_xy"][0]),
            anchor_y_m=float(b["anchor_xy"][1]),
            radius_m=float(b["radius_m"]),
            sigma_m=float(b["sigma_m"]),
            tau_s=float(b["tau_s"]),
            initial_energy_j=float(b.get("initial_energy_j", 5000.0)),
            initial_latent_m=(
                None
                if b.get("initial_latent_m") is None
                else (float(b["initial_latent_m"][0]), float(b["initial_latent_m"][1]))
            ),
        )
        for b in raw["buoys"]
    )
    buoy_service_points = {
        str(bid): tuple(Point2D(float(pt[0]), float(pt[1])) for pt in pts)
        for bid, pts in raw["buoy_service_points"].items()
    }
    packets = tuple(
        PacketSpec(
            packet_id=str(p["packet_id"]),
            round_index=int(p["round_index"]),
            source_buoy_id=str(p["source_buoy_id"]),
            size_bits=int(p["size_bits"]),
            importance=float(p["importance"]),
            release_time_s=float(p["release_time_s"]),
            deadline_time_s=float(p["deadline_time_s"]),
        )
        for p in raw["packets"]
    )
    demand_cues = tuple(
        DemandCue(
            cue_id=str(c["cue_id"]),
            round_index=int(c["round_index"]),
            buoy_id=str(c["buoy_id"]),
            candidate_service_points=tuple(
                Point2D(float(pt[0]), float(pt[1])) for pt in c["candidate_service_points"]
            ),
            expected_release_time_s=float(c["expected_release_time_s"]),
            expected_deadline_time_s=float(c["expected_deadline_time_s"]),
            priority_hint=float(c.get("priority_hint", 1.0)),
        )
        for c in raw.get("demand_cues", ())
    )

    cfg = EventMissionConfig(
        scenario_id=str(raw["scenario_id"]),
        description=str(raw.get("description", "")),
        origin_x_m=float(domain["origin_xy"][0]),
        origin_y_m=float(domain["origin_xy"][1]),
        domain_width_m=float(domain["width_m"]),
        domain_height_m=float(domain["height_m"]),
        physics_support_step_m=float(domain["physics_support_step_m"]),
        map_cell_size_m=float(domain["map_cell_size_m"]),
        altitude_m=float(domain["altitude_m"]),
        shore_xy=Point2D(float(domain["shore_xy"][0]), float(domain["shore_xy"][1])),
        shore_antenna_height_m=float(domain["shore_antenna_height_m"]),
        buoy_antenna_height_m=float(domain["buoy_antenna_height_m"]),
        uavs=uavs,
        buoys=buoys,
        buoy_service_points=buoy_service_points,
        packets=packets,
        demand_cues=demand_cues,
        horizon_end_s=float(timing["horizon_end_s"]),
        ground_speed_mps=float(timing["ground_speed_mps"]),
        max_physics_dt_s=float(timing.get("max_physics_dt_s", 1.0)),
        sense_duration_s=float(timing["sense_duration_s"]),
        radar_sample_offset_s=float(timing.get("radar_sample_offset_s", 1.0)),
        pilot_duration_s=float(timing["pilot_duration_s"]),
        effective_bit_rate_bps=float(timing["effective_bit_rate_bps"]),
        snr_threshold_db=float(radio["snr_threshold_db"]),
        radar_max_slant_range_m=float(radio["radar_max_slant_range_m"]),
        radar_min_horizontal_m=float(radio["radar_min_horizontal_m"]),
        service_max_range_m=float(radio["service_max_range_m"]),
        shore_upload_max_range_m=float(radio["shore_upload_max_range_m"]),
        uplink_summary_delay_s=float(timing["uplink_summary_delay_s"]),
        downlink_command_delay_s=float(timing["downlink_command_delay_s"]),
        control_summary_duration_s=float(timing.get("control_summary_duration_s", 0.5)),
        hold_step_s=float(timing.get("hold_step_s", 10.0)),
        rotor=_rotor_params(power["rotor"]),
        sensor_power_w=float(power["sensor_power_w"]),
        comm_device_power_w=float(power["comm_device_power_w"]),
        uav_rf_power_w=float(power["uav_rf_power_w"]),
        buoy_tx_power_w=float(power["buoy_tx_power_w"]),
        wind_mean_east_mps=float(wind["mean_east_mps"]),
        wind_mean_north_mps=float(wind["mean_north_mps"]),
        wind_sigma_mps=float(wind["sigma_mps"]),
        wind_length_m=float(wind["length_m"]),
        wind_tau_s=float(wind["tau_s"]),
        wind_noise_mps=float(noise["wind_noise_mps"]),
        radar_range_noise_m=float(noise["radar_range_noise_m"]),
        radar_azimuth_noise_rad=float(noise["radar_azimuth_noise_rad"]),
        pilot_noise_db=float(noise["pilot_noise_db"]),
        buoy_to_uav=_link_params(radio["buoy_to_uav"]),
        uav_to_shore=_link_params(radio["uav_to_shore"]),
        link_min_distance_m=float(radio["link_min_distance_m"]),
        link_max_distance_m=float(radio["link_max_distance_m"]),
        command_lead_time_s=float(timing.get("command_lead_time_s", 0.0)),
        max_candidates=int(screening.get("max_candidates", 12)),
        reserved_probe_slots=int(screening.get("reserved_probe_slots", 2)),
        max_decisions=int(timing.get("max_decisions", 40)),
    )
    cfg.validate()
    return cfg
