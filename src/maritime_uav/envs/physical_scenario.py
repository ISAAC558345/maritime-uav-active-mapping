"""Load one physical scenario.

Motion fields reuse the step-1 scenario checks. Physical numbers are required
here and are not filled from the unset research defaults in ``configs/base.yaml``.
Derived rotor quantities are computed from the literature inputs when that
source is selected, and are not also read from the file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from maritime_uav.core.types import CONFIRMED_MISSION_RISK_LIMIT, GridCoord
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.envs.scenario import MotionScenario, build_motion_scenario
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.propulsion import RotorParameters, derive_hover_parameters
from maritime_uav.physics.links import LinkClassParameters

ZENG_TABLE_SOURCE = "zeng_table_i_rounded_area"
DIRECT_ROTOR_SOURCE = "direct"


@dataclass(frozen=True, slots=True)
class BuoySpec:
    """One buoy identity, known anchor, and displacement parameters."""

    buoy_id: str
    anchor_x_m: float
    anchor_y_m: float
    radius_m: float
    sigma_m: float
    tau_s: float
    initial_latent_m: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class PhysicalScenario:
    """Grid motion plus the physical parameters for one executable scenario."""

    motion: MotionScenario
    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    altitude_m: float
    shore_antenna_height_m: float
    buoy_antenna_height_m: float
    ground_speed_mps: float
    sense_duration_s: float
    communicate_duration_s: float
    max_physics_dt_s: float
    max_airspeed_mps: float
    wind_mean_east_mps: float
    wind_mean_north_mps: float
    wind_sigma_mps: float
    wind_length_m: float
    wind_tau_s: float
    buoys: tuple[BuoySpec, ...]
    rotor: RotorParameters
    rotor_source: str
    link_min_distance_m: float
    link_max_distance_m: float
    buoy_to_uav: LinkClassParameters
    uav_to_shore: LinkClassParameters
    survivor_conditional_risk_limit: float | None = None
    prescribed_wind: tuple[tuple[GridCoord, float, float], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.motion, MotionScenario):
            raise PhysicalConfigError("motion must be a MotionScenario")
        _positive("physics.space.cell_size_m", self.cell_size_m)
        _finite("physics.space.origin_x_m", self.origin_x_m)
        _finite("physics.space.origin_y_m", self.origin_y_m)
        _positive("physics.space.altitude_m", self.altitude_m)
        _nonnegative("physics.space.shore_antenna_height_m", self.shore_antenna_height_m)
        _nonnegative("physics.space.buoy_antenna_height_m", self.buoy_antenna_height_m)
        _positive("physics.timing.ground_speed_mps", self.ground_speed_mps)
        _nonnegative("physics.timing.sense_duration_s", self.sense_duration_s)
        _nonnegative("physics.timing.communicate_duration_s", self.communicate_duration_s)
        _positive("physics.timing.max_physics_dt_s", self.max_physics_dt_s)
        _positive("physics.limits.max_airspeed_mps", self.max_airspeed_mps)
        _finite("physics.wind.mean_east_mps", self.wind_mean_east_mps)
        _finite("physics.wind.mean_north_mps", self.wind_mean_north_mps)
        _nonnegative("physics.wind.sigma_mps", self.wind_sigma_mps)
        _positive("physics.wind.length_m", self.wind_length_m)
        _positive("physics.wind.tau_s", self.wind_tau_s)
        _check_rotor(self.rotor)
        if self.rotor_source not in (ZENG_TABLE_SOURCE, DIRECT_ROTOR_SOURCE):
            raise PhysicalConfigError("physics.propulsion.source is not recognized")
        _positive("physics.links.min_distance_m", self.link_min_distance_m)
        _positive("physics.links.max_distance_m", self.link_max_distance_m)
        if self.link_max_distance_m <= self.link_min_distance_m:
            raise PhysicalConfigError("physics.links.max_distance_m must exceed min_distance_m")
        _check_link("physics.links.buoy_to_uav", self.buoy_to_uav)
        _check_link("physics.links.uav_to_shore", self.uav_to_shore)
        if not self.buoys:
            raise PhysicalConfigError("physics.buoys.items must name at least one buoy")
        seen: set[str] = set()
        for buoy in self.buoys:
            if type(buoy.buoy_id) is not str or not buoy.buoy_id:
                raise PhysicalConfigError("buoy id must be a non-empty string")
            if buoy.buoy_id in seen:
                raise PhysicalConfigError(f"duplicate buoy id: {buoy.buoy_id}")
            seen.add(buoy.buoy_id)
            _finite(f"physics.buoys.{buoy.buoy_id}.anchor_x_m", buoy.anchor_x_m)
            _finite(f"physics.buoys.{buoy.buoy_id}.anchor_y_m", buoy.anchor_y_m)
            _nonnegative(f"physics.buoys.{buoy.buoy_id}.radius_m", buoy.radius_m)
            _nonnegative(f"physics.buoys.{buoy.buoy_id}.sigma_m", buoy.sigma_m)
            _positive(f"physics.buoys.{buoy.buoy_id}.tau_s", buoy.tau_s)
            if buoy.initial_latent_m is not None:
                if len(buoy.initial_latent_m) != 2:
                    raise PhysicalConfigError(f"physics.buoys.{buoy.buoy_id}.initial_latent_m must have two components")
                _finite(f"physics.buoys.{buoy.buoy_id}.initial_latent_m.east", buoy.initial_latent_m[0])
                _finite(f"physics.buoys.{buoy.buoy_id}.initial_latent_m.north", buoy.initial_latent_m[1])
        if self.survivor_conditional_risk_limit is not None:
            _positive(
                "physics.risk.survivor_conditional_risk_limit",
                self.survivor_conditional_risk_limit,
            )
            if self.survivor_conditional_risk_limit > 1.0:
                raise PhysicalConfigError(
                    "physics.risk.survivor_conditional_risk_limit must be at most 1"
                )
        _check_prescribed_wind(self)

    @property
    def mode(self) -> str:
        return "physical"

    @property
    def move_duration_s(self) -> float:
        """Move-phase duration derived only from cell size and ground speed."""

        return self.cell_size_m / self.ground_speed_mps

    @property
    def step_duration_s(self) -> float:
        return self.move_duration_s + self.sense_duration_s + self.communicate_duration_s


def load_physical_scenario(path: str | Path) -> PhysicalScenario:
    """Load and validate one physical scenario YAML file."""

    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PhysicalConfigError(f"cannot read physical scenario: {source}") from exc
    except yaml.YAMLError as exc:
        raise PhysicalConfigError(f"invalid YAML in {source.name}") from exc
    if not isinstance(raw, dict):
        raise PhysicalConfigError("physical scenario root must be a mapping")
    if raw.get("mode") != "physical":
        raise PhysicalConfigError("mode must be physical")
    return _scenario_from_document(raw)


def _scenario_from_document(raw: dict[str, Any]) -> PhysicalScenario:
    """Build a physical scenario from a document whose mode is already checked."""

    motion = build_motion_scenario(raw)
    space = _mapping(raw, "physics.space")
    timing = _mapping(raw, "physics.timing")
    limits = _mapping(raw, "physics.limits")
    wind = _mapping(raw, "physics.wind")
    cell_size = _real(space, "physics.space.cell_size_m", positive=True)
    origin_x = _real(space, "physics.space.origin_x_m")
    origin_y = _real(space, "physics.space.origin_y_m")
    altitude = _real(space, "physics.space.altitude_m", positive=True)
    return PhysicalScenario(
        motion=motion,
        origin_x_m=origin_x,
        origin_y_m=origin_y,
        cell_size_m=cell_size,
        altitude_m=altitude,
        shore_antenna_height_m=_real(space, "physics.space.shore_antenna_height_m", nonnegative=True),
        buoy_antenna_height_m=_real(space, "physics.space.buoy_antenna_height_m", nonnegative=True),
        ground_speed_mps=_real(timing, "physics.timing.ground_speed_mps", positive=True),
        sense_duration_s=_real(timing, "physics.timing.sense_duration_s", nonnegative=True),
        communicate_duration_s=_real(timing, "physics.timing.communicate_duration_s", nonnegative=True),
        max_physics_dt_s=_real(timing, "physics.timing.max_physics_dt_s", positive=True),
        max_airspeed_mps=_real(limits, "physics.limits.max_airspeed_mps", positive=True),
        wind_mean_east_mps=_real(wind, "physics.wind.mean_east_mps"),
        wind_mean_north_mps=_real(wind, "physics.wind.mean_north_mps"),
        wind_sigma_mps=_real(wind, "physics.wind.sigma_mps", nonnegative=True),
        wind_length_m=_real(wind, "physics.wind.length_m", positive=True),
        wind_tau_s=_real(wind, "physics.wind.tau_s", positive=True),
        buoys=_buoys(raw, motion, origin_x, origin_y, cell_size, altitude),
        rotor=_rotor(_mapping(raw, "physics.propulsion")),
        rotor_source=_source(_mapping(raw, "physics.propulsion")),
        link_min_distance_m=_real(_mapping(raw, "physics.links"), "physics.links.min_distance_m", positive=True),
        link_max_distance_m=_real(_mapping(raw, "physics.links"), "physics.links.max_distance_m", positive=True),
        buoy_to_uav=_link_class(_mapping(raw, "physics.links"), "buoy_to_uav"),
        uav_to_shore=_link_class(_mapping(raw, "physics.links"), "uav_to_shore"),
        survivor_conditional_risk_limit=_survivor(raw),
    )


def _buoys(
    document: dict[str, Any],
    motion: MotionScenario,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    altitude: float,
) -> tuple[BuoySpec, ...]:
    del altitude
    block = _mapping(document, "physics.buoys")
    radius = _real(block, "physics.buoys.radius_m", nonnegative=True)
    sigma = _real(block, "physics.buoys.sigma_m", nonnegative=True)
    tau = _real(block, "physics.buoys.tau_s", positive=True)
    items = block.get("items")
    if not isinstance(items, list) or not items:
        raise PhysicalConfigError("physics.buoys.items must be a non-empty list")
    parsed: list[BuoySpec] = []
    for index, item in enumerate(items):
        path = f"physics.buoys.items[{index}]"
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"{path} must be a mapping")
        buoy_id = item.get("id")
        if type(buoy_id) is not str or not buoy_id:
            raise PhysicalConfigError(f"{path}.id must be a non-empty string")
        has_cell = "anchor_cell" in item
        has_xy = "anchor_x_m" in item or "anchor_y_m" in item
        if has_cell == has_xy:
            raise PhysicalConfigError(f"{path} needs anchor_cell or anchor_x_m and anchor_y_m")
        if has_cell:
            anchor = item.get("anchor_cell")
            if not isinstance(anchor, dict) or set(anchor) != {"row", "col"}:
                raise PhysicalConfigError(f"{path}.anchor_cell must have row and col")
            row = anchor["row"]
            col = anchor["col"]
            if type(row) is not int or type(col) is not int:
                raise PhysicalConfigError(f"{path}.anchor_cell row and col must be integers")
            if not (0 <= row < motion.grid_rows and 0 <= col < motion.grid_cols):
                raise PhysicalConfigError(f"{path}.anchor_cell is outside the grid")
            center = cell_center_m(
                GridCoord(row, col),
                origin_x_m=origin_x,
                origin_y_m=origin_y,
                cell_size_m=cell_size,
                altitude_m=0.0,
            )
            anchor_x, anchor_y = center[0], center[1]
        else:
            anchor_x = _real(item, f"{path}.anchor_x_m")
            anchor_y = _real(item, f"{path}.anchor_y_m")
        initial = None
        if "initial_latent_m" in item:
            raw_latent = item["initial_latent_m"]
            if not isinstance(raw_latent, dict) or set(raw_latent) != {"east", "north"}:
                raise PhysicalConfigError(f"{path}.initial_latent_m must have east and north")
            initial = (
                _real(raw_latent, f"{path}.initial_latent_m.east"),
                _real(raw_latent, f"{path}.initial_latent_m.north"),
            )
        parsed.append(
            BuoySpec(
                buoy_id=buoy_id,
                anchor_x_m=anchor_x,
                anchor_y_m=anchor_y,
                radius_m=radius,
                sigma_m=sigma,
                tau_s=tau,
                initial_latent_m=initial,
            )
        )
    return tuple(parsed)


def _rotor(block: dict[str, Any]) -> RotorParameters:
    source = _source(block)
    if source == DIRECT_ROTOR_SOURCE:
        return RotorParameters(
            profile_power_w=_real(block, "physics.propulsion.profile_power_w", positive=True),
            induced_power_w=_real(block, "physics.propulsion.induced_power_w", positive=True),
            tip_speed_mps=_real(block, "physics.propulsion.tip_speed_mps", positive=True),
            induced_velocity_mps=_real(block, "physics.propulsion.induced_velocity_mps", positive=True),
            fuselage_drag_ratio=_real(block, "physics.propulsion.fuselage_drag_ratio", positive=True),
            air_density_kgpm3=_real(block, "physics.propulsion.air_density_kgpm3", positive=True),
            solidity=_real(block, "physics.propulsion.solidity", positive=True),
            disk_area_m2=_real(block, "physics.propulsion.rotor_disk_area_m2", positive=True),
        )
    profile, induced, induced_velocity = derive_hover_parameters(
        weight_n=_real(block, "physics.propulsion.weight_n", positive=True),
        profile_drag_coefficient=_real(block, "physics.propulsion.profile_drag_coefficient", positive=True),
        induced_correction=_real(block, "physics.propulsion.induced_correction", nonnegative=True),
        air_density_kgpm3=_real(block, "physics.propulsion.air_density_kgpm3", positive=True),
        solidity=_real(block, "physics.propulsion.solidity", positive=True),
        disk_area_m2=_real(block, "physics.propulsion.rotor_disk_area_m2", positive=True),
        tip_speed_mps=_real(block, "physics.propulsion.tip_speed_mps", positive=True),
    )
    return RotorParameters(
        profile_power_w=profile,
        induced_power_w=induced,
        tip_speed_mps=_real(block, "physics.propulsion.tip_speed_mps", positive=True),
        induced_velocity_mps=induced_velocity,
        fuselage_drag_ratio=_real(block, "physics.propulsion.fuselage_drag_ratio", positive=True),
        air_density_kgpm3=_real(block, "physics.propulsion.air_density_kgpm3", positive=True),
        solidity=_real(block, "physics.propulsion.solidity", positive=True),
        disk_area_m2=_real(block, "physics.propulsion.rotor_disk_area_m2", positive=True),
    )


def _source(block: dict[str, Any]) -> str:
    source = block.get("source")
    if type(source) is not str or source not in (ZENG_TABLE_SOURCE, DIRECT_ROTOR_SOURCE):
        raise PhysicalConfigError(
            "physics.propulsion.source must be zeng_table_i_rounded_area or direct"
        )
    return source


def _link_class(links: dict[str, Any], name: str) -> LinkClassParameters:
    block = links.get(name)
    path = f"physics.links.{name}"
    if not isinstance(block, dict):
        raise PhysicalConfigError(f"missing {path}")
    return LinkClassParameters(
        frequency_hz=_real(block, f"{path}.frequency_hz", positive=True),
        bandwidth_hz=_real(block, f"{path}.bandwidth_hz", positive=True),
        tx_power_dbm=_real(block, f"{path}.tx_power_dbm"),
        tx_gain_dbi=_real(block, f"{path}.tx_gain_dbi"),
        rx_gain_dbi=_real(block, f"{path}.rx_gain_dbi"),
        noise_figure_db=_real(block, f"{path}.noise_figure_db"),
        temperature_k=_real(block, f"{path}.temperature_k", positive=True),
        beta_rad=_real(block, f"{path}.beta_rad", positive=True),
        attenuation_max_db=_real(block, f"{path}.attenuation_max_db", nonnegative=True),
        other_loss_db=_real(block, f"{path}.other_loss_db", nonnegative=True),
        residual_sigma_db=_real(block, f"{path}.residual_sigma_db", nonnegative=True),
        residual_length_m=_real(block, f"{path}.residual_length_m", positive=True),
        residual_tau_s=_real(block, f"{path}.residual_tau_s", positive=True),
    )


def _survivor(document: dict[str, Any]) -> float | None:
    risk = _mapping(document, "physics.risk")
    if "mission_risk_limit" not in risk:
        raise PhysicalConfigError("missing physics.risk.mission_risk_limit")
    mission = risk["mission_risk_limit"]
    if (
        isinstance(mission, bool)
        or not isinstance(mission, (int, float))
        or not math.isfinite(float(mission))
    ):
        raise PhysicalConfigError("physics.risk.mission_risk_limit must be a finite real number")
    if abs(float(mission) - CONFIRMED_MISSION_RISK_LIMIT) > 1e-12:
        raise PhysicalConfigError(
            "physics.risk.mission_risk_limit cannot change the confirmed 0.01 limit"
        )
    if "survivor_conditional_risk_limit" not in risk:
        raise PhysicalConfigError("missing physics.risk.survivor_conditional_risk_limit")
    value = risk["survivor_conditional_risk_limit"]
    if value is None:
        return None
    return _real(
        {"survivor_conditional_risk_limit": value},
        "physics.risk.survivor_conditional_risk_limit",
        positive=True,
    )


def _mapping(raw: dict[str, Any], path: str) -> dict[str, Any]:
    current: object = raw
    walked: list[str] = []
    for part in path.split("."):
        walked.append(part)
        if not isinstance(current, dict) or part not in current:
            raise PhysicalConfigError(f"missing {'.'.join(walked)}")
        current = current[part]
    if not isinstance(current, dict):
        raise PhysicalConfigError(f"{path} must be a mapping")
    return current


def _real(
    block: dict[str, Any],
    path: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    key = path.rsplit(".", 1)[-1]
    if key not in block:
        raise PhysicalConfigError(f"missing {path}")
    value = block[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PhysicalConfigError(f"{path} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise PhysicalConfigError(f"{path} must be finite")
    if positive and number <= 0.0:
        raise PhysicalConfigError(f"{path} must be positive")
    if nonnegative and number < 0.0:
        raise PhysicalConfigError(f"{path} must be non-negative")
    return number


def _finite(path: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise PhysicalConfigError(f"{path} must be a finite real number")


def _positive(path: str, value: float) -> None:
    _finite(path, value)
    if float(value) <= 0.0:
        raise PhysicalConfigError(f"{path} must be positive")


def _nonnegative(path: str, value: float) -> None:
    _finite(path, value)
    if float(value) < 0.0:
        raise PhysicalConfigError(f"{path} must be non-negative")


def _check_rotor(rotor: RotorParameters) -> None:
    for name, value in (
        ("profile_power_w", rotor.profile_power_w),
        ("induced_power_w", rotor.induced_power_w),
        ("tip_speed_mps", rotor.tip_speed_mps),
        ("induced_velocity_mps", rotor.induced_velocity_mps),
        ("fuselage_drag_ratio", rotor.fuselage_drag_ratio),
        ("air_density_kgpm3", rotor.air_density_kgpm3),
        ("solidity", rotor.solidity),
        ("disk_area_m2", rotor.disk_area_m2),
    ):
        _positive(f"physics.propulsion.{name}", value)


def _check_link(path: str, link: LinkClassParameters) -> None:
    _positive(f"{path}.frequency_hz", link.frequency_hz)
    _positive(f"{path}.bandwidth_hz", link.bandwidth_hz)
    _finite(f"{path}.tx_power_dbm", link.tx_power_dbm)
    _finite(f"{path}.tx_gain_dbi", link.tx_gain_dbi)
    _finite(f"{path}.rx_gain_dbi", link.rx_gain_dbi)
    _finite(f"{path}.noise_figure_db", link.noise_figure_db)
    _positive(f"{path}.temperature_k", link.temperature_k)
    _positive(f"{path}.beta_rad", link.beta_rad)
    _nonnegative(f"{path}.attenuation_max_db", link.attenuation_max_db)
    _nonnegative(f"{path}.other_loss_db", link.other_loss_db)
    _nonnegative(f"{path}.residual_sigma_db", link.residual_sigma_db)
    _positive(f"{path}.residual_length_m", link.residual_length_m)
    _positive(f"{path}.residual_tau_s", link.residual_tau_s)


def _check_prescribed_wind(scenario: PhysicalScenario) -> None:
    if scenario.prescribed_wind is None:
        return
    expected = {
        GridCoord(row, col)
        for row in range(scenario.motion.grid_rows)
        for col in range(scenario.motion.grid_cols)
    }
    seen: set[GridCoord] = set()
    for cell, east, north in scenario.prescribed_wind:
        if not isinstance(cell, GridCoord):
            raise PhysicalConfigError("prescribed wind cell must be a GridCoord")
        if type(cell.row) is not int or type(cell.col) is not int:
            raise PhysicalConfigError("prescribed wind cell must use integer coordinates")
        if cell in seen or cell not in expected:
            raise PhysicalConfigError("prescribed wind must list each grid cell once")
        seen.add(cell)
        _finite("prescribed wind east", east)
        _finite("prescribed wind north", north)
    if seen != expected:
        raise PhysicalConfigError("prescribed wind must list each grid cell once")
