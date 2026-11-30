"""Load one phased sensing and delivery scenario.

The physical sections reuse the step-2 checks. Mission numbers are acceptance
settings for slots, sensors, and the packets known at reset. They are not a
selected aircraft or a calibrated sea trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from maritime_uav.core.types import SHORE_BASE_ID, PacketLocation
from maritime_uav.envs.errors import PhysicalConfigError
from maritime_uav.envs.physical_scenario import PhysicalScenario, _real, _scenario_from_document

_LOCATIONS = {item.value: item for item in PacketLocation if item.value not in {"expired", "lost"}}


@dataclass(frozen=True, slots=True)
class PacketSpec:
    """One packet the scheduler already knows when the episode resets."""

    packet_id: str
    buoy_id: str
    size_bits: int
    importance: float
    deadline_step: int
    location: PacketLocation
    holder_id: str


@dataclass(frozen=True, slots=True)
class CommSlot:
    """One vehicle's fixed subslot inside the communication window."""

    uav_id: str
    duration_s: float


@dataclass(frozen=True, slots=True)
class MissionScenario:
    """Physical world plus the packets, slots, and sensor settings for one mission."""

    physical: PhysicalScenario
    packets: tuple[PacketSpec, ...]
    bit_rate_bps: float
    snr_threshold_db: float
    pilot_request_s: float
    pilot_response_s: float
    control_summary_s: float
    slots: tuple[CommSlot, ...]
    sensor_power_w: float
    comm_device_power_w: float
    uav_rf_power_w: float
    buoy_tx_power_w: float
    buoy_energy_j: float
    wind_noise_mps: float
    radar_range_noise_m: float
    radar_azimuth_noise_rad: float
    pilot_noise_db: float
    radar_max_slant_range_m: float
    radar_min_horizontal_m: float
    sample_offset_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.physical, PhysicalScenario):
            raise PhysicalConfigError("mission physical section is invalid")
        _positive("mission.bit_rate_bps", self.bit_rate_bps)
        _finite("mission.snr_threshold_db", self.snr_threshold_db)
        _nonnegative("mission.pilot_request_s", self.pilot_request_s)
        _nonnegative("mission.pilot_response_s", self.pilot_response_s)
        _nonnegative("mission.control_summary_s", self.control_summary_s)
        _nonnegative("mission.sensor_power_w", self.sensor_power_w)
        _nonnegative("mission.comm_device_power_w", self.comm_device_power_w)
        _nonnegative("mission.uav_rf_power_w", self.uav_rf_power_w)
        _nonnegative("mission.buoy_tx_power_w", self.buoy_tx_power_w)
        _nonnegative("mission.buoy_energy_j", self.buoy_energy_j)
        _nonnegative("mission.wind_noise_mps", self.wind_noise_mps)
        _nonnegative("mission.radar_range_noise_m", self.radar_range_noise_m)
        _nonnegative("mission.radar_azimuth_noise_rad", self.radar_azimuth_noise_rad)
        _nonnegative("mission.pilot_noise_db", self.pilot_noise_db)
        _positive("mission.radar_max_slant_range_m", self.radar_max_slant_range_m)
        _positive("mission.radar_min_horizontal_m", self.radar_min_horizontal_m)
        _nonnegative("mission.sample_offset_s", self.sample_offset_s)
        if self.sample_offset_s > self.physical.sense_duration_s:
            raise PhysicalConfigError("mission.sample_offset_s must fall inside the sense window")
        ids = self.physical.motion.uav_ids
        if len(self.slots) != len(ids):
            raise PhysicalConfigError("mission.slots must name each UAV once")
        seen_slots: set[str] = set()
        total = 0.0
        for slot in self.slots:
            if slot.uav_id not in ids or slot.uav_id in seen_slots:
                raise PhysicalConfigError("mission.slots must name each UAV once")
            seen_slots.add(slot.uav_id)
            _positive(f"mission.slots.{slot.uav_id}", slot.duration_s)
            if slot.duration_s + 1e-12 < self.control_summary_s:
                raise PhysicalConfigError(
                    f"mission.slots.{slot.uav_id} is shorter than the control summary"
                )
            total += slot.duration_s
        if total > self.physical.communicate_duration_s + 1e-9:
            raise PhysicalConfigError("mission.slots exceed the communication window")
        buoys = {item.buoy_id for item in self.physical.buoys}
        seen_packets: set[str] = set()
        if not self.packets:
            raise PhysicalConfigError("mission.packets must name at least one packet")
        for spec in self.packets:
            if type(spec.packet_id) is not str or not spec.packet_id:
                raise PhysicalConfigError("packet id must be a non-empty string")
            if spec.packet_id in seen_packets:
                raise PhysicalConfigError(f"duplicate packet id: {spec.packet_id}")
            seen_packets.add(spec.packet_id)
            if spec.buoy_id not in buoys:
                raise PhysicalConfigError(f"packet {spec.packet_id} names an unknown buoy")
            if type(spec.size_bits) is not int or spec.size_bits <= 0:
                raise PhysicalConfigError(f"packet {spec.packet_id} size_bits must be a positive integer")
            _positive(f"mission.packets.{spec.packet_id}.importance", spec.importance)
            if type(spec.deadline_step) is not int or spec.deadline_step < 0:
                raise PhysicalConfigError(f"packet {spec.packet_id} deadline_step must be a non-negative integer")
            if spec.location not in _LOCATIONS.values():
                raise PhysicalConfigError(f"packet {spec.packet_id} has no initial location")
            if spec.location is PacketLocation.AT_BUOY and spec.holder_id != spec.buoy_id:
                raise PhysicalConfigError(f"packet {spec.packet_id} must be held by its buoy")
            if spec.location is PacketLocation.IN_UAV_CACHE and spec.holder_id not in ids:
                raise PhysicalConfigError(f"packet {spec.packet_id} cache holder is unknown")
            if spec.location is PacketLocation.AT_SHORE_BASE and spec.holder_id != SHORE_BASE_ID:
                raise PhysicalConfigError(f"packet {spec.packet_id} shore holder must be {SHORE_BASE_ID}")

    @property
    def mode(self) -> str:
        return "mission"


def load_mission_scenario(path: str | Path) -> MissionScenario:
    """Load and validate one mission scenario YAML file."""

    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PhysicalConfigError(f"cannot read mission scenario: {source}") from exc
    except yaml.YAMLError as exc:
        raise PhysicalConfigError(f"invalid YAML in {source.name}") from exc
    if not isinstance(raw, dict):
        raise PhysicalConfigError("mission scenario root must be a mapping")
    if raw.get("mode") != "mission":
        raise PhysicalConfigError("mode must be mission")
    copied = dict(raw)
    copied["mode"] = "physical"
    physical = _scenario_from_document(copied)
    block = raw.get("mission")
    if not isinstance(block, dict):
        raise PhysicalConfigError("missing mission")
    return MissionScenario(
        physical=physical,
        packets=_packets(block, physical),
        bit_rate_bps=_real(block, "mission.bit_rate_bps", positive=True),
        snr_threshold_db=_real(block, "mission.snr_threshold_db"),
        pilot_request_s=_real(block, "mission.pilot_request_s", nonnegative=True),
        pilot_response_s=_real(block, "mission.pilot_response_s", nonnegative=True),
        control_summary_s=_real(block, "mission.control_summary_s", nonnegative=True),
        slots=_slots(block),
        sensor_power_w=_real(block, "mission.sensor_power_w", nonnegative=True),
        comm_device_power_w=_real(block, "mission.comm_device_power_w", nonnegative=True),
        uav_rf_power_w=_real(block, "mission.uav_rf_power_w", nonnegative=True),
        buoy_tx_power_w=_real(block, "mission.buoy_tx_power_w", nonnegative=True),
        buoy_energy_j=_real(block, "mission.buoy_energy_j", nonnegative=True),
        wind_noise_mps=_real(block, "mission.wind_noise_mps", nonnegative=True),
        radar_range_noise_m=_real(block, "mission.radar_range_noise_m", nonnegative=True),
        radar_azimuth_noise_rad=_real(block, "mission.radar_azimuth_noise_rad", nonnegative=True),
        pilot_noise_db=_real(block, "mission.pilot_noise_db", nonnegative=True),
        radar_max_slant_range_m=_real(block, "mission.radar_max_slant_range_m", positive=True),
        radar_min_horizontal_m=_real(block, "mission.radar_min_horizontal_m", positive=True),
        sample_offset_s=_real(block, "mission.sample_offset_s", nonnegative=True),
    )


def _packets(block: dict[str, Any], physical: PhysicalScenario) -> tuple[PacketSpec, ...]:
    raw_items = block.get("packets")
    if not isinstance(raw_items, list) or not raw_items:
        raise PhysicalConfigError("mission.packets must be a non-empty list")
    buoys = {item.buoy_id for item in physical.buoys}
    uavs = set(physical.motion.uav_ids)
    parsed: list[PacketSpec] = []
    for index, item in enumerate(raw_items):
        path = f"mission.packets[{index}]"
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"{path} must be a mapping")
        packet_id = item.get("id")
        buoy_id = item.get("buoy_id")
        if type(packet_id) is not str or not packet_id:
            raise PhysicalConfigError(f"{path}.id must be a non-empty string")
        if type(buoy_id) is not str or buoy_id not in buoys:
            raise PhysicalConfigError(f"{path}.buoy_id is unknown")
        size = item.get("size_bits")
        deadline = item.get("deadline_step")
        if type(size) is not int or isinstance(size, bool) or size <= 0:
            raise PhysicalConfigError(f"{path}.size_bits must be a positive integer")
        if type(deadline) is not int or isinstance(deadline, bool) or deadline < 0:
            raise PhysicalConfigError(f"{path}.deadline_step must be a non-negative integer")
        location_name = item.get("location", PacketLocation.AT_BUOY.value)
        if type(location_name) is not str or location_name not in _LOCATIONS:
            raise PhysicalConfigError(f"{path}.location must be at_buoy, in_uav_cache, or at_shore_base")
        location = _LOCATIONS[location_name]
        if location is PacketLocation.AT_BUOY:
            holder = buoy_id
        elif location is PacketLocation.AT_SHORE_BASE:
            holder = SHORE_BASE_ID
        else:
            holder = item.get("holder_id")
            if type(holder) is not str or holder not in uavs:
                raise PhysicalConfigError(f"{path}.holder_id must be a scenario UAV")
        parsed.append(
            PacketSpec(
                packet_id=packet_id,
                buoy_id=buoy_id,
                size_bits=size,
                importance=_real(item, f"{path}.importance", positive=True),
                deadline_step=deadline,
                location=location,
                holder_id=holder,
            )
        )
    return tuple(parsed)


def _slots(block: dict[str, Any]) -> tuple[CommSlot, ...]:
    raw_items = block.get("slots")
    if not isinstance(raw_items, list) or not raw_items:
        raise PhysicalConfigError("mission.slots must be a non-empty list")
    parsed: list[CommSlot] = []
    for index, item in enumerate(raw_items):
        path = f"mission.slots[{index}]"
        if not isinstance(item, dict):
            raise PhysicalConfigError(f"{path} must be a mapping")
        uav_id = item.get("uav_id")
        if type(uav_id) is not str or not uav_id:
            raise PhysicalConfigError(f"{path}.uav_id must be a non-empty string")
        parsed.append(CommSlot(uav_id, _real(item, f"{path}.duration_s", positive=True)))
    return tuple(parsed)


def _finite(path: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
        raise PhysicalConfigError(f"{path} must be a finite real number")


def _positive(path: str, value: float) -> None:
    _finite(path, value)
    if float(value) <= 0.0:
        raise PhysicalConfigError(f"{path} must be positive")


def _nonnegative(path: str, value: float) -> None:
    _finite(path, value)
    if float(value) < 0.0:
        raise PhysicalConfigError(f"{path} must be non-negative")
