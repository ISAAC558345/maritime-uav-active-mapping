"""Hand check that one pilot can change which packet is worth serving.

``pkt_sure`` is already in cache. Its deadline is step 0, so the reward is
``size_bits * importance`` only when that step uploads it. ``pkt_rich`` is
still at its buoy. Its deadline is the last step of the same horizon, so a
detour can collect it and return to the shore cell, but it cannot also keep
the cached packet. The two detours fly the same cells and pay for the same
pilot. Each then asks one decision function whether a one-step branch leaves
``pkt_rich`` in cache. The fused call passes the belief that absorbed the
pilot. The masked call passes the belief that omitted it. The branch is
opened with the configured initial buoy energy, not the live ledger.

Seed 4, the 20 dB residual scale, the one-million-second residual time, and
the 1.5 dB margin are fixed scenario settings. They are not a measured sea
state. Reward remains the on-time shore delivery and nothing else.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from maritime_uav.core.types import (
    BeliefState,
    BudgetStatus,
    GridCoord,
    JointAction,
    Move,
    ObservationBatch,
    ObservationSource,
    PacketLocation,
    SenseRequest,
    TaskResourceState,
    UAVAction,
)
from maritime_uav.envs import PhasedMissionEnv
from maritime_uav.envs.mission_scenario import CommSlot, MissionScenario, PacketSpec
from maritime_uav.envs.physical_scenario import DIRECT_ROTOR_SOURCE, BuoySpec, PhysicalScenario
from maritime_uav.envs.scenario import POST_TAKEOFF_PLACEMENT, MotionScenario
from maritime_uav.mapping.belief_map import SpatiotemporalBeliefMap
from maritime_uav.mapping.prior import MapPrior
from maritime_uav.physics.coordinates import cell_center_m
from maritime_uav.physics.links import LinkClassParameters, LinkEnd, propagation
from maritime_uav.physics.propulsion import RotorParameters
from maritime_uav.physics.world import build_world
from maritime_uav.runners import assimilate_step
from maritime_uav.world_models.generative_model import ExplicitGenerativeModel

SEED = 4
HORIZON = 4
MARGIN_DB = 1.5
DECISION_DRAW = 0
SERVICE = GridCoord(0, 1)
HOME = GridCoord(0, 0)
SURE_PACKET = "pkt_sure"
RICH_PACKET = "pkt_rich"
RICH_BUOY = "buoy_rich"
ENERGY_HYPOTHESIS = "configured_initial"


@dataclass(frozen=True, slots=True)
class InformationGroup:
    """One live policy over the shared horizon."""

    name: str
    reward: float
    delivered_bits: int
    assignment: str
    positions: tuple[tuple[tuple[str, int, int], ...], ...]
    pilot_joules: float
    collects: bool
    decision_residual_db: float | None
    decision_hypothesis: str
    decision_energy_j: tuple[tuple[str, float], ...]
    live_buoy_remaining_j: tuple[tuple[str, float], ...]
    risk_status: BudgetStatus


@dataclass(frozen=True, slots=True)
class InformationStudy:
    """Direct delivery, the fused detour, and the masked detour."""

    scenario: MissionScenario
    seed: int
    horizon: int
    margin_db: float
    threshold_db: float
    nominal_buoy_snr_db: float
    shore_home_snr_db: float
    true_residual_db: float
    direct: InformationGroup
    detour_fused: InformationGroup
    detour_masked: InformationGroup
    fused_minus_masked: float
    fused_minus_direct: float


def build_information_scenario() -> MissionScenario:
    """Build the hand scenario. The SNR gate is the zero-residual buoy link plus the margin."""

    physical = _physical()
    nominal = _buoy_snr(physical, SERVICE, 0.0)
    shore = _shore_snr(physical, HOME, 0.0)
    threshold = nominal + MARGIN_DB
    if shore <= threshold:
        raise RuntimeError("home shore link does not clear the buoy margin")
    return MissionScenario(
        physical=physical,
        packets=(
            PacketSpec(
                SURE_PACKET,
                "buoy_sure",
                100,
                1.0,
                0,
                PacketLocation.IN_UAV_CACHE,
                "uav_0",
            ),
            PacketSpec(RICH_PACKET, RICH_BUOY, 100, 4.0, HORIZON - 1, PacketLocation.AT_BUOY, RICH_BUOY),
        ),
        bit_rate_bps=100.0,
        snr_threshold_db=threshold,
        pilot_request_s=0.0,
        pilot_response_s=0.2,
        control_summary_s=0.0,
        slots=(CommSlot("uav_0", 2.0), CommSlot("uav_1", 2.0)),
        sensor_power_w=5.0,
        comm_device_power_w=4.0,
        uav_rf_power_w=2.0,
        buoy_tx_power_w=1.0,
        buoy_energy_j=10000.0,
        wind_noise_mps=0.0,
        radar_range_noise_m=0.0,
        radar_azimuth_noise_rad=0.0,
        pilot_noise_db=0.0,
        radar_max_slant_range_m=500.0,
        radar_min_horizontal_m=1.0e-6,
        sample_offset_s=0.0,
    )


def run_information_study(scenario: MissionScenario | None = None) -> InformationStudy:
    loaded = build_information_scenario() if scenario is None else scenario
    nominal = _buoy_snr(loaded.physical, SERVICE, 0.0)
    shore = _shore_snr(loaded.physical, HOME, 0.0)
    true_residual = _true_residual(loaded)
    direct = _run(loaded, "direct")
    fused = _run(loaded, "detour_fused")
    masked = _run(loaded, "detour_masked")
    if fused.decision_residual_db is None or masked.decision_residual_db is None:
        raise RuntimeError("detour did not record its decision residual")
    if not masked.decision_residual_db < MARGIN_DB < fused.decision_residual_db:
        raise RuntimeError("decision draws are not on opposite sides of the margin")
    if true_residual <= MARGIN_DB:
        raise RuntimeError("live residual does not clear the margin")
    return InformationStudy(
        scenario=loaded,
        seed=SEED,
        horizon=HORIZON,
        margin_db=MARGIN_DB,
        threshold_db=nominal + MARGIN_DB,
        nominal_buoy_snr_db=nominal,
        shore_home_snr_db=shore,
        true_residual_db=true_residual,
        direct=direct,
        detour_fused=fused,
        detour_masked=masked,
        fused_minus_masked=fused.reward - masked.reward,
        fused_minus_direct=fused.reward - direct.reward,
    )


class _Rollout:
    def __init__(self, scenario: MissionScenario) -> None:
        self.scenario = scenario
        self.mapper = SpatiotemporalBeliefMap(MapPrior.from_mission(scenario))
        self.belief = self.mapper.initial_belief()
        self.masked = self.belief
        self.model = ExplicitGenerativeModel(scenario)
        self.env = PhasedMissionEnv(scenario)
        self.view = self.env.reset(seed=SEED)
        self.reward = 0.0
        self.bits = 0
        self.positions: list[tuple[tuple[str, int, int], ...]] = []
        self.pilot_joules = 0.0
        self.collects = False
        self.decision_residual_db: float | None = None
        self.decision_hypothesis = ""
        self.decision_energy_j: tuple[tuple[str, float], ...] = ()
        self.live_buoy_remaining_j: tuple[tuple[str, float], ...] = ()
        if self.view.risk.mission_status is not BudgetStatus.NOT_ASSESSED:
            raise RuntimeError("mission risk was assessed before the first action")

    def resources(self) -> TaskResourceState:
        return self.view.resources

    def step_once(self, action: JointAction) -> None:
        result = self.env.step(action)
        resources = result.view.resources
        if result.view.risk.mission_status is not BudgetStatus.NOT_ASSESSED:
            raise RuntimeError("mission risk status changed during the rollout")
        target = resources.step * self.mapper.prior.decision_period_s
        self.belief = assimilate_step(
            self.mapper,
            self.belief,
            result.observations,
            next_step=resources.step,
            next_time_s=target,
        )
        kept = tuple(
            item
            for item in result.observations.observations
            if item.source is not ObservationSource.COMM_PILOT
        )
        self.masked = assimilate_step(
            self.mapper,
            self.masked,
            ObservationBatch(kept),
            next_step=resources.step,
            next_time_s=target,
        )
        self.reward += result.reward
        self.bits += result.delivered_bits
        self.view = result.view
        self.positions.append(tuple((item.uav_id, item.cell.row, item.cell.col) for item in resources.uavs))
        self.pilot_joules += sum(
            float(event.energy_j) for event in self.env.comm_events() if getattr(event, "kind", "") == "pilot"
        )

    def predicts_collection(self, belief: BeliefState) -> bool:
        """Return whether one collect of the rich packet enters the cache.

        ``belief`` is the only map input. Both detours call this function.
        """

        resources = self.resources()
        packet = next(item for item in resources.packets if item.packet_id == RICH_PACKET)
        if packet.location is not PacketLocation.AT_BUOY:
            return False
        action = _action("detour_fused", resources.step, resources.packets, True)
        energy = {spec.buoy_id: self.scenario.buoy_energy_j for spec in self.scenario.physical.buoys}
        branch = self.model.branch_from_belief(
            belief,
            resources,
            rng=random.Random(DECISION_DRAW),
            buoy_energy_j=energy,
            hypothesis=ENERGY_HYPOTHESIS,
            branch_id="decision",
        )
        index = self.mapper.prior.cells.index(SERVICE)
        field = next(
            item
            for item in branch.residual_fields
            if item[0] == "buoy_to_uav" and item[1] == RICH_BUOY
        )
        self.decision_residual_db = float(field[2][index])
        self.decision_hypothesis = branch.buoy_energy_hypothesis
        self.decision_energy_j = tuple(branch.buoy_energy_j)
        self.live_buoy_remaining_j = self.env.mission_costs().buoy_remaining_j
        sample = self.model.step(branch, action, rng=random.Random(DECISION_DRAW))
        return any(
            item.packet_id == RICH_PACKET and item.location is PacketLocation.IN_UAV_CACHE
            for item in sample.next_state.packets
        )


def _run(scenario: MissionScenario, policy: str) -> InformationGroup:
    rollout = _Rollout(scenario)
    collect = False
    for index in range(HORIZON):
        if policy != "direct" and index == 1:
            belief = rollout.belief if policy == "detour_fused" else rollout.masked
            collect = rollout.predicts_collection(belief)
            rollout.collects = collect
        rollout.step_once(_action(policy, index, rollout.resources().packets, collect))
    if policy == "direct":
        assignment = "upload_pkt_sure"
    elif collect:
        assignment = "collect_pkt_rich"
    else:
        assignment = "idle"
    return InformationGroup(
        name=policy,
        reward=rollout.reward,
        delivered_bits=rollout.bits,
        assignment=assignment,
        positions=tuple(rollout.positions),
        pilot_joules=rollout.pilot_joules,
        collects=rollout.collects,
        decision_residual_db=rollout.decision_residual_db,
        decision_hypothesis=rollout.decision_hypothesis,
        decision_energy_j=rollout.decision_energy_j,
        live_buoy_remaining_j=rollout.live_buoy_remaining_j,
        risk_status=rollout.view.risk.mission_status,
    )


def _action(policy: str, step_index: int, packets: tuple[object, ...], collect: bool) -> JointAction:
    idle = (Move.STAY, None, None, ())
    if policy == "direct":
        plans = (
            (Move.STAY, None, None, _upload(packets, SURE_PACKET)),
            idle,
            idle,
            idle,
        )
    else:
        plans = (
            (Move.EAST, None, RICH_BUOY, ()),
            (Move.STAY, _claim(packets, RICH_PACKET) if collect else None, None, ()),
            (Move.WEST, None, None, ()),
            (Move.STAY, None, None, _upload(packets, RICH_PACKET) if collect else ()),
        )
    return _joint(plans[step_index], idle)


def _claim(packets: tuple[object, ...], packet_id: str) -> str | None:
    packet = next(item for item in packets if item.packet_id == packet_id)
    if packet.location is PacketLocation.AT_BUOY:
        return packet_id
    return None


def _upload(packets: tuple[object, ...], packet_id: str) -> tuple[str, ...]:
    packet = next(item for item in packets if item.packet_id == packet_id)
    if packet.location is PacketLocation.IN_UAV_CACHE and packet.holder_id == "uav_0":
        return (packet_id,)
    return ()


def _joint(uav_0: tuple[object, ...], uav_1: tuple[object, ...]) -> JointAction:
    return JointAction((_vehicle("uav_0", uav_0), _vehicle("uav_1", uav_1)))


def _vehicle(uav_id: str, plan: tuple[object, ...]) -> UAVAction:
    move, task, pilot, uploads = plan
    sense = SenseRequest.PILOT if pilot is not None else SenseRequest.NONE
    return UAVAction(
        uav_id,
        move,  # type: ignore[arg-type]
        task,  # type: ignore[arg-type]
        sense,
        pilot,  # type: ignore[arg-type]
        uploads,  # type: ignore[arg-type]
    )


def _physical() -> PhysicalScenario:
    motion = MotionScenario(
        name="information-value",
        grid_rows=2,
        grid_cols=3,
        uavs=(("uav_0", HOME), ("uav_1", GridCoord(1, 2))),
        shore_base_cell=HOME,
        blocked_cells=(),
        max_motion_steps=6,
        seed=SEED,
        battery_placeholder=1.0,
        battery_placeholder_meaning="opaque placeholder, not energy",
        routes=(),
        placement=POST_TAKEOFF_PLACEMENT,
    )
    radio = _radio(0.0, 10.0)
    buoy_radio = _radio(20.0, 1.0e6)
    return PhysicalScenario(
        motion=motion,
        origin_x_m=0.0,
        origin_y_m=0.0,
        cell_size_m=100.0,
        altitude_m=50.0,
        shore_antenna_height_m=15.0,
        buoy_antenna_height_m=2.0,
        ground_speed_mps=10.0,
        sense_duration_s=2.0,
        communicate_duration_s=4.0,
        max_physics_dt_s=1.0,
        max_airspeed_mps=30.0,
        wind_mean_east_mps=0.0,
        wind_mean_north_mps=0.0,
        wind_sigma_mps=0.0,
        wind_length_m=100.0,
        wind_tau_s=10.0,
        buoys=(
            BuoySpec("buoy_sure", 50.0, -50.0, 0.0, 0.0, 10.0, None),
            BuoySpec(RICH_BUOY, 150.0, -50.0, 0.0, 0.0, 10.0, None),
        ),
        rotor=RotorParameters(80.0, 100.0, 100.0, 5.0, 0.6, 1.2, 0.05, 0.5),
        rotor_source=DIRECT_ROTOR_SOURCE,
        link_min_distance_m=0.1,
        link_max_distance_m=100_000.0,
        buoy_to_uav=buoy_radio,
        uav_to_shore=radio,
        survivor_conditional_risk_limit=None,
        prescribed_wind=None,
    )


def _radio(residual_sigma_db: float, residual_tau_s: float) -> LinkClassParameters:
    return LinkClassParameters(
        frequency_hz=2.4e9,
        bandwidth_hz=1.0e6,
        tx_power_dbm=0.0,
        tx_gain_dbi=0.0,
        rx_gain_dbi=0.0,
        noise_figure_db=5.0,
        temperature_k=290.0,
        beta_rad=0.5,
        attenuation_max_db=20.0,
        other_loss_db=0.0,
        residual_sigma_db=residual_sigma_db,
        residual_length_m=100.0,
        residual_tau_s=residual_tau_s,
    )


def _buoy_snr(physical: PhysicalScenario, cell: GridCoord, residual_db: float) -> float:
    buoy = next(item for item in physical.buoys if item.buoy_id == RICH_BUOY)
    anchor = (buoy.anchor_x_m, buoy.anchor_y_m, physical.buoy_antenna_height_m)
    uav = cell_center_m(
        cell,
        origin_x_m=physical.origin_x_m,
        origin_y_m=physical.origin_y_m,
        cell_size_m=physical.cell_size_m,
        altitude_m=physical.altitude_m,
    )
    diagnostic = propagation(
        direction="buoy_to_uav",
        transmitter=LinkEnd("buoy", RICH_BUOY),
        receiver=LinkEnd("uav", "uav_0"),
        uav_id="uav_0",
        uav_cell=cell,
        time_s=0.0,
        tx_xyz=anchor,
        rx_xyz=uav,
        tx_aim_xyz=None,
        rx_aim_xyz=anchor,
        residual_db=residual_db,
        link=physical.buoy_to_uav,
        min_distance_m=physical.link_min_distance_m,
        max_distance_m=physical.link_max_distance_m,
    )
    return diagnostic.snr_db


def _shore_snr(physical: PhysicalScenario, cell: GridCoord, residual_db: float) -> float:
    shore = cell_center_m(
        physical.motion.shore_base_cell,
        origin_x_m=physical.origin_x_m,
        origin_y_m=physical.origin_y_m,
        cell_size_m=physical.cell_size_m,
        altitude_m=physical.shore_antenna_height_m,
    )
    uav = cell_center_m(
        cell,
        origin_x_m=physical.origin_x_m,
        origin_y_m=physical.origin_y_m,
        cell_size_m=physical.cell_size_m,
        altitude_m=physical.altitude_m,
    )
    diagnostic = propagation(
        direction="uav_to_shore",
        transmitter=LinkEnd("uav", "uav_0"),
        receiver=LinkEnd("shore", "shore_base"),
        uav_id="uav_0",
        uav_cell=cell,
        time_s=0.0,
        tx_xyz=uav,
        rx_xyz=shore,
        tx_aim_xyz=shore,
        rx_aim_xyz=None,
        residual_db=residual_db,
        link=physical.uav_to_shore,
        min_distance_m=physical.link_min_distance_m,
        max_distance_m=physical.link_max_distance_m,
    )
    return diagnostic.snr_db


def _true_residual(scenario: MissionScenario) -> float:
    world = build_world(scenario.physical, seed=SEED)
    index = world.cells.index(SERVICE)
    field = next(item for item in world.residuals if item.key == ("buoy_to_uav", RICH_BUOY))
    return float(field.values_db[index])
