"""One fixed mission check. It opens no window and does not train."""

from pathlib import Path

from maritime_uav.core.types import JointAction, Move, SenseRequest, UAVAction
from maritime_uav.envs import PhasedMissionEnv, load_mission_scenario

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "configs" / "scenarios" / "mission_debug.yaml"
SEED = 0


def _action(
    task_0: str | None,
    uploads_0: tuple[str, ...],
    sense_0: SenseRequest,
) -> JointAction:
    return JointAction(
        (
            UAVAction("uav_0", Move.STAY, task_0, sense_0, None, uploads_0),
            UAVAction("uav_1", Move.STAY, None, SenseRequest.NONE, None, ()),
        )
    )


def _line(result: object, costs: object, index: int) -> list[str]:
    view = result.view  # type: ignore[attr-defined]
    positions = " ".join(
        f"{uav.uav_id}=({uav.cell.row},{uav.cell.col}) cache={','.join(uav.cache) or '-'}"
        for uav in view.resources.uavs
    )
    observations = " ".join(
        f"{item.observation_id} source={item.source.value} layer={item.layer.value} "
        f"step={item.step} time_s={item.time_s!r} value={item.value!r}"
        for item in result.observations.observations  # type: ignore[attr-defined]
    ) or "-"
    packets = " ".join(
        f"{item.packet_id}:{item.location.value}:{item.holder_id}"
        for item in view.resources.packets
    )
    sensor = " ".join(f"{uav_id}={joule!r}" for uav_id, joule in costs.sensor_j)  # type: ignore[attr-defined]
    comm = " ".join(f"{uav_id}={joule!r}" for uav_id, joule in costs.comm_device_j)
    radio = " ".join(f"{uav_id}={joule!r}" for uav_id, joule in costs.rf_j)
    buoy = " ".join(f"{buoy_id}={joule!r}" for buoy_id, joule in costs.buoy_tx_j)
    propulsion = " ".join(
        f"{item.uav_id}={item.total_j!r}" for item in costs.propulsion.last_step
    )
    return [
        (
            f"step {index}: view_step={view.resources.step} time_s={view.time_s!r} "
            f"{positions} reward={result.reward} delivered_bits={result.delivered_bits} "  # type: ignore[attr-defined]
            f"terminated={result.terminated} truncated={result.truncated} failure={result.failure}"  # type: ignore[attr-defined]
        ),
        f"observations: {observations}",
        f"packets: {packets}",
        f"propulsion_j: {propulsion}",
        f"sensor_j: {sensor}",
        f"comm_device_j: {comm}",
        f"rf_j: {radio}",
        f"buoy_tx_j: {buoy}",
    ]


def run_once() -> str:
    scenario = load_mission_scenario(SCENARIO)
    env = PhasedMissionEnv(scenario)
    view = env.reset(seed=SEED)
    lines = [
        f"mode={env.mode}",
        f"scenario={scenario.physical.motion.name}",
        f"scenario_file={SCENARIO.name}",
        f"seed={SEED}",
        (
            "step 0: view_step="
            f"{view.resources.step} time_s={view.time_s!r} "
            + " ".join(
                f"{uav.uav_id}=({uav.cell.row},{uav.cell.col})"
                for uav in view.resources.uavs
            )
        ),
    ]
    sequence = (
        _action("pkt_a", (), SenseRequest.WIND),
        _action(None, ("pkt_a",), SenseRequest.NONE),
    )
    rewards: list[float] = []
    bits: list[int] = []
    for index, action in enumerate(sequence, start=1):
        result = env.step(action)
        lines.extend(_line(result, env.mission_costs(), index))
        rewards.append(result.reward)
        bits.append(result.delivered_bits)
    if rewards != [0.0, 200.0] or bits != [0, 100]:
        raise SystemExit(
            f"mission_debug delivery mismatch: rewards={rewards} bits={bits}"
        )
    if env.decision_view().resources.step != 2:
        raise SystemExit("mission_debug did not return view step 2")
    return "\n".join(lines) + "\n"


def main() -> None:
    first = run_once()
    second = run_once()
    if first != second:
        raise SystemExit("mission_debug runs diverged")
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    (output / "mission_check.txt").write_text(first, encoding="utf-8")
    print(first, end="")
    print("matched=True")


if __name__ == "__main__":
    main()
