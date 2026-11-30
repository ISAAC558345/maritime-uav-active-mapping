"""One fixed physical check. It opens no window and does not train."""

from pathlib import Path

from maritime_uav.core.types import JointAction, Move, SenseRequest, UAVAction
from maritime_uav.envs import PhysicalMaritimeEnv, load_physical_scenario

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "configs" / "scenarios" / "physical_debug.yaml"
SEED = 0


def _joint(first: Move, second: Move) -> JointAction:
    return JointAction(
        (
            UAVAction("uav_0", first, None, SenseRequest.NONE, None, ()),
            UAVAction("uav_1", second, None, SenseRequest.NONE, None, ()),
        )
    )


def _energy(report: object, uav_id: str) -> str:
    sample = next(item for item in report.last_step if item.uav_id == uav_id)  # type: ignore[attr-defined]
    return (
        f"{uav_id} move_j={sample.move_j!r} sense_j={sample.sense_j!r} "
        f"communicate_j={sample.communicate_j!r} total_j={sample.total_j!r}"
    )


def _links(env: PhysicalMaritimeEnv) -> list[str]:
    lines: list[str] = []
    for link in env.link_report():
        lines.append(
            "link "
            f"direction={link.direction} "
            f"tx={link.transmitter.kind}:{link.transmitter.entity_id} "
            f"rx={link.receiver.kind}:{link.receiver.entity_id} "
            f"uav={link.uav_id} cell={link.uav_cell.row},{link.uav_cell.col} "
            f"time_s={link.time_s!r} distance_m={link.distance_m!r} "
            f"rx_power_dbm={link.rx_power_dbm!r} snr_db={link.snr_db!r}"
        )
    return lines


def main() -> None:
    scenario = load_physical_scenario(SCENARIO)
    env = PhysicalMaritimeEnv(scenario)
    view = env.reset(seed=SEED)
    sequence = (
        _joint(Move.EAST, Move.STAY),
        _joint(Move.EAST, Move.WEST),
    )
    lines = [
        f"mode={env.mode}",
        f"scenario={scenario.motion.name}",
        f"scenario_file={SCENARIO.name}",
        f"seed={SEED}",
        f"scenario_seed={scenario.motion.seed}",
        (
            "step 0: "
            + " ".join(
                f"{uav.uav_id}=({uav.cell.row},{uav.cell.col})"
                for uav in view.resources.uavs
            )
            + f" time_s={view.time_s!r}"
        ),
    ]
    for index, joint in enumerate(sequence, start=1):
        result = env.step(joint)
        positions = " ".join(
            f"{uav.uav_id}=({uav.cell.row},{uav.cell.col})"
            for uav in result.view.resources.uavs
        )
        report = env.propulsion_report()
        lines.append(
            f"step {index}: {positions} time_s={result.view.time_s!r} "
            f"reward={result.reward} terminated={result.terminated} "
            f"truncated={result.truncated} failure={result.failure} "
            f"mission_status={result.view.risk.mission_status.value} "
            f"survivor_status={result.view.risk.survivor_status.value}"
        )
        lines.append(_energy(report, "uav_0"))
        lines.append(_energy(report, "uav_1"))
        lines.extend(_links(env))
    text = "\n".join(lines) + "\n"
    output = ROOT / "outputs" / "physical_check.txt"
    output.parent.mkdir(exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
