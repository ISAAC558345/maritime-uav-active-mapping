"""One fixed motion check. It opens no window and does not train."""

from pathlib import Path

from maritime_uav.core.types import JointAction, Move, SenseRequest, UAVAction
from maritime_uav.envs import GridMaritimeEnv, load_motion_scenario

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "configs" / "scenarios" / "motion_debug.yaml"


def _joint(first: Move, second: Move) -> JointAction:
    return JointAction(
        (
            UAVAction("uav_0", first, None, SenseRequest.NONE, None, ()),
            UAVAction("uav_1", second, None, SenseRequest.NONE, None, ()),
        )
    )


def _line(step: int, uavs: tuple) -> str:
    positions = " ".join(
        f"{uav.uav_id}=({uav.cell.row},{uav.cell.col})" for uav in uavs
    )
    return f"step {step}: {positions}"


def main() -> None:
    scenario = load_motion_scenario(SCENARIO)
    env = GridMaritimeEnv(scenario)
    view = env.reset(seed=scenario.seed)
    # uav_0 (0,0) -> (0,1) -> (0,2); uav_1 (1,2) stays, then moves west to (1,1).
    sequence = (
        _joint(Move.EAST, Move.STAY),
        _joint(Move.EAST, Move.WEST),
    )
    lines = [_line(0, view.resources.uavs)]
    for index, joint in enumerate(sequence, start=1):
        result = env.step(joint)
        lines.append(
            _line(index, result.view.resources.uavs)
            + (
                f" reward={result.reward}"
                f" terminated={result.terminated}"
                f" truncated={result.truncated}"
            )
        )
    text = "\n".join(lines) + "\n"
    output = ROOT / "outputs" / "motion_check.txt"
    output.parent.mkdir(exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
