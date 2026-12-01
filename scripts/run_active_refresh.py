"""Replay the paired active-refresh study and print the deliveries.

The text is a benchmark log, not a research result. Output stays on stdout.
"""

from __future__ import annotations

from maritime_uav.experiments.active_refresh import run_study


def main() -> None:
    study = run_study()
    print(f"route_choice {study.choice}")
    print(
        f"differences fused_minus_masked {study.fused_minus_masked:.1f} "
        f"fused_minus_direct {study.fused_minus_direct:.1f}"
    )
    print(
        "planning_seeds "
        + " ".join(str(seed) for seed in study.planning_seeds)
        + f" direct_sum {study.planning_direct_reward:.1f} "
        + f"detour_sum {study.planning_detour_reward:.1f}"
    )
    for group in (study.direct, study.detour_use, study.detour_mask):
        print(
            f"{group.name} reward {group.reward:.1f} bits {group.delivered_bits} "
            f"assignment {group.assignment} pilot_j {group.pilot_joules:.3f}"
        )
        for uav_id, move_j, sense_j, communicate_j in group.propulsion_j:
            print(
                f"  propulsion {uav_id} move {move_j:.6f} sense {sense_j:.6f} "
                f"communicate {communicate_j:.6f}"
            )
    print(
        "posterior_db "
        + " ".join(f"{cell} {value:.3f}" for cell, value in study.detour_use.residual_after_pilot)
    )
    print(
        "masked_db "
        + " ".join(
            f"{cell} {value:.3f}" for cell, value in study.detour_mask.masked_residual_after_pilot
        )
    )
    print(f"control_choice {study.control_choice}")
    print(
        f"control_direct reward {study.control_direct_reward:.1f} "
        f"bits {study.control_direct_bits}"
    )
    print(
        f"control_forced_detour reward {study.control_forced_reward:.1f} "
        f"bits {study.control_forced_bits}"
    )


if __name__ == "__main__":
    main()
