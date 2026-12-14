"""Pure inference entry point (aux head stripped, zero counterfactual branches).

Example:
    python scripts/run_inference.py --config configs/scenarios/two_round_default.yaml --checkpoint outputs/smoke_aux.pt --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maritime_uav.env.config import load_event_mission_config
from maritime_uav.learning.ppo import RecurrentPPOTrainer, run_pure_inference

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Load a recurrent PPO checkpoint, strip any training aux head, and run pure online inference."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt checkpoint.")
    parser.add_argument("--seed", type=int, default=42, help="World seed for evaluation.")
    args = parser.parse_args(argv)

    mission_cfg = load_event_mission_config(args.config)
    net = RecurrentPPOTrainer.load_inference_network(args.checkpoint, strip_aux_head=True)
    result = run_pure_inference(mission_cfg, net, world_seed=args.seed, deterministic=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
