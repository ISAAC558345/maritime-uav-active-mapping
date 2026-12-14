"""Small-sample end-to-end smoke verification for two-round recurrent PPO (plain or aux-head).

Runs a tiny fixed-seed rollout and a bounded number of PPO updates (NOT a formal
training run or hyperparameter search). Reports all metrics truthfully, including
zero or negative counterfactual labels.

Examples:
    python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --episodes 2 --seed 42
    python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --aux-head --episodes 2 --seed 42 --save-checkpoint outputs/smoke_aux.pt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from maritime_uav.env.config import load_event_mission_config
from maritime_uav.env.mission_env import EventDrivenMissionEnv
from maritime_uav.learning.ppo import RecurrentPPOTrainer, load_ppo_config, run_pure_inference
from maritime_uav.learning.rules import DirectProbeRule, evaluate_rule_episode

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Small-sample smoke check for centralized two-round recurrent PPO (plain or with aux head)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "scenarios" / "two_round_default.yaml",
    )
    parser.add_argument(
        "--ppo-config",
        type=Path,
        default=REPO_ROOT / "configs" / "learning" / "recurrent_ppo.yaml",
    )
    parser.add_argument("--aux-head", action="store_true", help="Enable training-only counterfactual auxiliary head.")
    parser.add_argument("--episodes", type=int, default=2, help="Number of smoke episodes (kept small).")
    parser.add_argument("--seed", type=int, default=42, help="Base world and torch seed.")
    parser.add_argument("--save-checkpoint", type=Path, default=None, help="Optional checkpoint output path.")
    args = parser.parse_args(argv)

    mission_cfg = load_event_mission_config(args.config)
    ppo_cfg = load_ppo_config(args.ppo_config, use_aux_head_override=bool(args.aux_head))
    trainer = RecurrentPPOTrainer(mission_cfg, ppo_cfg, torch_seed=args.seed)

    rollouts = [
        trainer.collect_episode(world_seed=args.seed + idx, deterministic=False)
        for idx in range(args.episodes)
    ]
    stats = trainer.update(rollouts)

    # Pure inference check (aux-stripped)
    inf_res = run_pure_inference(
        mission_cfg,
        trainer.network,
        world_seed=args.seed,
        deterministic=True,
    )
    rule_res = evaluate_rule_episode(
        EventDrivenMissionEnv(mission_cfg),
        DirectProbeRule(),
        world_seed=args.seed,
    )

    if args.save_checkpoint is not None:
        trainer.save_checkpoint(args.save_checkpoint)

    payload = {
        "mode": "recurrent_ppo_with_aux" if ppo_cfg.use_aux_head else "recurrent_ppo_plain",
        "scenario_id": mission_cfg.scenario_id,
        "episodes": args.episodes,
        "seed": args.seed,
        "episode_rewards": [ep.total_reward for ep in rollouts],
        "all_ledgers_reconciled": all(ep.ledger_reconciled for ep in rollouts),
        "update_stats": asdict(stats),
        "pure_inference_check": {
            "total_reward": inf_res["total_reward"],
            "decisions": inf_res["decisions"],
            "ledger_reconciled": inf_res["ledger_reconciled"],
            "aux_head_present": inf_res["aux_head_present"],
            "decision_latency_p95_ms": inf_res["decision_latency_p95_ms"],
        },
        "direct_probe_rule_reference": rule_res,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
