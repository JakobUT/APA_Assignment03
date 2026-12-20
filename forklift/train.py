"""Trains DQN (discrete action wrapper) or PPO (native 3-D actions) on Forklift-v0.

Examples:
  python forklift/train.py --algo ppo --scene fixed --steps 100000 --output outputs/part2/ppo_fixed_dbg
  python forklift/train.py --algo ppo --steps 1000000 --output outputs/part2/ppo_h1_s0
  python forklift/train.py --algo ppo --history 4 --steps 1000000 --output outputs/part2/ppo_h4_s0
  python forklift/train.py --algo dqn --steps 1000000 --output outputs/part2/dqn_h1_s0
"""
import argparse
import ast
import json
import time
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from common import ALGOS, DEFAULTS, build_env, load_validation_cases
from colab_callbacks import ValidateAndStop  # course repo: selects best_model.zip on 5+5 validation cases
from plot_rewards import plot_rewards


def parse_hp(items):
    """--hp learning_rate=1e-4 ent_coef=0.01 -> dict"""
    return {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=1_000_000, help="policy decisions (same budget for all methods)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--history", type=int, default=1)
    p.add_argument("--action-repeat", type=int, default=1)
    p.add_argument("--scene", choices=["random", "fixed"], default="random",
                   help="random: sampled layouts + traffic (main runs); fixed: default warehouse (debugging)")
    p.add_argument("--val-every", type=int, default=50, help="validate every N training episodes")
    p.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    p.add_argument("--hp", nargs="*", default=[], help="override hyperparameters: key=value")
    args = p.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)  # every run gets a new folder
    torch.set_num_threads(1)  # small MLPs: one thread per run, several runs in parallel

    hp = DEFAULTS[args.algo] | parse_hp(args.hp)
    cfg = vars(args) | {"hp": hp}
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    env = build_env(cfg, monitor_file=output / "training", max_steps=args.max_steps)
    model = ALGOS[args.algo]("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **hp)
    print(model.policy, flush=True)  # architecture for the report

    callbacks = CallbackList([
        ValidateAndStop(output, load_validation_cases(),
                        lambda case: build_env(cfg, case, max_steps=args.max_steps),
                        max_episodes=10**9, every=args.val_every),  # budget is --steps, not episodes
        CheckpointCallback(max(args.steps // 10, 1000), str(output / "checkpoints")),
    ])
    env.seed(args.seed)
    start = time.time()
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks)
        model.save(str(output / "model"))
    finally:
        env.close()

    cfg["timesteps"] = int(model.num_timesteps)
    cfg["minutes"] = round((time.time() - start) / 60, 1)
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    plot_rewards(output / "training.monitor.csv", output / "rewards.png")
    print("Done:", output, flush=True)


if __name__ == "__main__":
    main()
