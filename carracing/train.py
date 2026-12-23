"""Trains DQN/PPO/A2C/DDPG/TD3 on CarRacingObstacles-v3.

Examples:
  python carracing/train.py --algo dqn --output outputs/part1/dqn_disc_s0
  python carracing/train.py --algo ppo --continuous --output outputs/part1/ppo_cont_s0
  python carracing/train.py --algo ppo --continuous --hp ent_coef=0.01 --output outputs/part1/ppo_ent001
"""
import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.noise import NormalActionNoise

from common import ALGOS, CONTINUOUS_ONLY, DEFAULTS, DISCRETE_ONLY, build_env, load_validation_cases
from colab_callbacks import ValidateAndStop  # from the course repo
from plot_rewards import plot_rewards
from training_progress import EpisodeProgress


def parse_hp(items):
    """--hp learning_rate=1e-4 buffer_size=20000 -> dict"""
    return {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--continuous", action="store_true", help="continuous actions (otherwise 5 discrete)")
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--history", type=int, default=4)
    p.add_argument("--action-repeat", type=int, default=3)
    p.add_argument("--gray", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--randomize", action="store_true", help="domain_randomize during training")
    p.add_argument("--val-every", type=int, default=50, help="validate every N episodes")
    p.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    p.add_argument("--device", default="auto")
    p.add_argument("--hp", nargs="*", default=[], help="override hyperparameters: key=value")
    args = p.parse_args()

    if args.algo in DISCRETE_ONLY and args.continuous:
        p.error(f"{args.algo} only supports discrete actions")
    if args.algo in CONTINUOUS_ONLY and not args.continuous:
        p.error(f"{args.algo} only supports continuous actions (--continuous)")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)  # every run gets a new folder

    hp = DEFAULTS[args.algo] | parse_hp(args.hp)
    cfg = vars(args) | {"hp": hp}
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    env = build_env(cfg, monitor_file=output / "training", max_steps=args.max_steps)

    model_kwargs = dict(hp)
    sigma = model_kwargs.pop("noise_sigma", None)
    if sigma is not None:
        n = env.action_space.shape[0]
        model_kwargs["action_noise"] = NormalActionNoise(np.zeros(n), sigma * np.ones(n))

    model = ALGOS[args.algo]("CnnPolicy", env, seed=args.seed, device=args.device, verbose=0, **model_kwargs)
    print(model.policy)  # architecture for the report

    callbacks = CallbackList([
        EpisodeProgress(output, args.episodes),  # plot, progress.json, checkpoint every 50 episodes
        ValidateAndStop(output, load_validation_cases(),
                        lambda case: build_env(cfg, case, max_steps=args.max_steps),
                        max_episodes=args.episodes, every=args.val_every),  # saves best_model.zip
    ])
    steps_per_episode = math.ceil((args.max_steps or 1000) / args.action_repeat)
    env.seed(args.seed)
    try:
        model.learn(total_timesteps=args.episodes * steps_per_episode + 10_000, callback=callbacks)
        model.save(str(output / "model"))
    finally:
        env.close()

    cfg["timesteps"] = int(model.num_timesteps)
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    plot_rewards(output / "training.monitor.csv", output / "rewards.png")
    print("Done:", output)


if __name__ == "__main__":
    main()
