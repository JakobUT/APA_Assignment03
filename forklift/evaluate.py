"""Evaluates a run's selected checkpoint on the ten frozen test cases (5 normal + 5 with traffic).

  python forklift/evaluate.py --run outputs/part2/ppo_h1_s0
  python forklift/evaluate.py --run outputs/part2/ppo_h1_s0 --model model   # final instead of best
"""
import argparse
from pathlib import Path

import torch

from common import build_env, episode, load_cases, load_model, save_results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="best_model")
    p.add_argument("--max-steps", type=int, default=None, help="smoke tests only; not a benchmark")
    args = p.parse_args()
    torch.set_num_threads(1)

    run = Path(args.run)
    model, cfg = load_model(run, args.model)
    rows = []
    for case in load_cases():
        env = build_env(cfg, case, max_steps=args.max_steps)
        try:
            result = episode(model, env, case["seed"])
        finally:
            env.close()
        rows.append(dict(case_id=case["id"], group=case["group"], **result))
        print(f"{case['id']:10s} return={result['episode_return']:8.2f} delivered={result['pallets_delivered']}/4 "
              f"len={result['length']} contacts={result['contact_steps']} success={result['success']}", flush=True)

    name = "evaluation" if args.model == "best_model" else f"evaluation_{args.model}"
    if args.max_steps:
        name += f"_short_{args.max_steps}"
    save_results(rows, run / name)


if __name__ == "__main__":
    main()
