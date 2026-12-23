"""Evaluates a run on the 10 test scenarios (5 normal + 5 randomized).

Examples:
  python carracing/evaluate.py --run outputs/part1/dqn_disc_s0
  python carracing/evaluate.py --run outputs/part1/dqn_disc_s0 --obstacles 5 --name eval_static5
  python carracing/evaluate.py --run outputs/part1/dqn_disc_s0 --ghost --name eval_ghost
"""
import argparse
from pathlib import Path

from common import build_env, episode, load_cases, load_model, save_results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="best_model", help="best_model, model or checkpoints/episode_0500")
    p.add_argument("--name", default="evaluation", help="name of the result file")
    p.add_argument("--obstacles", type=int, default=0)
    p.add_argument("--dynamic", type=int, default=0)
    p.add_argument("--mountains", type=int, default=0)
    p.add_argument("--ghost", action="store_true")
    p.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    args = p.parse_args()

    model, cfg = load_model(args.run, args.model)
    hazards = dict(n_static_obstacles=args.obstacles, n_dynamic_obstacles=args.dynamic,
                   n_mountains=args.mountains, use_ghost=args.ghost)
    rows = []
    for case in load_cases():
        env = build_env(cfg, case, max_steps=args.max_steps, hazards=hazards)
        try:
            result = episode(model, env, case["seed"])
        finally:
            env.close()
        rows.append(dict(case_id=case["id"], group=case["group"], **hazards, **result))
        print(f"{case['id']}: return {result['episode_return']:.1f}, success {result['success']}")

    name = f"{args.name}_short{args.max_steps}" if args.max_steps else args.name
    save_results(rows, Path(args.run) / name)


if __name__ == "__main__":
    main()
