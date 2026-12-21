"""Replays the test episodes of a run and records which object blocks each contact step.

Example:
  python forklift/failure_analysis.py --run outputs/part2/dqn_h1_s0
Writes <run>/contacts.csv (one row per test case).
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from common import DiscreteActions, build_env, load_cases, load_model

CAUSES = ("static_obstacle", "pallet", "traffic", "other")


def blocker(sim, pos, theta):
    """Tests the blocked pose against one object type at a time."""
    walls, boxes, extras, load = sim.walls, sim.boxes, sim.extras, sim.carried_box
    options = {"static_obstacle": (walls, [], {}), "traffic": ([], [], extras), "pallet": ([], boxes, {})}
    try:
        for name, (sim.walls, sim.boxes, sim.extras) in options.items():
            if not sim._position_valid(pos, load, theta):
                return name
        return "other"
    finally:
        sim.walls, sim.boxes, sim.extras = walls, boxes, extras


def replay(model, cfg, case):
    env = build_env(cfg, case)
    env.seed(case["seed"])
    obs = env.reset()
    sim = env.envs[0].unwrapped.parallel_env.env
    causes, done, steps = Counter(), False, 0
    while not done:
        pos, theta = sim.pos.copy(), sim.theta
        action, _ = model.predict(obs, deterministic=True)
        drive, steer = (DiscreteActions.TABLE[int(action[0])] if cfg["algo"] == "dqn" else np.clip(action[0], -1, 1))[:2]
        obs, _, dones, infos = env.step(action)
        done, steps = bool(dones[0]), steps + 1
        if not done and sim._last_collision:  # the env resets itself on the final step
            step = float(drive) * sim.max_linear_speed * sim.dt
            target = pos + np.array([math.cos(theta), math.sin(theta)], dtype=np.float32) * step
            causes[blocker(sim, target, theta + float(steer) * sim.max_angular_speed * sim.dt)] += 1
    env.close()
    return dict(case_id=case["id"], success=bool(infos[0]["is_success"]), length=steps, **{c: causes[c] for c in CAUSES})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    model, cfg = load_model(args.run)
    rows = [replay(model, cfg, case) for case in load_cases()]
    with open(Path(args.run) / "contacts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
