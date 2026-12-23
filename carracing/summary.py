"""Prints one table with all runs: training result + test evaluation.

Example:
  python carracing/summary.py
  python carracing/summary.py --dir outputs/part1 --csv outputs/part1/summary.csv
"""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="outputs/part1")
    p.add_argument("--csv", default=None, help="optionally save the table as CSV")
    args = p.parse_args()

    rows = []
    for run in sorted(Path(args.dir).iterdir()):
        cfg = read(run / "config.json")
        if not cfg:
            continue
        progress = read(run / "progress.json")
        best = read(run / "best_model.json")
        evaluation = read(run / "evaluation.json").get("summary", {})
        normal, rand = evaluation.get("normal", {}), evaluation.get("randomized", {})
        rows.append(dict(
            run=run.name,
            algo=cfg["algo"],
            mode="cont" if cfg["continuous"] else "disc",
            episodes=progress.get("completed_episodes"),
            train_last100=round(progress.get("mean_last_100", float("nan")), 1),
            best_ep=best.get("training_episodes"),
            test_normal=f"{normal['mean_return']:.0f} ± {normal['std_return']:.0f}" if normal else "missing",
            test_rand=f"{rand['mean_return']:.0f} ± {rand['std_return']:.0f}" if rand else "missing",
            laps_normal=f"{normal['success_rate'] * 5:.0f}/5" if normal else "",
            laps_rand=f"{rand['success_rate'] * 5:.0f}/5" if rand else "",
            minutes=round(progress.get("elapsed_seconds", 0) / 60),
        ))

    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(w) for k, w in widths.items()))
    for r in rows:
        print("  ".join(str(r[k]).ljust(w) for k, w in widths.items()))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
