"""Collects all Part II runs into outputs/part2/summary.csv (one row per run and test group)
and draws a combined training-curve figure (raw return + mean of last 100 episodes).

  python forklift/summary.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PART2 = Path(__file__).resolve().parents[1] / "outputs/part2"
METRICS = ["episode_return", "pallets_delivered", "pickup_events", "delivery_events", "length", "contact_steps"]


def monitor_returns(run):
    rows = list(csv.DictReader(l for l in (run / "training.monitor.csv").open() if not l.startswith("#")))
    return np.array([float(r["r"]) for r in rows])


def last100(x):
    return np.array([x[max(0, i - 99):i + 1].mean() for i in range(len(x))])


def main():
    out, curves = [], {}
    for run in sorted(p for p in PART2.iterdir() if (p / "evaluation.json").exists()):
        cfg = json.loads((run / "config.json").read_text())
        episodes = json.loads((run / "evaluation.json").read_text())["episodes"]
        train = monitor_returns(run)
        curves[run.name] = train
        for group in ("normal", "dynamic", "all"):
            rows = [e for e in episodes if group == "all" or e["group"] == group]
            row = dict(run=run.name, algo=cfg["algo"], history=cfg["history"], seed=cfg["seed"],
                       scene=cfg["scene"], timesteps=cfg.get("timesteps"), minutes=cfg.get("minutes"),
                       train_episodes=len(train), train_last100=round(float(train[-100:].mean()), 1),
                       group=group, success_rate=np.mean([e["success"] for e in rows]))
            for m in METRICS:
                v = np.array([float(e[m] or 0) for e in rows])
                row[m] = f"{v.mean():.1f} ± {v.std():.1f}"
            out.append(row)
    with (PART2 / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)

    # One panel per method; colour = configuration, line style = seed. Raw returns faint.
    colours = {"h1": "#1f77b4", "h4": "#d62728", "h4_2M": "#9467bd", "fixed_debug": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, algo in zip(axes, ("dqn", "ppo")):
        for name, x in curves.items():
            if not name.startswith(algo):
                continue
            parts = name[len(algo) + 1:].rsplit("_s", 1)
            config, seed = (parts[0], parts[1]) if len(parts) == 2 and parts[1].isdigit() else (parts[0], "0")
            c = colours.get(config, "grey")
            ax.plot(x, color=c, alpha=0.07, linewidth=0.6)
            ax.plot(last100(x), color=c, linestyle="-" if seed == "0" else "--", linewidth=1.8,
                    label=f"{config}, seed {seed}")
        ax.set_title(f"{algo.upper()}: raw return (faint) and mean of last 100 episodes")
        ax.set_xlabel("Completed training episode")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Total reward per episode")
    fig.tight_layout()
    fig.savefig(PART2 / "training_curves.png", dpi=130)


if __name__ == "__main__":
    main()
