"""Combined Part I training figure: raw return per episode (faint) and mean of the last
100 episodes for every run, discrete and continuous control in separate panels, with the
800 goal line.  Writes outputs/part1/training_curves.png.

  python carracing/plot_training.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PART1 = Path(__file__).resolve().parents[1] / "outputs/part1"
PANELS = {
    "Discrete control": ["dqn_disc_1000", "dqn_buf20k", "dqn_expl0.1", "dqn_disc_3", "dqn_disc_1000_dr",
                         "ppo_disc", "a2c_disc"],
    "Continuous control": ["ppo_cont", "ppo_cont_lr1e-4", "ppo_cont_logstd-2", "a2c_cont", "ddpg_cont", "td3_cont"],
}
LABELS = {"dqn_disc_1000": "DQN, 1,000 ep.", "dqn_buf20k": "DQN, buffer 20k", "dqn_expl0.1": "DQN, expl. 0.1",
          "dqn_disc_3": "DQN, default", "dqn_disc_1000_dr": "DQN, domain rand.", "ppo_disc": "PPO",
          "a2c_disc": "A2C", "ppo_cont": "PPO", "ppo_cont_lr1e-4": "PPO, lr 1e-4",
          "ppo_cont_logstd-2": "PPO, log-std -2", "a2c_cont": "A2C", "ddpg_cont": "DDPG", "td3_cont": "TD3"}


def returns(run):
    lines = (l for l in (PART1 / run / "training.monitor.csv").open() if not l.startswith("#"))
    return np.array([float(r["r"]) for r in csv.DictReader(lines)])


def last100(x):
    return np.array([x[max(0, i - 99):i + 1].mean() for i in range(len(x))])


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (title, runs) in zip(axes, PANELS.items()):
        for i, run in enumerate(runs):
            x = returns(run)
            colour = plt.cm.tab10(i)
            ax.plot(x, color=colour, alpha=0.08, linewidth=0.6)
            ax.plot(last100(x), color=colour, linewidth=1.8, label=f"{LABELS[run]} ({last100(x)[-1]:.0f})")
        ax.axhline(800, color="black", linestyle="--", linewidth=1)
        ax.text(5, 815, "goal: 800 (last-100 mean)", fontsize=8)
        ax.set_title(f"{title}: raw return (faint) and mean of last 100 episodes", fontsize=10)
        ax.set_xlabel("Completed training episode")
        # Continuous curves all end near zero, so their legend goes in the empty band above them.
        loc = "lower right" if ax is axes[0] else "center right"
        ax.legend(fontsize=8, loc=loc, title="final last-100 mean", title_fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Total reward per episode")
    fig.tight_layout()
    fig.savefig(PART1 / "training_curves.png", dpi=130)
    print("wrote", PART1 / "training_curves.png")


if __name__ == "__main__":
    main()
