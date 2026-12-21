"""Shared helpers for Part II (Forklift-v0): env pipeline, DQN action wrapper, defaults.

Pipeline (training):
  SB3ForkliftEnv (random 4-pallet layout, 2 static obstacles, 0/1/2 traffic robots)
  -> MixedTraffic (picks the traffic count per episode) -> [DiscreteActions for DQN]
  -> ActionRepeat -> Monitor -> DummyVecEnv -> [VecFrameStack(history)] -> MlpPolicy

The 44-D observation is used as is (36 LiDAR ranges + goal fwd/left, v, w, fork height,
carrying flag, remaining fraction, goal phase). With history=4 the policy sees 4*44=176 inputs.
No VecNormalize: rewards stay raw so returns are comparable to the course's evaluation.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "external/ForkliftGym/examples"))
from action_repeat import ActionRepeat  # noqa: E402
from env_utils import episode, load_cases, load_validation_cases, prepare_env, save_results  # noqa: E402,F401
from forklift_gym import ForkliftEnv, SB3ForkliftEnv, load_scenario  # noqa: E402
import fast_lidar  # noqa: E402

fast_lidar.install()  # ~10x faster LiDAR scan, same readings (see fast_lidar.py)

ALGOS = {"dqn": DQN, "ppo": PPO}

# Same network size for both methods so the comparison is about the algorithm.
NET = [256, 256]
DEFAULTS = {
    "dqn": dict(learning_rate=3e-4, buffer_size=200_000, learning_starts=5_000, batch_size=128,
                train_freq=4, gradient_steps=1, target_update_interval=2_000, gamma=0.99,
                exploration_fraction=0.2, exploration_final_eps=0.05,
                policy_kwargs=dict(net_arch=NET)),
    "ppo": dict(learning_rate=3e-4, n_steps=2048, batch_size=256, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=NET, vf=NET))),
}


class DiscreteActions(gym.ActionWrapper):
    """Maps a Discrete(12) index to a valid [drive, steer, lift] tuple for DQN.

    drive in {+1.0, +0.4, 0, -0.5} x steer in {-1, 0, +1}; lift is always 0.
    Lift 0 is enough: forks start at height 0, auto_pickup engages a pallet at low
    forks, and delivery needs low forks. Index = 3 * drive_index + steer_index: 7 (0, 0) is
    "stop", 6/8 turn in place. Positive steer turns counter-clockwise (left).
    """
    TABLE = np.array([[d, s, 0.0] for d in (1.0, 0.4, 0.0, -0.5) for s in (-1.0, 0.0, 1.0)],
                     dtype=np.float32)

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(len(self.TABLE))

    def action(self, index):
        return self.TABLE[int(index)]


class MixedTraffic(gym.Env):
    """Training distribution: every episode samples a fresh random warehouse
    (4 pallets, 2 static obstacles) and a traffic count from `traffic_probs`
    (default: 50% none, 25% one robot, 25% two robots, like the 5+5 test split)."""

    def __init__(self, traffic_probs=(0.5, 0.25, 0.25), obstacles=2, max_steps=700):
        self.envs = [SB3ForkliftEnv(num_dynamic_agents=k, obstacle_count=obstacles, num_boxes=4,
                                    max_steps=max_steps) for k in range(len(traffic_probs))]
        self.probs = np.asarray(traffic_probs, dtype=float) / sum(traffic_probs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.rng = np.random.default_rng()
        self.active = self.envs[0]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            for i, env in enumerate(self.envs):
                env.reset(seed=seed + 1000 * i)  # seeds each layout generator once
        self.active = self.envs[self.rng.choice(len(self.envs), p=self.probs)]
        return self.active.reset()

    def step(self, action):
        return self.active.step(action)

    def close(self):
        for env in self.envs:
            env.close()


def base_env(cfg, case=None, max_steps=None):
    """Unwrapped task env. case=None -> training distribution from cfg['scene']."""
    if case is not None:
        env = SB3ForkliftEnv(scenario=load_scenario(case["scenario"]),
                             max_steps=max_steps or case["max_steps"])
    elif cfg["scene"] == "fixed":  # debugging: course default 4-pallet warehouse, always the same
        env = ForkliftEnv(max_steps=max_steps or 700)
    else:
        env = MixedTraffic(max_steps=max_steps or 700)
    if cfg["algo"] == "dqn":
        env = DiscreteActions(env)
    return ActionRepeat(env, cfg["action_repeat"])


def build_env(cfg, case=None, monitor_file=None, max_steps=None):
    env = base_env(cfg, case, max_steps)
    if monitor_file:
        env = Monitor(env, str(monitor_file), info_keywords=("is_success", "delivered_count"))
    return prepare_env(env, cfg["history"])  # VecFrameStack concatenates 44-D frames when history>1


def load_config(run):
    return json.loads((Path(run) / "config.json").read_text())


def load_model(run, name="best_model"):
    cfg = load_config(run)
    return ALGOS[cfg["algo"]].load(str(Path(run) / name), device="cpu"), cfg
