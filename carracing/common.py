"""Shared helpers: env pipeline, algorithms, default hyperparameters.

Pipeline: CarRacingObstacles -> ActionRepeat -> Grayscale -> Monitor
          -> DummyVecEnv -> VecFrameStack (history) -> VecTransposeImage -> CnnPolicy
"""
import json
import sys
from pathlib import Path

from gymnasium.wrappers import GrayscaleObservation
from stable_baselines3 import A2C, DDPG, DQN, PPO, TD3
from stable_baselines3.common.monitor import Monitor

# Reuse helpers from the course repo
sys.path.append(str(Path(__file__).resolve().parents[1] / "external/CarRacingWObstacles/examples"))
from env_utils import make_env, prepare_env, load_cases, load_validation_cases, episode, save_results  # noqa: E402

ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C, "ddpg": DDPG, "td3": TD3}
DISCRETE_ONLY = {"dqn"}
CONTINUOUS_ONLY = {"ddpg", "td3"}

DEFAULTS = {
    "dqn": dict(learning_rate=1e-4, buffer_size=50_000, learning_starts=1000, batch_size=64,
                train_freq=4, target_update_interval=1000,
                exploration_fraction=0.3, exploration_final_eps=0.05),
    "ppo": dict(learning_rate=3e-4, n_steps=512, batch_size=128, n_epochs=4,
                ent_coef=0.0, clip_range=0.2),
    "a2c": dict(learning_rate=7e-4, n_steps=5, ent_coef=0.0),
    "ddpg": dict(learning_rate=1e-4, buffer_size=50_000, learning_starts=1000, batch_size=64,
                 noise_sigma=0.1),
    "td3": dict(learning_rate=1e-4, buffer_size=50_000, learning_starts=1000, batch_size=64,
                noise_sigma=0.1),
}


def build_env(cfg, case=None, monitor_file=None, max_steps=None, hazards=None):
    """Builds the full pipeline. Without a case: training env with random tracks."""
    if case is not None and hazards:
        case = {**case, "env_kwargs": {**case["env_kwargs"], **hazards}}
    env = make_env(case, max_steps=max_steps, action_repeat=cfg["action_repeat"],
                   continuous=cfg["continuous"], randomize=cfg["randomize"])
    if cfg["gray"]:
        env = GrayscaleObservation(env, keep_dim=True)  # (96, 96, 1), stays uint8
    if monitor_file:
        env = Monitor(env, str(monitor_file), info_keywords=("episode_simulator_frames", "is_success"))
    # No manual /255: SB3's CnnPolicy already normalizes uint8 images.
    return prepare_env(env, cfg["history"])


def load_config(run):
    return json.loads((Path(run) / "config.json").read_text())


def load_model(run, name="best_model", device="auto"):
    cfg = load_config(run)
    return ALGOS[cfg["algo"]].load(str(Path(run) / name), device=device), cfg
