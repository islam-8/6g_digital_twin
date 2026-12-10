"""Train the PPO agent (an xApp stand-in) on the digital twin.

    python train.py                       # 500k steps, about 10-15 minutes on 2 CPU cores
    python train.py --timesteps 50000     # quick run
    python train.py --smoke               # one random episode, no training

Training episodes use seeds 42.., checkpoint selection uses the validation seed 5000, and
``evaluate.py`` reports on a third set of seeds (10000..), so the final numbers are held out.
Observations are already scaled to [-1, 1] by the environment, so only the reward is normalised.
"""

import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import (
    BATCH_SIZE,
    CLIP_RANGE,
    ENT_COEF,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    LOG_DIR,
    MODEL_SAVE_PATH,
    N_EPOCHS,
    N_STEPS,
    POLICY_KWARGS,
    TOTAL_TIMESTEPS,
)
from env import SixGNetworkEnv, make_env

TRAIN_SEED = 42
VALIDATION_SEED = 5000
OUT_DIR = os.path.dirname(MODEL_SAVE_PATH)  # models/


def make_train_env(n_envs: int, seed: int = TRAIN_SEED) -> VecNormalize:
    envs = DummyVecEnv([lambda i=i: Monitor(make_env(seed + i)) for i in range(n_envs)])
    return VecNormalize(envs, norm_obs=False, norm_reward=True, gamma=GAMMA)


def make_validation_env() -> VecNormalize:
    envs = DummyVecEnv([lambda: Monitor(make_env(VALIDATION_SEED))])
    return VecNormalize(envs, training=False, norm_obs=False, norm_reward=False)


def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    n_envs: int = 4,
    seed: int = TRAIN_SEED,
    ent_coef: float = ENT_COEF,
    log_std_init: float = 0.0,
    out_dir: str = OUT_DIR,
) -> PPO:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, os.path.basename(MODEL_SAVE_PATH))
    best_dir = os.path.join(out_dir, "best")

    model = PPO(
        "MlpPolicy",
        make_train_env(n_envs, seed),
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE,
        ent_coef=ent_coef,
        policy_kwargs={**POLICY_KWARGS, "log_std_init": log_std_init},
        tensorboard_log=None,  # set to LOG_DIR and `pip install tensorboard` to inspect curves
        verbose=1,
        seed=seed,
        device="cpu",
    )
    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"PPO, {total_timesteps:,} steps, {n_envs} envs, {n_params:,} parameters")

    best = EvalCallback(
        make_validation_env(),
        best_model_save_path=best_dir,
        log_path=os.path.join(LOG_DIR, os.path.basename(out_dir), "eval"),
        eval_freq=max(1, 20_000 // n_envs),
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )
    start = time.time()
    model.learn(total_timesteps=total_timesteps, callback=best, progress_bar=False)
    model.save(model_path)
    minutes = (time.time() - start) / 60
    print(f"done in {minutes:.1f} min -> {model_path}.zip and {best_dir}/best_model.zip")
    return model


def smoke_test() -> None:
    env = SixGNetworkEnv(seed=0)
    obs, _ = env.reset()
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        steps += 1
        done = terminated or truncated
    print(
        f"{steps} steps, observation {obs.shape}, total reward {total:.1f}, "
        f"mean SINR {info['sinr_db']:.1f} dB. OK"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="run one random episode and exit")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--ent-coef", type=float, default=ENT_COEF)
    parser.add_argument("--log-std-init", type=float, default=0.0, help="initial log std of the policy")
    parser.add_argument("--out", default=OUT_DIR, help="directory for the model and best checkpoint")
    args = parser.parse_args()
    if args.smoke:
        smoke_test()
    else:
        np.set_printoptions(precision=3, suppress=True)
        train(args.timesteps, args.n_envs, args.seed, args.ent_coef, args.log_std_init, args.out)
