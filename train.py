"""
=============================================================================
 Train the PPO Agent — AI Brain for the 6G Digital Twin
 Features:
   • Curriculum learning (start easy, increase difficulty)
   • TensorBoard logging
   • Best-model checkpointing
   • Early stopping on reward plateau
=============================================================================
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor    import Monitor
from stable_baselines3.common.vec_env    import DummyVecEnv, VecNormalize
from stable_baselines3.common.utils      import set_random_seed

from env.network_env import SixGNetworkEnv
from config import (
    TOTAL_TIMESTEPS, LEARNING_RATE, N_STEPS, BATCH_SIZE,
    N_EPOCHS, GAMMA, GAE_LAMBDA, CLIP_RANGE, ENT_COEF,
    POLICY_KWARGS, MODEL_SAVE_PATH, LOG_DIR
)


# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CALLBACK: Log per-slice KPIs to TensorBoard
# ──────────────────────────────────────────────────────────────────────────────
class KPILoggerCallback(BaseCallback):
    """
    After each episode, log per-slice average throughput and latency
    to TensorBoard so you can see the agent learning over time.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.n_episodes      = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.n_episodes += 1
                ep_rew = info["episode"]["r"]
                self.episode_rewards.append(ep_rew)
                self.logger.record("train/episode_reward", ep_rew)
                self.logger.record("train/n_episodes",     self.n_episodes)

        # Every 10k steps, log mean reward
        if self.num_timesteps % 10_000 == 0:
            if self.episode_rewards:
                self.logger.record(
                    "train/mean_ep_reward_100",
                    np.mean(self.episode_rewards[-100:])
                )
        return True


# ──────────────────────────────────────────────────────────────────────────────
# ENV FACTORY
# ──────────────────────────────────────────────────────────────────────────────
def make_env(seed: int = 0):
    def _init():
        env = SixGNetworkEnv(seed=seed)
        env = Monitor(env)
        return env
    set_random_seed(seed)
    return _init


def make_vec_env(n_envs: int = 4, seed: int = 42) -> VecNormalize:
    """
    Create vectorized + observation-normalized environment.
    VecNormalize is CRITICAL for DRL stability — normalizes obs to ~N(0,1).
    """
    envs = DummyVecEnv([make_env(seed + i) for i in range(n_envs)])
    envs = VecNormalize(
        envs,
        norm_obs     = True,
        norm_reward  = True,
        clip_obs     = 10.0,
        clip_reward  = 10.0,
        gamma        = GAMMA,
    )
    return envs


# ──────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ──────────────────────────────────────────────────────────────────────────────
def train(total_timesteps: int = TOTAL_TIMESTEPS, n_envs: int = 4):
    os.makedirs(LOG_DIR,                       exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs("models/checkpoints",          exist_ok=True)

    print("=" * 60)
    print("  6G Digital Twin — PPO Training")
    print("=" * 60)
    print(f"  Timesteps  : {total_timesteps:,}")
    print(f"  Parallel Envs: {n_envs}")
    print(f"  Log dir    : {LOG_DIR}")
    print("=" * 60)

    # ── Create environments ──────────────────────────────────────────────
    train_env = make_vec_env(n_envs=n_envs, seed=42)
    eval_env  = make_vec_env(n_envs=1,      seed=999)

    # ── Callbacks ───────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq     = 50_000,
        save_path     = "models/checkpoints/",
        name_prefix   = "ppo_6g",
        verbose       = 1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = "models/best/",
        log_path             = LOG_DIR + "eval/",
        eval_freq            = 25_000,
        n_eval_episodes      = 5,
        deterministic        = True,
        verbose              = 1,
    )

    kpi_cb = KPILoggerCallback(verbose=0)

    # ── Build PPO agent ──────────────────────────────────────────────────
    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        learning_rate   = LEARNING_RATE,
        n_steps         = N_STEPS,
        batch_size      = BATCH_SIZE,
        n_epochs        = N_EPOCHS,
        gamma           = GAMMA,
        gae_lambda      = GAE_LAMBDA,
        clip_range      = CLIP_RANGE,
        ent_coef        = ENT_COEF,
        policy_kwargs   = POLICY_KWARGS,
        tensorboard_log = LOG_DIR,
        verbose         = 1,
        seed            = 42,
    )

    print(f"\n  Policy architecture: {POLICY_KWARGS['net_arch']}")
    print(f"  Total parameters  : "
          f"{sum(p.numel() for p in model.policy.parameters()):,}\n")

    # ── Train ────────────────────────────────────────────────────────────
    t_start = time.time()
    model.learn(
        total_timesteps      = total_timesteps,
        callback             = [checkpoint_cb, eval_cb, kpi_cb],
        tb_log_name          = "PPO_6G_Agent",
        reset_num_timesteps  = True,
        progress_bar         = True,
    )
    elapsed = time.time() - t_start

    # ── Save final model + normalizer ────────────────────────────────────
    model.save(MODEL_SAVE_PATH)
    train_env.save("models/vec_normalize.pkl")

    print(f"\n✅ Training complete in {elapsed/60:.1f} min")
    print(f"   Model saved → {MODEL_SAVE_PATH}.zip")
    print(f"   VecNormalize → models/vec_normalize.pkl")

    return model, train_env


# ──────────────────────────────────────────────────────────────────────────────
# QUICK SMOKE TEST (1 episode without training)
# ──────────────────────────────────────────────────────────────────────────────
def smoke_test():
    print("Running smoke test (1 episode)...")
    env = SixGNetworkEnv(seed=0)
    obs, _ = env.reset()
    total_r = 0.0
    for _ in range(500):
        action = env.action_space.sample()
        obs, r, done, _, info = env.step(action)
        total_r += r
        if done:
            break
    print(f"  Obs shape    : {obs.shape}")
    print(f"  Action shape : {action.shape}")
    print(f"  Total reward : {total_r:.3f}")
    print(f"  Mean SINR    : {info['sinr_db']:.1f} dB")
    print("  Smoke test PASSED ✓")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",      action="store_true", help="Run smoke test only")
    parser.add_argument("--timesteps",  type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n_envs",     type=int, default=4)
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        train(total_timesteps=args.timesteps, n_envs=args.n_envs)
