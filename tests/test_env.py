"""The Gymnasium environment: spaces, determinism, accounting identities and sanity of the physics."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

import evaluate
from config import GNB_TX_POWER_DBM, NUM_GNB, NUM_PRB, NUM_SLICES, NUM_UE, SIM_STEPS, UE_SLICE_IDS
from env import SixGNetworkEnv, make_env
from env.mobility import RandomWaypoint

ACTION_DIM = NUM_SLICES * NUM_GNB + NUM_GNB


def rollout(env, action_fn, steps):
    obs, _ = env.reset()
    infos, rewards = [], []
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(action_fn(obs))
        infos.append(info)
        rewards.append(reward)
    return obs, rewards, infos


def test_spaces_and_dimensions():
    env = SixGNetworkEnv(seed=0)
    obs, _ = env.reset()
    assert obs.shape == (126,) and obs.dtype == np.float32
    assert env.action_space.shape == (ACTION_DIM,) == (12,)
    assert env.observation_space.contains(obs)
    assert np.bincount(UE_SLICE_IDS).tolist() == [15, 9, 6]


def test_passes_gymnasium_and_sb3_checkers():
    gym_check_env(SixGNetworkEnv(seed=0), skip_render_check=True)
    sb3_check_env(make_env(seed=0), warn=True)


def test_observation_stays_in_bounds():
    env = SixGNetworkEnv(seed=5)
    env.reset()
    for _ in range(120):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_same_seed_gives_identical_trajectories():
    actions = [np.random.default_rng(i).random(ACTION_DIM) for i in range(40)]

    def run():
        env = SixGNetworkEnv(seed=11)
        env.reset()
        return np.array([env.step(a)[1] for a in actions])

    np.testing.assert_array_equal(run(), run())
    other = SixGNetworkEnv(seed=12)
    other.reset()
    assert not np.array_equal(run(), np.array([other.step(a)[1] for a in actions]))


def test_episode_is_truncated_not_terminated_after_sim_steps():
    env = SixGNetworkEnv(seed=0)
    env.reset()
    for step in range(1, SIM_STEPS + 1):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        assert truncated == (step == SIM_STEPS)


def test_reward_is_bounded():
    rng = np.random.default_rng(0)
    _, rewards, _ = rollout(SixGNetworkEnv(seed=4), lambda obs: rng.random(ACTION_DIM), 100)
    assert -1.0 <= min(rewards) and max(rewards) <= 1.05


def test_traffic_accounting_balances_every_step():
    env = SixGNetworkEnv(seed=6)
    env.reset()
    for _ in range(80):
        queue_before = env.queue_bits.sum()
        _, _, _, _, info = env.step(env.action_space.sample())
        lhs = queue_before + info["arrived_bits"]
        rhs = env.queue_bits.sum() + info["served_bits"] + info["dropped_bits"]
        assert lhs == pytest.approx(rhs, rel=1e-9, abs=1e-6)


def test_scheduler_never_hands_out_more_than_a_pool_holds():
    env = SixGNetworkEnv(seed=8)
    env.reset()
    rng = np.random.default_rng(1)
    for _ in range(20):
        backlog = rng.exponential(2e5, NUM_UE) * (rng.random(NUM_UE) < 0.7)
        bits_per_prb = rng.uniform(0.0, 2500.0, NUM_UE)
        shares = env._prb_shares(rng.random(NUM_SLICES * NUM_GNB))
        alloc, demand, used = env._schedule(backlog, bits_per_prb, shares)
        group = env.serving_gnb * NUM_SLICES + env.slice_ids
        per_pool = np.bincount(group, weights=alloc, minlength=NUM_GNB * NUM_SLICES)
        pool_prb = (shares.T * NUM_PRB).reshape(-1)
        assert np.all(alloc >= 0)
        assert np.all(per_pool <= pool_prb + 1e-6)
        assert np.all(used <= pool_prb + 1e-9)


def test_prb_shares_sum_to_one_per_gnb():
    shares = SixGNetworkEnv._prb_shares(np.random.default_rng(0).random(NUM_SLICES * NUM_GNB))
    np.testing.assert_allclose(shares.sum(axis=0), 1.0)
    assert np.all(shares > 0)


def test_bad_actions_are_rejected():
    env = SixGNetworkEnv(seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.zeros(ACTION_DIM - 1))
    with pytest.raises(ValueError):
        env.step(np.full(ACTION_DIM, np.nan))


def test_lower_power_lowers_sinr_and_energy():
    def mean_over(power_fraction):
        env = SixGNetworkEnv(seed=9)
        env.reset()
        action = np.concatenate([np.full(NUM_SLICES * NUM_GNB, 0.5), np.full(NUM_GNB, power_fraction)])
        infos = [env.step(action)[4] for _ in range(60)]
        return np.mean([i["sinr_db"] for i in infos]), np.mean([i["energy"] for i in infos])

    sinr_low, energy_low = mean_over(0.0)
    sinr_high, energy_high = mean_over(1.0)
    assert sinr_low < sinr_high - 3.0
    assert energy_low < energy_high
    assert env_power_range_ok()


def env_power_range_ok():
    env = SixGNetworkEnv(seed=0)
    env.reset()
    env.step(np.concatenate([np.full(9, 0.5), np.ones(3)]))
    return np.allclose(env.tx_powers_dbm, GNB_TX_POWER_DBM)


def test_starving_urllc_hurts_its_latency():
    def urllc_sla(share):
        env = SixGNetworkEnv(seed=10)
        env.reset()
        prb = np.full((NUM_SLICES, NUM_GNB), 1.0)
        prb[1] = share
        action = np.concatenate([prb.reshape(-1) / 1.0, np.ones(NUM_GNB)])
        return np.mean([env.step(action)[4]["sla_ok"]["URLLC"] for _ in range(150)])

    assert urllc_sla(0.001) < urllc_sla(1.0)


def test_symmetric_action_wrapper_maps_to_unit_interval():
    env = make_env(seed=0)
    assert env.action_space.low.min() == -1.0 and env.action_space.high.max() == 1.0
    np.testing.assert_allclose(env.unwrapped.action_space.high, 1.0)
    env.reset()
    env.step(np.full(ACTION_DIM, -1.0))
    assert np.allclose(env.unwrapped.tx_powers_dbm, 23.0)


def test_mobility_stays_inside_the_area_and_respects_speed():
    rng = np.random.default_rng(0)
    walk = RandomWaypoint(rng.uniform(0, 1000, (NUM_UE, 2)), rng)
    for _ in range(300):
        before = walk.positions.copy()
        moved = walk.step(0.02, rng)
        assert walk.positions.min() >= 0 and walk.positions.max() <= 1000
        assert np.all(moved <= 15.0 * 0.02 + 1e-9)
        np.testing.assert_allclose(np.linalg.norm(walk.positions - before, axis=1), moved, atol=1e-6)


def test_evaluation_without_a_trained_model_has_no_ppo_row(monkeypatch):
    """Regression: the old evaluate.py invented a PPO row (scaled copy of Proportional Fair)."""
    monkeypatch.setattr(evaluate, "MODEL_CANDIDATES", [])
    payload = evaluate.evaluate(n_episodes=1, save=False)
    assert evaluate.PPO_NAME not in payload["results"]
    assert "Proportional Fair" in payload["results"]
