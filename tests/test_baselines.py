import numpy as np
import pytest

from agents.baselines import DemandAwareBaseline, decode_observation, get_all_baselines
from config import NUM_GNB, NUM_SLICES
from env import SixGNetworkEnv


def test_baselines_return_valid_actions_for_a_whole_episode():
    for controller in get_all_baselines():
        env = SixGNetworkEnv(seed=3)
        obs, _ = env.reset()
        controller.reset()
        for _ in range(60):
            action = controller.get_action(obs)
            assert action.shape == env.action_space.shape
            assert np.all(np.isfinite(action)) and action.min() >= 0.0 and action.max() <= 1.0
            obs, *_ = env.step(action)


def test_names_are_unique():
    names = [c.name for c in get_all_baselines()]
    assert len(set(names)) == len(names)


def test_decode_observation_inverts_the_environment_scaling():
    env = SixGNetworkEnv(seed=1)
    obs, _ = env.reset()
    for _ in range(5):
        obs, *_ = env.step(env.action_space.sample())
    sinr, queue, positions = decode_observation(obs)
    np.testing.assert_allclose(sinr, np.clip(env.sinr_db, -10.0, 30.0), atol=1e-4)
    np.testing.assert_allclose(queue, np.minimum(env.queue_bits, 1e7), rtol=1e-4, atol=1.0)
    np.testing.assert_allclose(positions, env.ue_positions, atol=0.1)


def test_demand_aware_keeps_a_floor_for_every_slice():
    env = SixGNetworkEnv(seed=2)
    obs, _ = env.reset()
    controller = DemandAwareBaseline(floor=0.06)
    shares = controller.get_action(obs)[: NUM_SLICES * NUM_GNB].reshape(NUM_SLICES, NUM_GNB)
    normalised = shares / shares.sum(axis=0, keepdims=True)
    assert normalised.min() >= 0.06 / 1.2 - 1e-9  # floor, before renormalisation over three slices
    assert pytest.approx(normalised.sum(axis=0)) == 1.0
