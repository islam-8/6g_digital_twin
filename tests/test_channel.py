"""3GPP TR 38.901 UMa channel, shadowing and link abstraction."""

import numpy as np
import pytest

from config import GNB_HEIGHT_M, SE_MAX, UE_HEIGHT_M
from env import channel

FC = 3.5


def test_breakpoint_uses_effective_heights():
    # 4 * (25 - 1) * (1.5 - 1) * 3.5e9 / 3e8 = 560 m
    assert channel.breakpoint_distance_m(GNB_HEIGHT_M, UE_HEIGHT_M, FC) == pytest.approx(560.0, rel=1e-9)


def test_los_pathloss_anchor_at_100_m():
    # d3D = sqrt(100^2 + 23.5^2) = 102.72 m, PL1 = 28 + 22 log10(d3D) + 20 log10(3.5) = 83.1 dB
    loss = channel.pathloss_los_db(100.0, GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    assert float(loss) == pytest.approx(83.14, abs=0.05)


def test_dual_slope_is_continuous_at_the_breakpoint():
    d_bp = channel.breakpoint_distance_m(GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    below = channel.pathloss_los_db(d_bp - 1e-6, GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    above = channel.pathloss_los_db(d_bp + 1e-6, GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    assert float(above) == pytest.approx(float(below), abs=1e-3)


def test_pathloss_grows_with_distance_and_nlos_is_never_better_than_los():
    d = np.linspace(10, 1500, 300)
    los = channel.pathloss_los_db(d, GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    nlos = channel.pathloss_nlos_db(d, GNB_HEIGHT_M, UE_HEIGHT_M, FC)
    assert np.all(np.diff(los) > 0)
    assert np.all(nlos >= los)


def test_los_probability():
    assert float(channel.los_probability(10.0)) == 1.0
    assert float(channel.los_probability(18.0)) == 1.0
    assert float(channel.los_probability(100.0)) == pytest.approx(0.3477, abs=1e-3)
    p = channel.los_probability(np.linspace(19, 1000, 200))
    assert np.all((p > 0) & (p < 1)) and np.all(np.diff(p) < 0)


def test_spectral_efficiency_shape():
    assert float(channel.spectral_efficiency(-8.5)) == 0.0  # outage
    assert float(channel.spectral_efficiency(10.0)) == pytest.approx(0.75 * np.log2(11.0), rel=1e-9)
    assert float(channel.spectral_efficiency(60.0)) == SE_MAX  # capped
    se = channel.spectral_efficiency(np.linspace(-8, 40, 100))
    assert np.all(np.diff(se) >= 0)


def test_shadowing_is_stationary_and_correlated():
    rng = np.random.default_rng(0)
    shadow = channel.ShadowFading((4000, 1), rng)
    los = np.ones((4000, 1), dtype=bool)
    moved = np.full(4000, 5.0)
    previous = shadow.z.copy()
    for _ in range(50):
        shadow.step(moved, los, rng)
    assert np.std(shadow.z) == pytest.approx(1.0, abs=0.05)
    assert np.std(shadow.db(los)) == pytest.approx(4.0, abs=0.2)  # sigma_LOS = 4 dB
    shadow.step(moved, los, rng)
    corr = np.corrcoef(previous.ravel(), shadow.z.ravel())[0, 1]
    assert abs(corr) < 0.1  # decorrelated after 50 steps ...
    before = shadow.z.copy()
    shadow.step(moved, los, rng)
    assert np.corrcoef(before.ravel(), shadow.z.ravel())[0, 1] == pytest.approx(np.exp(-5 / 37), abs=0.03)
