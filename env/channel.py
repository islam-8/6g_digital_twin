"""Radio channel of the digital twin: 3GPP TR 38.901 Urban Macro (UMa) path loss, correlated
shadowing and an attenuated-Shannon link abstraction. Everything is vectorised over UE-gNB links.

Distances are in metres, frequencies in GHz, powers in dBm unless a name says otherwise.
"""

import numpy as np

from config import (
    HE_M,
    LINK_ALPHA,
    SE_MAX,
    SHADOW_CORR_DIST_LOS_M,
    SHADOW_CORR_DIST_NLOS_M,
    SHADOW_STD_DB,
    SHADOW_STD_NLOS_DB,
    SINR_MIN_DB,
)

SPEED_OF_LIGHT = 3.0e8
MIN_DISTANCE_M = 10.0  # TR 38.901 UMa is defined from 10 m
MAX_DISTANCE_M = 5000.0


def breakpoint_distance_m(h_bs: float, h_ut: float, fc_ghz: float, h_e: float = HE_M) -> float:
    """d'_BP = 4 h'_BS h'_UT fc / c with effective heights h' = h - hE."""
    return 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc_ghz * 1e9 / SPEED_OF_LIGHT


def los_probability(d2d_m):
    """UMa line-of-sight probability for a UE below 13 m (the height term C' is zero)."""
    d = np.maximum(np.asarray(d2d_m, dtype=float), 1e-3)
    p = 18.0 / d + np.exp(-d / 63.0) * (1.0 - 18.0 / d)
    return np.where(d <= 18.0, 1.0, p)


def _distances(d2d_m, h_bs: float, h_ut: float):
    d2d = np.clip(np.asarray(d2d_m, dtype=float), MIN_DISTANCE_M, MAX_DISTANCE_M)
    return d2d, np.sqrt(d2d**2 + (h_bs - h_ut) ** 2)


def pathloss_los_db(d2d_m, h_bs: float, h_ut: float, fc_ghz: float):
    """Dual-slope UMa LOS path loss: PL1 up to the breakpoint, PL2 beyond it."""
    d2d, d3d = _distances(d2d_m, h_bs, h_ut)
    d_bp = breakpoint_distance_m(h_bs, h_ut, fc_ghz)
    pl1 = 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc_ghz)
    pl2 = 28.0 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fc_ghz) - 9.0 * np.log10(d_bp**2 + (h_bs - h_ut) ** 2)
    return np.where(d2d <= d_bp, pl1, pl2)


def pathloss_nlos_db(d2d_m, h_bs: float, h_ut: float, fc_ghz: float):
    """UMa NLOS path loss: the larger of the LOS value and the NLOS formula."""
    _, d3d = _distances(d2d_m, h_bs, h_ut)
    nlos = 13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc_ghz) - 0.6 * (h_ut - 1.5)
    return np.maximum(pathloss_los_db(d2d_m, h_bs, h_ut, fc_ghz), nlos)


def pathloss_db(d2d_m, los, h_bs: float, h_ut: float, fc_ghz: float):
    """Path loss of every link given its LOS flag."""
    return np.where(
        los,
        pathloss_los_db(d2d_m, h_bs, h_ut, fc_ghz),
        pathloss_nlos_db(d2d_m, h_bs, h_ut, fc_ghz),
    )


class ShadowFading:
    """Log-normal shadowing with spatial correlation (Gudmundson AR(1) model) per UE-gNB link.

    The state is a unit-variance Gaussian; its standard deviation (4 dB LOS, 6 dB NLOS) and its
    decorrelation distance (37 m LOS, 50 m NLOS) are applied from the current LOS flag.
    """

    def __init__(self, shape, rng: np.random.Generator) -> None:
        self.z = rng.standard_normal(shape)

    def step(self, moved_m, los, rng: np.random.Generator) -> None:
        corr_dist = np.where(los, SHADOW_CORR_DIST_LOS_M, SHADOW_CORR_DIST_NLOS_M)
        rho = np.exp(-np.asarray(moved_m, dtype=float)[:, None] / corr_dist)
        self.z = rho * self.z + np.sqrt(1.0 - rho**2) * rng.standard_normal(self.z.shape)

    def db(self, los):
        return np.where(los, SHADOW_STD_DB, SHADOW_STD_NLOS_DB) * self.z


def spectral_efficiency(sinr_db):
    """Attenuated Shannon: alpha * log2(1 + SINR), capped at SE_MAX, zero below SINR_MIN_DB."""
    sinr_db = np.asarray(sinr_db, dtype=float)
    se = np.minimum(LINK_ALPHA * np.log2(1.0 + 10.0 ** (sinr_db / 10.0)), SE_MAX)
    return np.where(sinr_db < SINR_MIN_DB, 0.0, se)


def dbm_to_mw(dbm):
    return 10.0 ** (np.asarray(dbm, dtype=float) / 10.0)


def mw_to_dbm(mw):
    return 10.0 * np.log10(np.maximum(mw, 1e-30))
