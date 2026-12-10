"""Reference controllers the PPO agent is compared against.

Every controller maps the environment observation to an action in [0, 1]^12: the PRB preference
of each (slice, gNB) pair followed by the TX power fraction of each gNB. The environment
normalises the preferences per gNB, so only their ratios matter. All of them see exactly what
the PPO agent sees (the observation); none reads the simulator state.

    StaticEqualBaseline       fixed 1/3 split, full power. Blind to channel and queues.
    ProportionalFairBaseline  slice share ~ UE count x relative channel quality (r / EMA of r),
                              blended with the slice priority weights. Full power.
    MaxSINRBaseline           softmax of the mean SINR per slice. Full power.
    DemandAwareBaseline       per gNB and slice, PRBs proportional to the PRBs the nearby UEs
                              need to clear their queues (queue + expected arrivals, at the UE's
                              spectral efficiency). The strongest hand-written heuristic here.
"""

import numpy as np

from config import (
    AREA_SIZE_M,
    ARRIVAL_RATE_MBPS,
    GNB_POSITIONS,
    MAX_QUEUE_BITS,
    NUM_GNB,
    NUM_PRB,
    NUM_SLICES,
    NUM_UE,
    PHY_OVERHEAD,
    PRB_BANDWIDTH_HZ,
    SINR_NORM_CENTER_DB,
    SINR_NORM_SCALE_DB,
    SLICE_CONFIGS,
    SLICE_NAMES,
    STEP_DURATION_MS,
    UE_SLICE_IDS,
)
from env.channel import spectral_efficiency

N_PRB_ACTIONS = NUM_SLICES * NUM_GNB
_PRIORITY = np.array([SLICE_CONFIGS[name]["reward_weight"] for name in SLICE_NAMES])
_UE_PER_SLICE = np.bincount(UE_SLICE_IDS, minlength=NUM_SLICES).astype(float)
_TTI_S = STEP_DURATION_MS * 1e-3


def decode_observation(obs: np.ndarray):
    """Invert the observation scaling: SINR (dB), queue (bits) and position (m) of every UE."""
    obs = np.asarray(obs, dtype=float)
    sinr_db = obs[:NUM_UE] * SINR_NORM_SCALE_DB + SINR_NORM_CENTER_DB
    queue_bits = obs[NUM_UE : 2 * NUM_UE] * MAX_QUEUE_BITS
    positions_m = obs[2 * NUM_UE : 4 * NUM_UE].reshape(NUM_UE, 2) * AREA_SIZE_M
    return sinr_db, queue_bits, positions_m


def build_action(shares: np.ndarray, power_fraction: float | np.ndarray = 1.0) -> np.ndarray:
    """Pack slice shares (slices,) or (slices, gNBs) and the power fraction into one action."""
    shares = np.asarray(shares, dtype=float)
    if shares.ndim == 1:
        shares = np.repeat(shares[:, None], NUM_GNB, axis=1)
    action = np.empty(N_PRB_ACTIONS + NUM_GNB, dtype=np.float32)
    action[:N_PRB_ACTIONS] = shares.reshape(-1)  # index slice * NUM_GNB + gNB
    action[N_PRB_ACTIONS:] = power_fraction
    return action


def _per_slice_mean(values: np.ndarray) -> np.ndarray:
    return np.bincount(UE_SLICE_IDS, weights=values, minlength=NUM_SLICES) / _UE_PER_SLICE


class StaticEqualBaseline:
    """Split the PRBs equally between the slices at every gNB and always transmit at full power."""

    name = "Static Equal Split"

    def reset(self) -> None:
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        return build_action(np.full(NUM_SLICES, 1.0 / NUM_SLICES))


class ProportionalFairBaseline:
    """Slice-level proportional fairness.

    The PF metric of a UE is its achievable rate divided by its own long-run average, so a slice
    whose users currently have better channels than usual is favoured (multi-user diversity).
    The slice weight is the sum of this metric over its UEs, i.e. it also grows with the number
    of UEs, which is what equal-share-per-user fairness asks for. 30 % of the share goes to the
    slice priority weights so that URLLC is not starved.
    """

    name = "Proportional Fair"

    def __init__(self, window: int = 50, priority_blend: float = 0.3) -> None:
        self.window = window
        self.priority_blend = priority_blend
        self.reset()

    def reset(self) -> None:
        self.avg_rate: np.ndarray | None = None

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        sinr_db, _, _ = decode_observation(obs)
        rate = np.maximum(spectral_efficiency(sinr_db), 0.05)  # bit/s/Hz, floor avoids 0/0
        if self.avg_rate is None:
            self.avg_rate = rate.copy()
        pf_metric = rate / self.avg_rate
        self.avg_rate = (1.0 - 1.0 / self.window) * self.avg_rate + rate / self.window

        weight = np.bincount(UE_SLICE_IDS, weights=pf_metric, minlength=NUM_SLICES)
        weight = weight / weight.sum()
        blended = (1.0 - self.priority_blend) * weight + self.priority_blend * _PRIORITY
        return build_action(blended / blended.sum())


class MaxSINRBaseline:
    """Greedy: the slice with the best mean SINR gets the most PRBs (softmax, 10 dB temperature)."""

    name = "Max-SINR Greedy"

    def reset(self) -> None:
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        sinr_db, _, _ = decode_observation(obs)
        score = _per_slice_mean(sinr_db) / 10.0
        weight = np.exp(score - score.max())
        return build_action(weight / weight.sum())


class DemandAwareBaseline:
    """PRBs proportional to demand, per gNB and slice.

    A UE is assigned to its nearest gNB (a good proxy for the strongest cell). Its demand is the
    number of PRBs needed to send its queue plus the traffic expected in one interval at the
    spectral efficiency of its current SINR, capped at one carrier and multiplied by a per-slice
    headroom factor (URLLC needs spare PRBs to keep its delay far below one interval). Each pool
    keeps a small floor so that no slice is ever switched off. Full power.

    The floor (6 %) and the URLLC headroom (x40, which reserves roughly 15 % of the PRBs for
    URLLC) were picked by a small grid search on seeds 100-103; evaluation uses other seeds.
    """

    name = "Demand-Aware Heuristic"

    def __init__(self, floor: float = 0.06, headroom: tuple[float, ...] = (1.0, 40.0, 1.0)) -> None:
        self.floor = floor
        self._headroom = np.asarray(headroom, dtype=float)[UE_SLICE_IDS]
        self._expected_arrival_bits = np.array(
            [ARRIVAL_RATE_MBPS[name] * 1e6 * _TTI_S for name in SLICE_NAMES]
        )[UE_SLICE_IDS]

    def reset(self) -> None:
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        sinr_db, queue_bits, positions = decode_observation(obs)
        distance = np.linalg.norm(positions[:, None, :] - GNB_POSITIONS[None, :, :], axis=2)
        nearest = distance.argmin(axis=1)

        bits_per_prb = spectral_efficiency(sinr_db) * PRB_BANDWIDTH_HZ * _TTI_S * PHY_OVERHEAD
        demand_prb = (queue_bits + self._expected_arrival_bits) / np.maximum(bits_per_prb, 50.0)
        demand_prb = np.minimum(demand_prb, NUM_PRB) * self._headroom

        demand = np.zeros((NUM_SLICES, NUM_GNB))
        np.add.at(demand, (UE_SLICE_IDS, nearest), demand_prb)
        share = demand / np.maximum(demand.sum(axis=0, keepdims=True), 1e-9)
        share = np.maximum(share, self.floor)
        return build_action(share / share.sum(axis=0, keepdims=True))


def get_all_baselines():
    return [
        StaticEqualBaseline(),
        ProportionalFairBaseline(),
        MaxSINRBaseline(),
        DemandAwareBaseline(),
    ]
