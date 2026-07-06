"""
=============================================================================
 Baseline Resource Allocation Algorithms
 Used to benchmark the DRL agent's performance.

 Three baselines:
   1. Static Equal Split  — fixed PRBs per slice, ignores channel state
   2. Round Robin         — cycles through UEs regardless of SINR
   3. Proportional Fair   — balances fairness with throughput (industry standard)
=============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import NUM_GNB, NUM_PRB, NUM_SLICES, NUM_UE, GNB_TX_POWER_DBM, SLICE_CONFIGS, SLICE_NAMES


class StaticEqualBaseline:
    """
    Dumbest possible baseline: split PRBs equally among slices,
    full TX power always. No adaptation whatsoever.
    """
    def __init__(self):
        self.name = "Static Equal Split"

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        n_prb   = NUM_SLICES * NUM_GNB
        n_pwr   = NUM_GNB
        action  = np.zeros(n_prb + n_pwr, dtype=np.float32)

        # Equal fractions per slice
        frac = 1.0 / NUM_SLICES
        for s in range(NUM_SLICES):
            for g in range(NUM_GNB):
                action[s * NUM_GNB + g] = frac

        # Full TX power
        action[n_prb:] = 1.0
        return action


class ProportionalFairBaseline:
    """
    Proportional Fair (PF) — industry-standard scheduler.
    Allocates more PRBs to slices with larger ratio:
        PF metric = (current_rate) / (average_rate_history)

    Slice-level PF: weight each slice by its current SINR relative to history.
    """
    def __init__(self, window: int = 50):
        self.name   = "Proportional Fair"
        self.window = window
        # Track average achieved rate per slice (initialized to 1 to avoid /0)
        self.avg_rates = np.ones(NUM_SLICES, dtype=np.float32)

    def get_action(self, obs: np.ndarray, sinr_per_slice: np.ndarray = None) -> np.ndarray:
        """
        obs: normalized observation vector
        sinr_per_slice: (S,) current average SINR per slice in dB
        """
        n_prb  = NUM_SLICES * NUM_GNB
        action = np.zeros(n_prb + NUM_GNB, dtype=np.float32)

        if sinr_per_slice is None:
            # Extract approximate SINR from obs (first NUM_UE values, normalized)
            sinr_norm = obs[:NUM_UE]   # ∈ [-1, 1]
            # Map back to dB: [-10, 30]
            sinr_db   = sinr_norm * 20.0
            # Average per slice (rough, based on fixed slice assignment)
            sinr_per_slice = np.array([
                sinr_db[:15].mean(),   # eMBB  (first ~50%)
                sinr_db[15:24].mean(), # URLLC (next ~30%)
                sinr_db[24:].mean(),   # mMTC  (last ~20%)
            ], dtype=np.float32)

        # Instantaneous rate proxy: 2^SINR (Shannon)
        sinr_lin    = 10.0 ** (sinr_per_slice / 10.0)
        inst_rate   = np.log2(1.0 + sinr_lin).clip(0.1, 8.0)

        # PF metric
        pf_metrics  = inst_rate / self.avg_rates.clip(min=0.01)

        # Normalize to PRB fractions
        pf_fracs    = pf_metrics / pf_metrics.sum()

        # Also boost URLLC priority by slice weight
        priority_weights = np.array([
            SLICE_CONFIGS[s]["reward_weight"] for s in SLICE_NAMES
        ], dtype=np.float32)
        combined     = 0.7 * pf_fracs + 0.3 * priority_weights
        combined    /= combined.sum()

        for s in range(NUM_SLICES):
            for g in range(NUM_GNB):
                action[s * NUM_GNB + g] = combined[s]

        # Power: PF uses full power (no energy saving)
        action[n_prb:] = 1.0

        # Update EMA of average rates
        alpha          = 1.0 / self.window
        self.avg_rates = (1 - alpha) * self.avg_rates + alpha * inst_rate

        return action

    def reset(self):
        self.avg_rates = np.ones(NUM_SLICES, dtype=np.float32)


class MaxSINRBaseline:
    """
    Greedy Max-SINR: always allocate more PRBs to the slice with best SINR.
    High throughput but terrible fairness for URLLC/mMTC.
    """
    def __init__(self):
        self.name = "Max-SINR Greedy"

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        n_prb   = NUM_SLICES * NUM_GNB
        action  = np.zeros(n_prb + NUM_GNB, dtype=np.float32)

        sinr_norm = obs[:NUM_UE]
        sinr_db   = sinr_norm * 20.0

        # Per-slice average SINR
        boundaries = [0,
                      int(0.5 * NUM_UE),
                      int(0.5 * NUM_UE) + int(0.3 * NUM_UE),
                      NUM_UE]
        slice_sinr = np.array([
            sinr_db[boundaries[i]:boundaries[i+1]].mean()
            for i in range(NUM_SLICES)
        ], dtype=np.float32)

        # Softmax allocation (higher SINR → more PRBs)
        exp_sinr = np.exp(slice_sinr / 10.0)
        fracs    = exp_sinr / exp_sinr.sum()

        for s in range(NUM_SLICES):
            for g in range(NUM_GNB):
                action[s * NUM_GNB + g] = fracs[s]

        action[n_prb:] = 1.0
        return action


def get_all_baselines():
    return [
        StaticEqualBaseline(),
        ProportionalFairBaseline(),
        MaxSINRBaseline(),
    ]
