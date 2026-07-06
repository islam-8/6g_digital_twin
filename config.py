"""
=============================================================================
 AI-Driven 6G Digital Twin — Configuration
 All network, slice, and training hyperparameters in one place.
=============================================================================
"""
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# NETWORK TOPOLOGY
# ──────────────────────────────────────────────────────────────────────────────
AREA_SIZE_M        = 1000          # Simulation area: 1 km × 1 km
NUM_GNB            = 3             # Number of gNodeB base stations
NUM_UE             = 30            # Total user equipment count
SIM_STEPS          = 500           # Steps per episode
STEP_DURATION_MS   = 1.0           # Each step = 1 ms (TTI)

# gNodeB fixed positions (meters)
GNB_POSITIONS = np.array([
    [250, 250],
    [750, 250],
    [500, 750],
], dtype=np.float32)

GNB_TX_POWER_DBM   = 43.0          # Max transmission power (dBm)
GNB_HEIGHT_M       = 25.0          # Tower height (meters)
UE_HEIGHT_M        = 1.5           # UE height (meters)
CARRIER_FREQ_GHZ   = 3.5           # Carrier frequency (GHz)
BANDWIDTH_MHZ      = 100           # System bandwidth (MHz)
NUM_PRB            = 132           # Total Physical Resource Blocks (100 MHz NR)
NOISE_FIGURE_DB    = 7.0           # UE noise figure
THERMAL_NOISE_DBM  = -174 + 10 * np.log10(180e3) + NOISE_FIGURE_DB  # per PRB

# ──────────────────────────────────────────────────────────────────────────────
# NETWORK SLICING CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
# Each slice: (fraction_of_UEs, min_throughput_Mbps, max_latency_ms, priority)
SLICE_CONFIGS = {
    "eMBB": {
        "ue_fraction":      0.5,       # 50% of UEs
        "min_tput_mbps":    10.0,      # Min guaranteed throughput
        "max_latency_ms":   100.0,     # Latency tolerance
        "priority":         2,
        "reward_weight":    0.30,
        "slice_id":         0,
    },
    "URLLC": {
        "ue_fraction":      0.3,       # 30% of UEs
        "min_tput_mbps":    1.0,
        "max_latency_ms":   1.0,       # Ultra-strict latency!
        "priority":         1,         # Highest priority
        "reward_weight":    0.50,
        "slice_id":         1,
    },
    "mMTC": {
        "ue_fraction":      0.2,       # 20% of UEs
        "min_tput_mbps":    0.1,
        "max_latency_ms":   500.0,
        "priority":         3,
        "reward_weight":    0.20,
        "slice_id":         2,
    },
}

SLICE_NAMES  = list(SLICE_CONFIGS.keys())
NUM_SLICES   = len(SLICE_CONFIGS)

# ──────────────────────────────────────────────────────────────────────────────
# CHANNEL MODEL  (3GPP TR 38.901 — Urban Macro / UMa)
# ──────────────────────────────────────────────────────────────────────────────
SHADOW_STD_DB      = 4.0           # Log-normal shadowing standard deviation
D_BP               = 4 * GNB_HEIGHT_M * UE_HEIGHT_M * CARRIER_FREQ_GHZ * 1e9 / 3e8
                                    # Break-point distance (m)

# ──────────────────────────────────────────────────────────────────────────────
# UE MOBILITY  (Random Waypoint Model)
# ──────────────────────────────────────────────────────────────────────────────
UE_MIN_SPEED_MS    = 0.5           # Min speed (m/s) — pedestrian
UE_MAX_SPEED_MS    = 15.0          # Max speed (m/s) — vehicle
UE_PAUSE_PROB      = 0.05          # Probability to pause each step

# ──────────────────────────────────────────────────────────────────────────────
# BUFFER / QUEUE MODEL
# ──────────────────────────────────────────────────────────────────────────────
MAX_QUEUE_BITS     = 1e7           # 10 Mb max buffer per UE
ARRIVAL_RATE_MBPS  = {             # Mean traffic arrival per slice
    "eMBB":  15.0,
    "URLLC":  2.0,
    "mMTC":   0.2,
}

# ──────────────────────────────────────────────────────────────────────────────
# PPO TRAINING HYPERPARAMETERS
# ──────────────────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS    = 500_000
LEARNING_RATE      = 3e-4
N_STEPS            = 2048
BATCH_SIZE         = 256
N_EPOCHS           = 10
GAMMA              = 0.99
GAE_LAMBDA         = 0.95
CLIP_RANGE         = 0.2
ENT_COEF           = 0.01          # Entropy coefficient (exploration bonus)
POLICY_KWARGS      = dict(net_arch=[256, 256, 128])

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
MODEL_SAVE_PATH    = "models/ppo_6g_agent"
LOG_DIR            = "logs/"
RESULTS_PATH       = "results/training_results.npz"
