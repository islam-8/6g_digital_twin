"""Configuration of the 6G O-RAN digital twin.

Network, slice, channel, traffic, power-model and PPO settings live here so that the environment,
the baselines, the training script and the dashboard always agree on them.
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# NETWORK TOPOLOGY
# ──────────────────────────────────────────────────────────────────────────────
AREA_SIZE_M = 1000  # simulation area: 1 km x 1 km
NUM_GNB = 3  # number of gNodeB base stations
NUM_UE = 30  # total user equipment count
SIM_STEPS = 500  # steps per episode
STEP_DURATION_MS = 1.0  # each step is one 1 ms scheduling interval (TTI)

# gNodeB fixed positions (metres)
GNB_POSITIONS = np.array(
    [
        [250, 250],
        [750, 250],
        [500, 750],
    ],
    dtype=np.float32,
)

GNB_TX_POWER_DBM = 43.0  # maximum transmit power per gNB (dBm)
MIN_TX_POWER_DBM = 23.0  # lowest power the agent may select (dBm)
GNB_HEIGHT_M = 25.0  # tower height (m)
UE_HEIGHT_M = 1.5  # UE height (m)
CARRIER_FREQ_GHZ = 3.5  # carrier frequency (GHz)
BANDWIDTH_MHZ = 100  # nominal carrier bandwidth (MHz)
NUM_PRB = 132  # physical resource blocks per gNB
SCS_KHZ = 60  # subcarrier spacing
PRB_BANDWIDTH_HZ = 12 * SCS_KHZ * 1e3  # 12 subcarriers: 720 kHz, so 132 PRBs span 95.04 MHz
NOISE_FIGURE_DB = 7.0  # UE noise figure
THERMAL_NOISE_DBM = -174 + 10 * np.log10(PRB_BANDWIDTH_HZ) + NOISE_FIGURE_DB  # per PRB

# ──────────────────────────────────────────────────────────────────────────────
# NETWORK SLICING
# ──────────────────────────────────────────────────────────────────────────────
SLICE_CONFIGS = {
    "eMBB": {
        "ue_fraction": 0.5,  # 50 % of the UEs
        "min_tput_mbps": 10.0,  # guaranteed throughput per UE
        "max_latency_ms": 100.0,  # latency budget
        "priority": 2,
        "reward_weight": 0.30,
        "slice_id": 0,
    },
    "URLLC": {
        "ue_fraction": 0.3,  # 30 % of the UEs
        "min_tput_mbps": 1.0,
        "max_latency_ms": 1.0,  # strict latency budget
        "priority": 1,  # highest priority
        "reward_weight": 0.50,
        "slice_id": 1,
    },
    "mMTC": {
        "ue_fraction": 0.2,  # 20 % of the UEs
        "min_tput_mbps": 0.1,
        "max_latency_ms": 500.0,
        "priority": 3,
        "reward_weight": 0.20,
        "slice_id": 2,
    },
}

SLICE_NAMES = list(SLICE_CONFIGS.keys())
NUM_SLICES = len(SLICE_CONFIGS)


def _ue_counts_per_slice() -> list[int]:
    counts = [int(cfg["ue_fraction"] * NUM_UE) for cfg in SLICE_CONFIGS.values()]
    counts[-1] = NUM_UE - sum(counts[:-1])  # rounding remainder goes to the last slice
    return counts


# Slice of every UE: the first 15 UEs are eMBB, the next 9 URLLC, the last 6 mMTC.
UE_SLICE_IDS = np.repeat(np.arange(NUM_SLICES), _ue_counts_per_slice())

# ──────────────────────────────────────────────────────────────────────────────
# CHANNEL MODEL (3GPP TR 38.901, Urban Macro)
# ──────────────────────────────────────────────────────────────────────────────
HE_M = 1.0  # effective environment height for UMa when the UE is below 13 m
SHADOW_STD_DB = 4.0  # log-normal shadowing sigma, LOS
SHADOW_STD_NLOS_DB = 6.0  # log-normal shadowing sigma, NLOS
SHADOW_CORR_DIST_LOS_M = 37.0  # shadow-fading decorrelation distance, LOS
SHADOW_CORR_DIST_NLOS_M = 50.0  # shadow-fading decorrelation distance, NLOS
LOS_CORR_DIST_M = 50.0  # LOS/NLOS state decorrelation distance (first-order Markov assumption)
# Breakpoint distance with effective antenna heights h' = h - hE (TR 38.901, Table 7.4.1-1)
D_BP = 4 * (GNB_HEIGHT_M - HE_M) * (UE_HEIGHT_M - HE_M) * CARRIER_FREQ_GHZ * 1e9 / 3e8
HANDOVER_HYSTERESIS_DB = 3.0  # a UE only changes cell if another one is this much stronger

# Link abstraction: attenuated Shannon capacity
LINK_ALPHA = 0.75  # implementation loss
SE_MAX = 7.4  # bit/s/Hz ceiling (256-QAM at a code rate of about 0.93)
SINR_MIN_DB = -8.0  # below this SINR the link is in outage
PHY_OVERHEAD = 0.8  # share of resource elements that carry user data

# ──────────────────────────────────────────────────────────────────────────────
# UE MOBILITY (random waypoint)
# ──────────────────────────────────────────────────────────────────────────────
UE_MIN_SPEED_MS = 0.5  # pedestrian
UE_MAX_SPEED_MS = 15.0  # vehicle
UE_PAUSE_PROB = 0.05  # probability that a UE stands still during a step
# One 1 ms scheduling step would move a UE by at most 1.5 cm, so an episode would be static.
# Motion is therefore time-compressed: each step advances the UEs by this many milliseconds.
MOBILITY_TIME_SCALE = 20.0

# ──────────────────────────────────────────────────────────────────────────────
# TRAFFIC AND QUEUES
# ──────────────────────────────────────────────────────────────────────────────
MAX_QUEUE_BITS = 1e7  # 10 Mbit buffer per UE; arrivals beyond it are dropped
# Mean Poisson traffic arrival per UE. The eMBB rate is calibrated so that, with a good allocation,
# the three cells run at about 85 % PRB utilisation (a busy hour): 15 eMBB UEs x 30 Mbit/s plus
# URLLC and mMTC is roughly 470 Mbit/s offered to a network of roughly 500-900 Mbit/s capacity
# depending on where the UEs are. At 15 Mbit/s per UE every sensible policy meets every target and
# the allocation problem is trivial; at 45 Mbit/s the network is overloaded for all of them.
ARRIVAL_RATE_MBPS = {
    "eMBB": 30.0,
    "URLLC": 2.0,
    "mMTC": 0.2,
}
PACKET_BITS = {"eMBB": 12_000, "URLLC": 2_000, "mMTC": 800}  # packet size per slice
MAX_LATENCY_MS = 1000.0  # reported latency is capped here

# ──────────────────────────────────────────────────────────────────────────────
# ENERGY MODEL (EARTH, Auer et al., IEEE Wireless Commun. 2011, macro base station)
#   P_in = P0 + delta_p * P_out, P_out <= 20 W
# ──────────────────────────────────────────────────────────────────────────────
BS_STATIC_POWER_W = 130.0
BS_LOAD_SLOPE = 4.7

# ──────────────────────────────────────────────────────────────────────────────
# OBSERVATION / REWARD
# ──────────────────────────────────────────────────────────────────────────────
SINR_NORM_CENTER_DB = 10.0  # normalised SINR = (SINR_dB - 10) / 20, so [-10, 30] dB maps to [-1, 1]
SINR_NORM_SCALE_DB = 20.0
ENERGY_WEIGHT = 0.05  # weight of the energy term in the reward

# ──────────────────────────────────────────────────────────────────────────────
# PPO TRAINING HYPERPARAMETERS
# ──────────────────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS = 500_000
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 256
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01  # entropy coefficient (exploration bonus)
POLICY_KWARGS = dict(net_arch=[256, 256, 128])

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
MODEL_SAVE_PATH = "models/ppo_6g_agent"
LOG_DIR = "logs/"
RESULTS_DIR = "results"
RESULTS_PATH = "results/comparison.json"
