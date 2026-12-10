"""Gymnasium environment of the O-RAN digital twin: 3 gNodeBs, 30 mobile UEs, 3 network slices.

One step is one 1 ms scheduling interval. The agent (an xApp in the near-real-time RIC) chooses,
for every gNB, how its PRBs are split between the slices and how much power it transmits.

Observation (126 values, all in [-1, 1] or [0, 1])
    SINR per UE, queue fill per UE, UE position (x, y), PRB usage per slice, TX power per gNB.
Action (12 values in [0, 1])
    PRB preference per (slice, gNB), index ``slice * NUM_GNB + gnb``, normalised per gNB;
    TX power fraction per gNB, mapped linearly to 23..43 dBm.

Model summary (see the README for the limits of each part)
    * 3GPP TR 38.901 UMa path loss with LOS probability, correlated shadowing, 3 dB handover
      hysteresis, inter-cell interference scaled by the neighbours' PRB load.
    * Attenuated-Shannon link abstraction, 60 kHz PRBs, Poisson packet arrivals, finite buffers.
    * Within a slice and cell the PRBs are shared max-min fairly (equal share, capped at demand).
    * Reward: per slice 0.5 * throughput term + 0.5 * latency term, weighted 0.3 / 0.5 / 0.2, plus a
      small energy term (see ``_reward_and_kpis``).
    * Latency is a fluid queueing estimate: the time to drain a UE's backlog at its current rate.
    * Energy follows the EARTH macro-base-station model.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import config as cfg
from config import (
    AREA_SIZE_M,
    ARRIVAL_RATE_MBPS,
    BS_LOAD_SLOPE,
    BS_STATIC_POWER_W,
    CARRIER_FREQ_GHZ,
    ENERGY_WEIGHT,
    GNB_HEIGHT_M,
    GNB_TX_POWER_DBM,
    HANDOVER_HYSTERESIS_DB,
    LOS_CORR_DIST_M,
    MAX_LATENCY_MS,
    MAX_QUEUE_BITS,
    MIN_TX_POWER_DBM,
    MOBILITY_TIME_SCALE,
    NUM_GNB,
    NUM_PRB,
    NUM_SLICES,
    NUM_UE,
    PACKET_BITS,
    PHY_OVERHEAD,
    PRB_BANDWIDTH_HZ,
    SIM_STEPS,
    SINR_NORM_CENTER_DB,
    SINR_NORM_SCALE_DB,
    SLICE_CONFIGS,
    SLICE_NAMES,
    STEP_DURATION_MS,
    THERMAL_NOISE_DBM,
    UE_HEIGHT_M,
    UE_SLICE_IDS,
)
from env import channel
from env.mobility import RandomWaypoint

__all__ = ["SixGNetworkEnv", "SymmetricActions", "UE_SLICE_IDS", "make_env", "OBS_DIM", "ACTION_DIM"]

N_PRB_ACTIONS = NUM_SLICES * NUM_GNB
ACTION_DIM = N_PRB_ACTIONS + NUM_GNB
OBS_DIM = 2 * NUM_UE + 2 * NUM_UE + NUM_SLICES + NUM_GNB  # SINR, queue, positions, usage, power
MIN_UE_GNB_DISTANCE_M = 35.0  # UEs are not placed closer than this to a tower
MAX_SCHEDULING_ROUNDS = NUM_UE  # water-filling always finishes within one round per UE

_TTI_S = STEP_DURATION_MS * 1e-3
_P_MAX_W = channel.dbm_to_mw(GNB_TX_POWER_DBM) / 1e3
_ENERGY_FULL = BS_STATIC_POWER_W + BS_LOAD_SLOPE * _P_MAX_W
_ENERGY_MIN_FRACTION = BS_STATIC_POWER_W / _ENERGY_FULL  # an idle cell still burns P0


def gnb_energy_fraction(tx_powers_dbm: np.ndarray, loads: np.ndarray) -> float:
    """Mean gNB input power relative to a fully loaded cell at 43 dBm, in [0.58, 1].

    EARTH macro-cell model P_in = P0 + dp * P_out. The radiated power is the configured TX power
    times the share of PRBs that carry data (idle PRBs are not transmitted on).
    """
    p_out_w = channel.dbm_to_mw(tx_powers_dbm) / 1e3 * np.asarray(loads, dtype=float)
    return float(np.mean(BS_STATIC_POWER_W + BS_LOAD_SLOPE * p_out_w) / _ENERGY_FULL)


class SixGNetworkEnv(gym.Env):
    """Digital twin of a 3-cell O-RAN deployment with eMBB, URLLC and mMTC slices."""

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = 0, load_scale: float = 1.0) -> None:
        super().__init__()
        self._init_seed = seed
        self._seeded = False
        self.load_scale = float(load_scale)

        self.gnb_positions = cfg.GNB_POSITIONS.astype(float)
        self.slice_ids = UE_SLICE_IDS
        self.tx_powers_dbm = np.full(NUM_GNB, GNB_TX_POWER_DBM)

        high = np.ones(OBS_DIM, dtype=np.float32)
        low = np.concatenate([-np.ones(NUM_UE), np.zeros(OBS_DIM - NUM_UE)]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(0.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

        # per-UE traffic and QoS parameters, looked up from the slice of each UE
        rate_bps = np.array([ARRIVAL_RATE_MBPS[name] * 1e6 for name in SLICE_NAMES])
        packet_bits = np.array([PACKET_BITS[name] for name in SLICE_NAMES], dtype=float)
        self._packet_bits = packet_bits[self.slice_ids]
        self._packets_per_tti = (rate_bps * _TTI_S / packet_bits)[self.slice_ids] * self.load_scale
        self._weights = np.array([SLICE_CONFIGS[n]["reward_weight"] for n in SLICE_NAMES])
        self._budget_ms = np.array([SLICE_CONFIGS[n]["max_latency_ms"] for n in SLICE_NAMES])
        self._noise_mw = channel.dbm_to_mw(THERMAL_NOISE_DBM)
        self._slice_masks = [self.slice_ids == s for s in range(NUM_SLICES)]

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None and not self._seeded:
            seed = self._init_seed
        super().reset(seed=seed)
        self._seeded = True
        rng = self.np_random

        self.ue_positions = self._random_ue_positions(rng)
        self._mobility = RandomWaypoint(self.ue_positions, rng)
        links = (NUM_UE, NUM_GNB)
        self._shadow = channel.ShadowFading(links, rng)
        self._los = rng.random(links) < channel.los_probability(self._distances_2d())
        self._update_link_gain()
        self.serving_gnb = np.argmax(self._gain_db, axis=1)

        self.queue_bits = np.zeros(NUM_UE)
        self.tx_powers_dbm = np.full(NUM_GNB, GNB_TX_POWER_DBM)
        self.loads = np.full(NUM_GNB, 0.5)  # share of PRBs in use per gNB (interference level)
        self.prb_usage = np.zeros(NUM_SLICES)
        self.sinr_db = self._compute_sinr_db()
        self.t = 0
        return self._observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"action must have shape ({ACTION_DIM},), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or infinite values")
        action = np.clip(action, 0.0, 1.0)
        shares = self._prb_shares(action[:N_PRB_ACTIONS])
        power_fraction = action[N_PRB_ACTIONS:]
        self.tx_powers_dbm = MIN_TX_POWER_DBM + (GNB_TX_POWER_DBM - MIN_TX_POWER_DBM) * power_fraction
        rng = self.np_random

        self._advance_channel(rng)
        arrivals = rng.poisson(self._packets_per_tti) * self._packet_bits
        backlog_before = self.queue_bits + arrivals
        dropped = np.maximum(backlog_before - MAX_QUEUE_BITS, 0.0)
        backlog = backlog_before - dropped

        self.sinr_db = self._compute_sinr_db()
        bits_per_prb = channel.spectral_efficiency(self.sinr_db) * PRB_BANDWIDTH_HZ * _TTI_S * PHY_OVERHEAD
        alloc, demand, used_prb = self._schedule(backlog, bits_per_prb, shares)
        served = np.minimum(backlog, alloc * bits_per_prb)
        self.queue_bits = backlog - served
        self.loads = np.clip(used_prb.reshape(NUM_GNB, NUM_SLICES).sum(axis=1) / NUM_PRB, 0.0, 1.0)
        self.prb_usage = used_prb.reshape(NUM_GNB, NUM_SLICES).sum(axis=0) / (NUM_PRB * NUM_GNB)

        usable = bits_per_prb > 1e-9
        delay_ms = np.where(
            usable & (alloc > 1e-12),
            STEP_DURATION_MS * demand / np.maximum(alloc, 1e-12),
            MAX_LATENCY_MS,
        )
        delay_ms = np.minimum(delay_ms, MAX_LATENCY_MS)

        reward, kpis = self._reward_and_kpis(arrivals, backlog, served, delay_ms, usable)
        self.t += 1
        info = {
            "sinr_db": float(np.mean(self.sinr_db)),
            "arrived_bits": float(arrivals.sum()),
            "served_bits": float(served.sum()),
            "dropped_bits": float(dropped.sum()),
            **kpis,
        }
        return self._observation(), float(reward), False, self.t >= SIM_STEPS, info

    # --------------------------------------------------------------- channel
    def _random_ue_positions(self, rng: np.random.Generator) -> np.ndarray:
        positions = rng.uniform(0.0, AREA_SIZE_M, size=(NUM_UE, 2))
        for _ in range(100):  # re-draw the few UEs that landed on top of a tower
            dist = np.linalg.norm(positions[:, None, :] - self.gnb_positions[None], axis=2)
            too_close = dist.min(axis=1) < MIN_UE_GNB_DISTANCE_M
            if not too_close.any():
                break
            positions[too_close] = rng.uniform(0.0, AREA_SIZE_M, size=(int(too_close.sum()), 2))
        return positions

    def _distances_2d(self) -> np.ndarray:
        return np.linalg.norm(self.ue_positions[:, None, :] - self.gnb_positions[None], axis=2)

    def _update_link_gain(self) -> None:
        """Link gain in dB (negative): minus path loss minus shadowing, per UE-gNB pair."""
        loss = channel.pathloss_db(
            self._distances_2d(), self._los, GNB_HEIGHT_M, UE_HEIGHT_M, CARRIER_FREQ_GHZ
        )
        self._gain_db = -(loss + self._shadow.db(self._los))

    def _advance_channel(self, rng: np.random.Generator) -> None:
        moved = self._mobility.step(STEP_DURATION_MS * 1e-3 * MOBILITY_TIME_SCALE, rng)
        self.ue_positions = self._mobility.positions
        self._shadow.step(moved, self._los, rng)
        # LOS/NLOS state: first-order Markov process in the travelled distance
        p_change = 1.0 - np.exp(-moved / LOS_CORR_DIST_M)
        redraw = rng.random(self._los.shape) < p_change[:, None]
        fresh = rng.random(self._los.shape) < channel.los_probability(self._distances_2d())
        self._los = np.where(redraw, fresh, self._los)
        self._update_link_gain()
        # handover with hysteresis: the strongest link wins only by a margin
        rows = np.arange(NUM_UE)
        best = np.argmax(self._gain_db, axis=1)
        better = self._gain_db[rows, best] > self._gain_db[rows, self.serving_gnb] + HANDOVER_HYSTERESIS_DB
        self.serving_gnb = np.where(better, best, self.serving_gnb)

    def _compute_sinr_db(self) -> np.ndarray:
        """SINR per UE on its serving cell; neighbours interfere in proportion to their PRB load."""
        tx_per_prb_mw = channel.dbm_to_mw(self.tx_powers_dbm - 10.0 * np.log10(NUM_PRB))
        rx_mw = tx_per_prb_mw[None, :] * 10.0 ** (self._gain_db / 10.0)
        rows = np.arange(NUM_UE)
        signal = rx_mw[rows, self.serving_gnb]
        neighbours = np.ones_like(rx_mw)
        neighbours[rows, self.serving_gnb] = 0.0
        interference = (rx_mw * self.loads[None, :] * neighbours).sum(axis=1)
        return 10.0 * np.log10(signal / (interference + self._noise_mw))

    # ------------------------------------------------------------ scheduling
    @staticmethod
    def _prb_shares(raw: np.ndarray) -> np.ndarray:
        """Slice shares per gNB, shape (slices, gNBs); every column sums to one."""
        preference = raw.reshape(NUM_SLICES, NUM_GNB) + 1e-3
        return preference / preference.sum(axis=0, keepdims=True)

    def _schedule(self, backlog: np.ndarray, bits_per_prb: np.ndarray, shares: np.ndarray):
        """Max-min fair PRB sharing inside every (gNB, slice) pool.

        Returns the PRBs given to each UE, the PRBs each UE would need to clear its backlog in
        one interval, and the PRBs actually used per pool (for the interference load).
        """
        pools = NUM_GNB * NUM_SLICES
        group = self.serving_gnb * NUM_SLICES + self.slice_ids
        pool_prb = (shares.T * NUM_PRB).reshape(-1)  # index gnb * NUM_SLICES + slice
        usable = bits_per_prb > 1e-9
        demand = np.where(usable, backlog / np.maximum(bits_per_prb, 1e-9), 0.0)

        alloc = np.zeros(NUM_UE)
        remaining = pool_prb.copy()
        active = demand > 0.0
        for _ in range(MAX_SCHEDULING_ROUNDS):
            if not (active & (remaining[group] > 1e-9)).any():
                break
            n_active = np.bincount(group, weights=active.astype(float), minlength=pools)
            fair = remaining / np.maximum(n_active, 1.0)
            give = np.where(active, np.minimum(demand - alloc, fair[group]), 0.0)
            alloc += give
            remaining -= np.bincount(group, weights=give, minlength=pools)
            active = (demand - alloc) > 1e-9

        # PRBs nobody needs are shared on top, so a served UE finishes earlier within the interval
        backlogged = demand > 0.0
        n_backlogged = np.bincount(group, weights=backlogged.astype(float), minlength=pools)
        spare = np.where(n_backlogged > 0, np.maximum(remaining, 0.0) / np.maximum(n_backlogged, 1.0), 0.0)
        alloc = alloc + np.where(backlogged, spare[group], 0.0)

        total_demand = np.bincount(group, weights=demand, minlength=pools)
        return alloc, demand, np.minimum(total_demand, pool_prb)

    # ---------------------------------------------------- reward, KPIs, state
    def _reward_and_kpis(self, arrivals, backlog, served, delay_ms, usable):
        """Per-slice QoS terms plus the energy term.

        Throughput term: how well the slice keeps up with the traffic that arrived in this
        interval, min(1, served / arrived) mapped to [-1, 1]. Latency term: per-UE log score of
        the delay against the slice budget (+1 at a tenth of the budget, 0 at the budget, -1 at
        ten times the budget), averaged over the UEs that have data waiting; a UE in outage gets
        the minimum.
        """
        tput_mbps, latency_ms, served_ratio, sla_ok, terms = {}, {}, {}, {}, {}
        reward = 0.0
        for s, name in enumerate(SLICE_NAMES):
            mask = self._slice_masks[s]
            arrived_bits = arrivals[mask].sum()
            ratio = 1.0 if arrived_bits <= 0.0 else min(1.0, float(served[mask].sum() / arrived_bits))
            waiting = mask & (backlog > 0.0)
            if waiting.any():
                delay = delay_ms[waiting]
                lat = float(delay.mean())
                score = np.clip(-np.log10(np.maximum(delay, 1e-6) / self._budget_ms[s]), -1.0, 1.0)
                r_lat = float(score.mean())
                met = float(np.mean(delay <= self._budget_ms[s]))
            else:
                lat, r_lat, met = 0.0, 1.0, 1.0
            reward += self._weights[s] * (0.5 * (2.0 * ratio - 1.0) + 0.5 * r_lat)
            terms[name] = {"throughput": 2.0 * ratio - 1.0, "latency": r_lat}
            tput_mbps[name] = float(served[mask].mean() / (STEP_DURATION_MS * 1e3))
            latency_ms[name] = lat
            served_ratio[name] = ratio
            sla_ok[name] = met

        energy = gnb_energy_fraction(self.tx_powers_dbm, self.loads)
        r_energy = (1.0 - energy) / (1.0 - _ENERGY_MIN_FRACTION)
        reward += ENERGY_WEIGHT * r_energy
        terms["energy"] = r_energy
        return reward, {
            "reward_terms": terms,
            "tput_mbps": tput_mbps,
            "latency_ms": latency_ms,
            "served_ratio": served_ratio,
            "sla_ok": sla_ok,
            "outage": float(np.mean(~usable)),
            "energy": energy,
            "prb_usage": self.prb_usage.copy(),
        }

    def _observation(self) -> np.ndarray:
        sinr = np.clip((self.sinr_db - SINR_NORM_CENTER_DB) / SINR_NORM_SCALE_DB, -1.0, 1.0)
        queue = np.clip(self.queue_bits / MAX_QUEUE_BITS, 0.0, 1.0)
        position = np.clip(self.ue_positions / AREA_SIZE_M, 0.0, 1.0).reshape(-1)
        power = (self.tx_powers_dbm - MIN_TX_POWER_DBM) / (GNB_TX_POWER_DBM - MIN_TX_POWER_DBM)
        obs = np.concatenate([sinr, queue, position, self.prb_usage, power])
        return obs.astype(np.float32)


class SymmetricActions(gym.ActionWrapper):
    """Expose the [0, 1] action space as [-1, 1], the range PPO's Gaussian policy is built for."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.action_space = spaces.Box(-1.0, 1.0, shape=env.action_space.shape, dtype=np.float32)

    def action(self, action):
        return (np.asarray(action, dtype=np.float64) + 1.0) / 2.0


def make_env(seed: int = 0, symmetric_actions: bool = True) -> gym.Env:
    """Environment for PPO (actions in [-1, 1]); pass ``symmetric_actions=False`` for raw [0, 1]."""
    env = SixGNetworkEnv(seed=seed)
    return SymmetricActions(env) if symmetric_actions else env
