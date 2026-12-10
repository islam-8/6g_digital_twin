"""Random-waypoint mobility: every UE walks in a straight line to a random waypoint at a random
speed, then picks a new waypoint. With probability UE_PAUSE_PROB a UE stands still for a step."""

import numpy as np

from config import AREA_SIZE_M, UE_MAX_SPEED_MS, UE_MIN_SPEED_MS, UE_PAUSE_PROB


class RandomWaypoint:
    def __init__(self, positions: np.ndarray, rng: np.random.Generator) -> None:
        self.positions = np.array(positions, dtype=float)
        self.n = len(self.positions)
        self.waypoints = rng.uniform(0.0, AREA_SIZE_M, size=(self.n, 2))
        self.speeds = rng.uniform(UE_MIN_SPEED_MS, UE_MAX_SPEED_MS, size=self.n)

    def step(self, dt_s: float, rng: np.random.Generator) -> np.ndarray:
        """Advance every UE by ``dt_s`` seconds and return the distance each UE moved (m)."""
        to_target = self.waypoints - self.positions
        distance = np.linalg.norm(to_target, axis=1)
        paused = rng.random(self.n) < UE_PAUSE_PROB
        travel = np.where(paused, 0.0, np.minimum(self.speeds * dt_s, distance))
        direction = to_target / np.maximum(distance, 1e-9)[:, None]
        self.positions = np.clip(self.positions + direction * travel[:, None], 0.0, AREA_SIZE_M)

        arrived = (distance - travel) < 1e-6
        if arrived.any():
            k = int(arrived.sum())
            self.waypoints[arrived] = rng.uniform(0.0, AREA_SIZE_M, size=(k, 2))
            self.speeds[arrived] = rng.uniform(UE_MIN_SPEED_MS, UE_MAX_SPEED_MS, size=k)
        return travel
