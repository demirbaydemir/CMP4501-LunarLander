"""Mapping the continuous LunarLander observation to a discrete state index.

phi: R^8 -> {0, ..., K-1}. Each of the six continuous variables is clipped to [low, high]
and split into bins; each leg-contact flag adds a factor of 2.
"""

from __future__ import annotations

import numpy as np

VARIABLES = ["x", "y", "vx", "vy", "angle", "angular_velocity"]


class Discretizer:
    def __init__(self, bins, low=None, high=None, edges=None, include_legs: bool = True,
                 type: str = "uniform"):
        self.include_legs = include_legs
        if type == "uniform":
            bins = list(bins)
            if len(bins) != len(VARIABLES):
                raise ValueError(f"Need {len(VARIABLES)} bin counts, got {len(bins)}")
            low = np.asarray(low, dtype=np.float64)
            high = np.asarray(high, dtype=np.float64)
            # Inner edges only: n bins need n-1 cut points.
            self.edges = [np.linspace(lo, hi, n + 1)[1:-1] for lo, hi, n in zip(low, high, bins)]
        elif type == "edges":
            # Explicit inner cut points per variable, e.g. finer bins near the ground.
            self.edges = [np.asarray(e, dtype=np.float64) for e in edges]
        else:
            raise ValueError(f"Unknown discretizer type: {type}")
        self.dims = [len(e) + 1 for e in self.edges] + ([2, 2] if include_legs else [])
        self.n_states = int(np.prod(self.dims))

    def __call__(self, obs) -> int:
        idx = [int(np.searchsorted(e, obs[i], side="right")) for i, e in enumerate(self.edges)]
        if self.include_legs:
            idx += [int(obs[6] > 0.5), int(obs[7] > 0.5)]
        return int(np.ravel_multi_index(idx, self.dims))

    def describe(self) -> dict:
        return {"dims": self.dims, "n_states": self.n_states,
                "edges": {v: e.round(4).tolist() for v, e in zip(VARIABLES, self.edges)}}
