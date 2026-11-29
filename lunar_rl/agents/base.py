"""Common interface for all agents.

The trainer only talks to agents through this interface, so adding a new method means
writing one new agent class and registering it in ``lunar_rl/agents/__init__.py``.

Agents receive the raw 8-dimensional observation. Tabular agents discretize internally;
function-approximation agents can use the raw state directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Agent:
    learns = True  # False for fixed baselines: the trainer then skips training

    def __init__(self, cfg: dict, n_actions: int, seed: int):
        self.cfg = cfg
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy: bool = False) -> int:
        raise NotImplementedError

    def update(self, obs, action, reward, next_obs, terminated: bool, truncated: bool) -> None:
        """Called after every environment step during training."""

    def end_episode(self) -> None:
        """Called once at the end of every training episode (advance schedules here)."""

    def stats(self) -> dict:
        """Scalars logged with every training episode, e.g. epsilon."""
        return {}

    def save(self, path: Path) -> None:
        """Save everything needed to reproduce the greedy policy."""

    def load(self, path: Path) -> None:
        pass
