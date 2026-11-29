"""Tabular Q-learning with a discretized state (CMP4501 RL I, slides 38-39).

Update after every transition (s, a, r, s'):

    sample  = r                               if s' is terminal
            = r + gamma * max_a' Q(s', a')    otherwise (also when truncated by the time limit)
    Q(s, a) <- (1 - alpha) * Q(s, a) + alpha * sample

Actions are chosen epsilon-greedily; epsilon decays once per episode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..discretizer import Discretizer
from ..schedules import AlphaSchedule, EpsilonSchedule
from .base import Agent


class QLearningAgent(Agent):
    def __init__(self, cfg: dict, n_actions: int, seed: int):
        super().__init__(cfg, n_actions, seed)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.discretizer = Discretizer(**cfg["discretizer"])
        self.epsilon_schedule = EpsilonSchedule(**cfg.get("exploration", {}))
        self.alpha_schedule = AlphaSchedule(**cfg.get("alpha", {}))
        n = self.discretizer.n_states
        self.Q = np.full((n, n_actions), float(cfg.get("q_init", 0.0)), dtype=np.float32)
        self.N = np.zeros((n, n_actions), dtype=np.int32)  # visit counts N(s, a)
        self.episode = 0
        self.epsilon = self.epsilon_schedule(0)

    def _greedy(self, s: int) -> int:
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())  # random tie-breaking
        return int(best[0] if len(best) == 1 else self.rng.choice(best))

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self._greedy(self.discretizer(obs))

    def update(self, obs, action, reward, next_obs, terminated, truncated) -> None:
        s, s2 = self.discretizer(obs), self.discretizer(next_obs)
        self.N[s, action] += 1
        alpha = self.alpha_schedule(int(self.N[s, action]))
        sample = reward if terminated else reward + self.gamma * float(self.Q[s2].max())
        self.Q[s, action] = (1.0 - alpha) * self.Q[s, action] + alpha * sample

    def end_episode(self) -> None:
        self.episode += 1
        self.epsilon = self.epsilon_schedule(self.episode)

    def stats(self) -> dict:
        return {"epsilon": self.epsilon}

    def coverage(self) -> float:
        """Fraction of discrete states visited at least once."""
        return float((self.N.sum(axis=1) > 0).mean())

    def save(self, path: Path) -> None:
        np.savez_compressed(path, Q=self.Q, N=self.N, episode=self.episode, epsilon=self.epsilon)

    def load(self, path: Path) -> None:
        data = np.load(path)
        self.Q, self.N = data["Q"], data["N"]
        self.episode, self.epsilon = int(data["episode"]), float(data["epsilon"])
