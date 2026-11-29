"""Exploration (epsilon) and learning-rate (alpha) schedules."""

from __future__ import annotations


class EpsilonSchedule:
    """epsilon as a function of the episode index k.

    * exponential: eps_k = max(eps_min, eps_start * decay**k)
    * linear:      eps_k = max(eps_min, eps_start - (eps_start - eps_min) * k / decay_episodes)
    * constant:    eps_k = eps_start
    """

    def __init__(self, type: str = "exponential", eps_start: float = 1.0, eps_min: float = 0.05,
                 decay: float = 0.9995, decay_episodes: int = 10_000):
        if type not in ("exponential", "linear", "constant"):
            raise ValueError(f"Unknown epsilon schedule: {type}")
        self.type, self.eps_start, self.eps_min = type, eps_start, eps_min
        self.decay, self.decay_episodes = decay, decay_episodes

    def __call__(self, k: int) -> float:
        if self.type == "constant":
            return self.eps_start
        if self.type == "exponential":
            return max(self.eps_min, self.eps_start * self.decay ** k)
        frac = min(1.0, k / self.decay_episodes)
        return max(self.eps_min, self.eps_start - (self.eps_start - self.eps_min) * frac)


class AlphaSchedule:
    """Learning rate as a function of the visit count n = N(s, a).

    * constant: alpha = value
    * visit:    alpha = max(min, k / (k + n))   (decreasing rate, CMP4501 RL I, slide 48)
    """

    def __init__(self, type: str = "visit", value: float = 0.1, k: float = 10.0, min: float = 0.01):
        if type not in ("constant", "visit"):
            raise ValueError(f"Unknown alpha schedule: {type}")
        self.type, self.value, self.k, self.min = type, value, k, min

    def __call__(self, n: int) -> float:
        if self.type == "constant":
            return self.value
        return max(self.min, self.k / (self.k + n))
