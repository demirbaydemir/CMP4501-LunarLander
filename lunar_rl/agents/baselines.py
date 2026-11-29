"""Reference agents: a uniformly random policy and the hand-written Gymnasium controller."""

from __future__ import annotations

from types import SimpleNamespace

from gymnasium.envs.box2d.lunar_lander import heuristic

from .base import Agent


class RandomAgent(Agent):
    """Lower reference point: picks each of the 4 actions with equal probability."""

    learns = False

    def act(self, obs, greedy: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))


class HeuristicAgent(Agent):
    """Upper reference point: the PID-style controller shipped with Gymnasium."""

    learns = False
    _fake_env = SimpleNamespace(unwrapped=SimpleNamespace(continuous=False))

    def act(self, obs, greedy: bool = False) -> int:
        return int(heuristic(self._fake_env, obs))
