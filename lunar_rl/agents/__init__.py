"""Agent registry. To add a method: write a class implementing ``Agent`` and register it here."""

from .base import Agent
from .baselines import HeuristicAgent, RandomAgent
from .q_learning import QLearningAgent


def _dqn():
    # Imported only when used, so the tabular code does not need PyTorch.
    from .dqn import DQNAgent
    return DQNAgent


AGENTS = {
    "random": RandomAgent,
    "heuristic": HeuristicAgent,
    "q_learning": QLearningAgent,
    "dqn": _dqn,
}
LAZY = {"dqn"}


def make_agent(agent_cfg: dict, n_actions: int, seed: int) -> Agent:
    kind = agent_cfg["type"]
    if kind not in AGENTS:
        raise ValueError(f"Unknown agent type {kind!r}. Available: {sorted(AGENTS)}")
    cls = AGENTS[kind]() if kind in LAZY else AGENTS[kind]
    return cls(agent_cfg, n_actions, seed)
