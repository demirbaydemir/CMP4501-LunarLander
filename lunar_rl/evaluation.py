"""Greedy evaluation of an agent on a fixed set of start conditions."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .env import OUTCOMES, classify_outcome

EVAL_SEED_OFFSET = 10_000  # eval episodes use seeds 10000, 10001, ... for every method
SUCCESS_RETURN = 200.0     # the environment's "solved" threshold for one episode


def run_episode(env, agent, seed: int | None = None, greedy: bool = True,
                learn: bool = False, frames: list | None = None) -> dict:
    """Play one episode. Returns the ORIGINAL environment return plus episode statistics."""
    obs, _ = env.reset(seed=seed)
    env_return = shaped_return = 0.0
    length = main_steps = side_steps = 0
    terminated = truncated = False
    if frames is not None:
        frames.append(env.render())
    while not (terminated or truncated):
        action = agent.act(obs, greedy=greedy)
        next_obs, reward, terminated, truncated, info = env.step(action)
        if learn:
            agent.update(obs, action, reward, next_obs, terminated, truncated)
        env_return += info.get("env_reward", reward)
        shaped_return += reward
        length += 1
        main_steps += action == 2
        side_steps += action in (1, 3)
        obs = next_obs
        if frames is not None:
            frames.append(env.render())
    return {
        "env_return": env_return,
        "shaped_return": shaped_return,
        "length": length,
        "outcome": classify_outcome(env, obs, terminated, truncated),
        "main_engine_steps": int(main_steps),
        "side_engine_steps": int(side_steps),
    }


def evaluate(env, agent, n_episodes: int, seed_offset: int = EVAL_SEED_OFFSET) -> list[dict]:
    return [run_episode(env, agent, seed=seed_offset + i, greedy=True) for i in range(n_episodes)]


def summarize_episodes(episodes: list[dict]) -> dict:
    returns = np.array([e["env_return"] for e in episodes])
    counts = Counter(e["outcome"] for e in episodes)
    n = len(episodes)
    out = {
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "success_rate": float((returns >= SUCCESS_RETURN).mean()),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
    }
    out.update({f"rate_{o}": counts.get(o, 0) / n for o in OUTCOMES})
    return out
