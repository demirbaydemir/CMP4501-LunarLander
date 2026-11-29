"""Train and evaluate one (config, seed) pair and write all logs to disk."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .agents import make_agent
from .config import save_config
from .env import make_env
from .evaluation import evaluate, run_episode, summarize_episodes

TRAIN_FIELDS = ["episode", "env_return", "shaped_return", "length", "outcome",
                "main_engine_steps", "side_engine_steps", "epsilon", "total_steps"]
CONVERGENCE_THRESHOLDS = [0, 100, 200]
MOVING_AVERAGE = 100


def episodes_to_threshold(returns: np.ndarray, threshold: float, window: int = MOVING_AVERAGE):
    """First episode (1-based) at which the moving average of training returns reaches threshold."""
    if len(returns) < window:
        return None
    ma = np.convolve(returns, np.ones(window) / window, mode="valid")
    hits = np.flatnonzero(ma >= threshold)
    return int(hits[0] + window) if len(hits) else None


def steps_to_threshold(returns: np.ndarray, cum_steps: np.ndarray, threshold: float,
                       window: int = MOVING_AVERAGE):
    """Environment steps used until the moving average first reaches threshold.
    Lets methods with very different episode counts (tabular vs. DQN) be compared."""
    ep = episodes_to_threshold(returns, threshold, window)
    return int(cum_steps[ep - 1]) if ep is not None else None


def train_one_seed(cfg: dict, seed: int, out_dir: Path, verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    env = make_env(cfg)
    eval_env = make_env(cfg)
    env.action_space.seed(seed)
    agent = make_agent(cfg["agent"], env.action_space.n, seed)

    tcfg = cfg.get("training", {})
    n_episodes = int(tcfg.get("episodes", 0)) if agent.learns else 0
    # Optional budget in environment steps (used for DQN); training stops at whichever of
    # `episodes` / `max_steps` is reached first.
    max_steps = int(tcfg["max_steps"]) if agent.learns and tcfg.get("max_steps") else None
    eval_every = int(tcfg.get("eval_every", 500))
    eval_episodes = int(tcfg.get("eval_episodes", 20))
    fractions = sorted(tcfg.get("checkpoints", [1.0]))
    if max_steps:   # checkpoints when the step count crosses each fraction of max_steps
        checkpoint_steps = [max(1, round(f * max_steps)) for f in fractions]
        checkpoint_eps = set()
    else:
        checkpoint_steps = []
        checkpoint_eps = {max(1, round(f * n_episodes)) for f in fractions} if n_episodes else set()

    start = time.time()
    train_returns = []
    cum_steps = []
    train_steps = 0
    episodes_done = 0
    eval_rows = []
    with open(out_dir / "train.csv", "w", newline="") as f_train:
        writer = csv.DictWriter(f_train, fieldnames=TRAIN_FIELDS)
        writer.writeheader()
        for ep in range(1, n_episodes + 1):
            # Seed only the first reset; later resets continue the env's own RNG stream.
            stats = run_episode(env, agent, seed=seed if ep == 1 else None,
                                greedy=False, learn=True)
            agent.end_episode()
            episodes_done = ep
            train_returns.append(stats["env_return"])
            prev_steps = train_steps
            train_steps += stats["length"]
            cum_steps.append(train_steps)
            writer.writerow({"episode": ep, **{k: stats[k] for k in TRAIN_FIELDS[1:-2]},
                             "epsilon": agent.stats().get("epsilon", ""),
                             "total_steps": train_steps})
            last = ep == n_episodes or (max_steps is not None and train_steps >= max_steps)

            if ep % eval_every == 0 or last:
                row = {"episode": ep, "total_steps": train_steps,
                       **summarize_episodes(evaluate(eval_env, agent, eval_episodes))}
                if hasattr(agent, "coverage"):
                    row["coverage"] = agent.coverage()
                eval_rows.append(row)
                if verbose:
                    ma = np.mean(train_returns[-MOVING_AVERAGE:])
                    print(f"[{cfg['name']} seed {seed}] ep {ep:>6}  train MA{MOVING_AVERAGE} "
                          f"{ma:8.1f}  eval {row['mean_return']:8.1f}  "
                          f"success {row['success_rate']:.2f}  eps {agent.stats().get('epsilon', 0):.3f}",
                          flush=True)
            crossed = any(prev_steps < c <= train_steps for c in checkpoint_steps)
            if ep in checkpoint_eps or crossed or (last and max_steps):
                agent.save(out_dir / "checkpoints" / f"ep{ep:06d}.npz")
            if last:
                break

    if eval_rows:
        with open(out_dir / "eval.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(eval_rows[0]))
            writer.writeheader()
            writer.writerows(eval_rows)

    # Final greedy evaluation on fixed eval seeds.
    final = evaluate(eval_env, agent, int(cfg.get("final_eval_episodes", 100)))
    with open(out_dir / "final_eval.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows(final)

    returns = np.asarray(train_returns)
    steps_arr = np.asarray(cum_steps)
    summary = {
        "name": cfg["name"],
        "seed": seed,
        "train_episodes": episodes_done,
        "train_steps": train_steps,
        "wall_time_s": round(time.time() - start, 1),
        "final": summarize_episodes(final),
        "episodes_to_threshold": {str(t): episodes_to_threshold(returns, t)
                                  for t in CONVERGENCE_THRESHOLDS} if episodes_done else {},
        "steps_to_threshold": {str(t): steps_to_threshold(returns, steps_arr, t)
                               for t in CONVERGENCE_THRESHOLDS} if episodes_done else {},
    }
    if hasattr(agent, "coverage"):
        summary["coverage"] = agent.coverage()
        summary["n_states"] = agent.discretizer.n_states
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    env.close()
    eval_env.close()
    return summary
