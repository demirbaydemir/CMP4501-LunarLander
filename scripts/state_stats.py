"""Collect the range of each state variable under the random and heuristic policies.

Used to choose the discretization ranges (low/high) in the config.

    python scripts/state_stats.py --episodes 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.agents import make_agent  # noqa: E402
from lunar_rl.env import make_env  # noqa: E402

NAMES = ["x", "y", "vx", "vy", "angle", "ang_vel", "leg_l", "leg_r"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    a = p.parse_args()
    cfg = {"env": {"id": "LunarLander-v3"}}
    for policy in ("random", "heuristic"):
        env = make_env(cfg)
        agent = make_agent({"type": policy}, env.action_space.n, seed=0)
        obs_log = []
        for ep in range(a.episodes):
            obs, _ = env.reset(seed=ep)
            done = False
            while not done:
                obs, _, term, trunc, _ = env.step(agent.act(obs))
                obs_log.append(obs)
                done = term or trunc
        O = np.array(obs_log)
        print(f"\n{policy}: {len(O)} states from {a.episodes} episodes")
        print(f"{'var':>8} {'min':>7} {'p1':>7} {'p5':>7} {'p50':>7} {'p95':>7} {'p99':>7} {'max':>7}")
        for i, n in enumerate(NAMES[:6]):
            q = np.percentile(O[:, i], [0, 1, 5, 50, 95, 99, 100])
            print(f"{n:>8} " + " ".join(f"{v:7.2f}" for v in q))


if __name__ == "__main__":
    main()
