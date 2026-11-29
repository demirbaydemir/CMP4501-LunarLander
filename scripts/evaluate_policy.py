"""Re-evaluate trained agents with different amounts of action noise.

Loads the final checkpoint of every seed in an experiment and plays the same fixed evaluation
start states with epsilon-greedy action selection for each requested epsilon
(epsilon = 0 is the usual greedy evaluation). Nothing is trained or overwritten.

Example:
    python scripts/evaluate_policy.py results/q_learning --epsilons 0 0.05 0.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.agents import make_agent  # noqa: E402
from lunar_rl.config import load_config  # noqa: E402
from lunar_rl.env import make_env  # noqa: E402
from lunar_rl.evaluation import EVAL_SEED_OFFSET, run_episode, summarize_episodes  # noqa: E402
from lunar_rl.models import final_checkpoint  # noqa: E402

METRICS = ["mean_return", "success_rate", "rate_landed_on_pad", "rate_crash", "rate_timeout"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", help="e.g. results/q_learning")
    p.add_argument("--epsilons", type=float, nargs="+", default=[0.0, 0.05])
    p.add_argument("--episodes", type=int, default=100)
    a = p.parse_args()

    exp = Path(a.experiment)
    seed_dirs = sorted(exp.glob("seed_*"))
    results = {}
    for eps in a.epsilons:
        per_seed = []
        for sd in seed_dirs:
            cfg = load_config(sd / "config.yaml")
            env = make_env(cfg)
            agent = make_agent(cfg["agent"], env.action_space.n, seed=int(sd.name.split("_")[1]))
            agent.load(final_checkpoint(sd))
            agent.epsilon = eps
            eps_list = [run_episode(env, agent, seed=EVAL_SEED_OFFSET + i, greedy=(eps == 0))
                        for i in range(a.episodes)]
            per_seed.append(summarize_episodes(eps_list))
            env.close()
        results[eps] = {m: (float(np.mean([s[m] for s in per_seed])), float(np.std([s[m] for s in per_seed])))
                        for m in METRICS}

    print(f"\n{exp.name}: {len(seed_dirs)} seeds x {a.episodes} fixed evaluation episodes, mean ± std over seeds")
    print(f"{'epsilon':>8} | {'return':>14} | {'success':>13} | {'on pad':>13} | {'crash':>13} | {'timeout':>13}")
    for eps, r in results.items():
        cells = [f"{r['mean_return'][0]:6.1f} ± {r['mean_return'][1]:5.1f}"]
        cells += [f"{100 * r[m][0]:4.1f} ± {100 * r[m][1]:4.1f}%" for m in METRICS[1:]]
        print(f"{eps:>8} | " + " | ".join(cells))
    out = exp / "policy_noise_eval.json"
    out.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
