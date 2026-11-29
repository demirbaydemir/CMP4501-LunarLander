"""Watch a trained agent land, live in a window.

    python scripts/watch.py                       # our best agent (final DQN), 10 episodes
    python scripts/watch.py A9                    # final tabular Q-learning agent
    python scripts/watch.py Q0 --episodes 5       # tabular baseline (uniform bins)
    python scripts/watch.py DQN-H1 --seed 3       # a specific training seed
    python scripts/watch.py --random-starts       # new start states instead of the evaluation ones
    python scripts/watch.py --list                # all models you can watch

A model is an experiment id from the website (e.g. DQN-H1, A9, Q0, R for random, H for the
hand-written controller). By default it shows the training seed whose score is closest to
the average over seeds, on the same fixed start states used for evaluation (environment
seeds 10000, 10001, ...), so what you see matches the numbers in the report. Close the
window or press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.evaluation import EVAL_SEED_OFFSET, run_episode  # noqa: E402
from lunar_rl.models import BEST, load_agent, load_experiments, representative_seed, resolve, seed_dirs  # noqa: E402


def list_models():
    print(f"{'id':<9} {'seeds':>5}  title")
    for e in load_experiments():
        print(f"{e['id']:<9} {e.get('seeds', ''):>5}  {e['title']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", default=BEST, help=f"experiment id (default: {BEST}, our best agent)")
    p.add_argument("--episodes", type=int, default=10, help="number of landings to show (default 10)")
    p.add_argument("--seed", type=int, default=None, help="training seed (default: the most typical one)")
    p.add_argument("--start", type=int, default=0, help="first evaluation start state (default 0)")
    p.add_argument("--random-starts", action="store_true", help="random start states instead")
    p.add_argument("--list", action="store_true", help="list the models and exit")
    a = p.parse_args()

    if a.list:
        list_models()
        return

    exp, run_dir = resolve(a.model)
    if a.seed is None:
        seed_dir = representative_seed(run_dir)
    else:
        seed_dir = run_dir / f"seed_{a.seed}"
        if not seed_dir.is_dir():
            raise SystemExit(f"No seed {a.seed} in {run_dir}; available: "
                             f"{[int(d.name.split('_')[1]) for d in seed_dirs(run_dir)]}")
    title = exp["title"] if exp else run_dir.name
    print(f"{exp['id'] if exp else run_dir.name}: {title}  ({run_dir.name}/{seed_dir.name})")

    _, env, agent = load_agent(seed_dir, render_mode="human")
    outcomes, returns = Counter(), []
    try:
        for i in range(a.episodes):
            start = None if a.random_starts else EVAL_SEED_OFFSET + a.start + i
            stats = run_episode(env, agent, seed=start, greedy=True)
            outcomes[stats["outcome"]] += 1
            returns.append(stats["env_return"])
            where = "random start" if start is None else f"start state {start - EVAL_SEED_OFFSET}"
            print(f"  episode {i + 1:>2} ({where:>15}): {stats['outcome']:<15} return {stats['env_return']:7.1f}"
                  f"   steps {stats['length']}")
    except KeyboardInterrupt:
        print("  stopped")
    finally:
        env.close()
    if returns:
        print(f"\n{len(returns)} episodes, mean return {sum(returns) / len(returns):.1f}; "
              + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()))


if __name__ == "__main__":
    main()
