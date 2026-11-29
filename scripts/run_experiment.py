"""Run one experiment (a config) over several seeds in parallel.

Examples:
    python scripts/run_experiment.py configs/random.yaml
    python scripts/run_experiment.py configs/q_learning.yaml --workers 5
    python scripts/run_experiment.py configs/q_learning.yaml --name q_fast_decay \
        --set agent.exploration.decay=0.999

Results go to results/<name>/seed_<k>/ and results/<name>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.aggregate import aggregate_experiment  # noqa: E402
from lunar_rl.config import apply_overrides, load_config, save_config  # noqa: E402
from lunar_rl.trainer import train_one_seed  # noqa: E402


def _run(args):
    cfg, seed, out_dir, verbose = args
    return train_one_seed(cfg, seed, out_dir, verbose=verbose)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--name", help="experiment name (default: name in the config)")
    p.add_argument("--seeds", type=int, nargs="+", help="override the seed list")
    p.add_argument("--workers", type=int, default=1, help="parallel processes (one seed each)")
    p.add_argument("--set", dest="overrides", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. agent.gamma=0.95")
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    cfg = apply_overrides(load_config(a.config), a.overrides)
    if a.name:
        cfg["name"] = a.name
    seeds = a.seeds or cfg.get("seeds", [0])
    exp_dir = Path(a.results) / cfg["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp_dir / "config.yaml")

    jobs = [(cfg, s, exp_dir / f"seed_{s}", not a.quiet) for s in seeds]
    if a.workers > 1:
        with Pool(min(a.workers, len(jobs))) as pool:
            pool.map(_run, jobs)
    else:
        for job in jobs:
            _run(job)

    summary = aggregate_experiment(exp_dir)
    f = summary["final"]
    print(f"\n{cfg['name']}: return {f['mean_return']['mean']:.1f} ± {f['mean_return']['std']:.1f}, "
          f"success {100 * f['success_rate']['mean']:.1f} ± {100 * f['success_rate']['std']:.1f}% "
          f"over {len(seeds)} seeds")
    print(json.dumps(summary["episodes_to_threshold"], indent=None))


if __name__ == "__main__":
    main()
