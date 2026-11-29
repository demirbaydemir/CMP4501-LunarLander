"""Copy the trained agent of every seed into ``results/<run>/seed_<k>/final_agent.npz``.

Training saves several checkpoints per seed in ``checkpoints/`` (not in the repository,
too large). The last one is the agent that was evaluated in the report and on the website;
this script copies it next to the seed's config and summary so the repository ships every
trained agent (a few hundred KB each). Nothing is deleted or retrained.

    python scripts/export_models.py              # all runs under results/
    python scripts/export_models.py dqn_final_10s q_shaped_10s
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.models import FINAL_AGENT, RESULTS, seed_dirs  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="folders under results/ (default: all)")
    a = p.parse_args()

    runs = [RESULTS / r for r in a.runs] if a.runs else sorted(d for d in RESULTS.iterdir() if d.is_dir())
    copied = total = 0
    for run in runs:
        for sd in seed_dirs(run):
            ckpts = sorted((sd / "checkpoints").glob("ep*.npz"))
            if not ckpts:
                continue  # baselines (random, heuristic) have nothing to save
            dst = sd / FINAL_AGENT
            shutil.copy2(ckpts[-1], dst)
            copied += 1
            total += dst.stat().st_size
        print(f"{run.name:<28} {len(seed_dirs(run))} seeds")
    print(f"\nCopied {copied} trained agents ({total / 1e6:.1f} MB) to results/*/seed_*/{FINAL_AGENT}")


if __name__ == "__main__":
    main()
