"""Re-run every trained agent of the website and the report, and compare with our numbers.

For each experiment in experiments.yaml it loads the trained agent of every seed
(results/<run>/seed_<k>/final_agent.npz), plays the same 100 fixed evaluation episodes we
used (environment seeds 10000-10099, greedy policy, original reward), and prints the result
next to the numbers in the report / on the website. No training.

    python scripts/verify_models.py                 # every model on the website (~10-20 min)
    python scripts/verify_models.py --headline      # only the report's main table (Table 3)
    python scripts/verify_models.py DQN-H1 A9       # selected experiments (ids as on the site)
    python scripts/verify_models.py --five-seed     # also the 5-seed reruns of Q0, A8, A9, DQN-0, DQN-H1

Small differences are expected: Box2D physics differ slightly between platforms, and the
tabular agent breaks ties between equal Q-values at random (in states it never visited),
so its re-evaluation is not bit-identical to the one made right after training.
Writes results/verification.json and results/verification.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.evaluation import EVAL_SEED_OFFSET, evaluate, summarize_episodes  # noqa: E402
from lunar_rl.models import (FIVE_SEED_RUNS, HEADLINE, RESULTS, load_agent, load_experiments,  # noqa: E402
                             reported_final, seed_dirs)

METRICS = [("mean_return", "Return", 1.0), ("success_rate", "Success %", 100.0),
           ("rate_landed_on_pad", "On pad %", 100.0), ("rate_crash", "Crash %", 100.0)]


def eval_seed(task: tuple[str, int]) -> tuple[str, str, dict, dict | None]:
    """Evaluate one seed; runs in a worker process."""
    seed_dir, n_episodes = Path(task[0]), task[1]
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    _, env, agent = load_agent(seed_dir)
    eps = evaluate(env, agent, n_episodes, seed_offset=EVAL_SEED_OFFSET)
    env.close()
    return seed_dir.parent.name, seed_dir.name, summarize_episodes(eps), reported_final(seed_dir)


def mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ids", nargs="*", help="experiment ids, e.g. DQN-H1 A9 (default: all)")
    p.add_argument("--headline", action="store_true", help="only the report's main comparison")
    p.add_argument("--five-seed", action="store_true", help="also evaluate the 5-seed reruns")
    p.add_argument("--episodes", type=int, default=100, help="evaluation episodes per seed (default 100)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = p.parse_args()

    exps = load_experiments()
    if a.headline:
        exps = [e for i in HEADLINE for e in exps if e["id"] == i]
    elif a.ids:
        wanted = {i.lower() for i in a.ids}
        exps = [e for e in exps if e["id"].lower() in wanted]
        if not exps:
            raise SystemExit("None of these ids is in experiments.yaml.")

    # (label, experiment, run folder) rows, in website order
    rows = []
    for e in exps:
        rows.append((e["id"], e, e["results"]))
        if a.five_seed and e["id"] in FIVE_SEED_RUNS:
            rows.append((f"{e['id']} (5 seeds)", e, FIVE_SEED_RUNS[e["id"]]))
    missing = [r for _, _, r in rows if not seed_dirs(RESULTS / r)]
    if missing:
        raise SystemExit(f"Missing results folders: {missing}")

    tasks = sorted({(str(sd), a.episodes) for _, _, r in rows for sd in seed_dirs(RESULTS / r)})
    print(f"Evaluating {len(rows)} runs, {len(tasks)} trained agents x {a.episodes} episodes "
          f"with {a.workers} workers...", flush=True)
    start = time.time()
    per_run: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (run, seed, ours, reported) in enumerate(pool.map(eval_seed, tasks), 1):
            per_run.setdefault(run, []).append((seed, ours, reported))
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.time() - start:.0f} s)", flush=True)

    out_rows = []
    head = f"{'Experiment':<16}{'Seeds':>6}  " + "  ".join(f"{lab:>27}" for _, lab, _ in METRICS)
    sub = f"{'':<16}{'':>6}  " + "  ".join(f"{'now':>13} {'reported':>13}" for _ in METRICS)
    print("\n" + head + "\n" + sub + "\n" + "-" * len(head))
    md = ["| Experiment | Seeds | " + " | ".join(f"{lab} now | {lab} reported" for _, lab, _ in METRICS) + " |",
          "|---|---|" + "---|---|" * len(METRICS)]
    for label, e, run in rows:
        seeds = sorted(per_run[run], key=lambda t: int(t[0].split("_")[1]))
        rec = {"id": label, "title": e["title"], "results": run, "n_seeds": len(seeds), "metrics": {},
               "per_seed": {s: {"now": o, "reported": r} for s, o, r in seeds}}
        cells, mcells = [], []
        for key, _, scale in METRICS:
            now = mean_std([o[key] * scale for _, o, _ in seeds])
            rep_vals = [r[key] * scale for _, _, r in seeds if r]
            rep = mean_std(rep_vals) if rep_vals else None
            rec["metrics"][key] = {"now": now, "reported": rep}
            fmt = (lambda m: f"{m[0]:7.1f} ±{m[1]:5.1f}") if key == "mean_return" else (lambda m: f"{m[0]:6.1f} ±{m[1]:5.1f}")
            cells.append(f"{fmt(now):>13} {fmt(rep) if rep else '-':>13}")
            mcells += [fmt(now).strip(), fmt(rep).strip() if rep else "-"]
        print(f"{label:<16}{len(seeds):>6}  " + "  ".join(cells))
        md.append(f"| {label} | {len(seeds)} | " + " | ".join(mcells) + " |")
        out_rows.append(rec)

    print(f"\nnow = this run, reported = numbers in the report and on the website (mean ± std over seeds, "
          f"{a.episodes} fixed evaluation episodes per seed). Took {time.time() - start:.0f} s.")
    (RESULTS / "verification.json").write_text(json.dumps(out_rows, indent=2))
    (RESULTS / "verification.md").write_text("\n".join(md) + "\n")
    print("Saved results/verification.json and results/verification.md")


if __name__ == "__main__":
    main()
