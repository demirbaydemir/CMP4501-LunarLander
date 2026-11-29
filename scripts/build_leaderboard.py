"""Build the data file for the project website.

Reads
  experiments.yaml                      one entry per experiment (text, lineage, verdict)
  results/<folder>/summary.json         aggregated metrics (mean / std over seeds)
  results/<folder>/seed_*/train.csv     training returns  -> learning curve (100-episode MA)
  results/<folder>/seed_*/eval.csv      periodic greedy evaluation -> greedy-eval curve
  results/analysis/touchdown.json       optional, from scripts/touchdown_analysis.py
  videos/<folder>/*.mp4                 recorded greedy episodes

Writes (only inside the output folder, default website/public/)
  website/public/data/leaderboard.json     everything the website shows
  website/public/media/<folder>/*.mp4      copies of the videos (videos/ itself is git-ignored)

Every number on the website comes from this file, so the page always shows what the code
produced. Nothing in results/ or videos/ is changed.

Usage (from the project root):
  python scripts/build_leaderboard.py
  python scripts/build_leaderboard.py --out website/public --no-videos
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

MA_WINDOW = 100        # same window as lunar_rl/trainer.py (MOVING_AVERAGE)
CURVE_STEP = 200       # at most one learning-curve point every CURVE_STEP episodes

# Some experiments were run twice: once with 5 seeds (as an ablation) and once with 10 seeds
# (final comparison). experiments.yaml points to the 10-seed folder. The 5-seed folder is
# what the 5-seed ablations were compared against, so the experiment pages use it for the
# "change vs. parent" numbers (same number of seeds on both sides).
FIVE_SEED_RUNS = {
    "Q0": "q_learning",
    "A8": "abl_angle_ground_pad_bins",
    "A9": "abl_low_far_shaping",
    "R": "random",
    "H": "heuristic",
    "DQN-0": "dqn",
    "DQN-H1": "dqn6_lr_1e-4",
}

# Learning curves against environment steps (log scale) so that methods with very different
# episode counts (tabular ~20,000 episodes, DQN ~500) can share one axis.
STEP_GRID_POINTS = 80
CONVERGENCE_THRESHOLDS = ["0", "100", "200"]
PER_SEED_KEYS = ["mean_return", "success_rate", "rate_landed_on_pad", "rate_crash", "rate_timeout"]

METRICS = [
    # key in summary["final"], short label, is it a rate (0..1)?, higher is better?
    ("mean_return", "Return", False, True),
    ("success_rate", "Success (return ≥ 200)", True, True),
    ("rate_landed_on_pad", "Landed on pad", True, True),
    ("rate_landed_off_pad", "Landed off pad", True, False),
    ("rate_crash", "Crash", True, False),
    ("rate_out_of_bounds", "Out of bounds", True, False),
    ("rate_timeout", "Timeout (hovering)", True, False),
    ("mean_length", "Episode length (steps)", False, None),
]

VIDEO_RE = re.compile(
    r"seed_(?P<seed>\d+)_(?P<ckpt>[^_]+)_ep(?P<ep>\d+)_(?P<outcome>.+)_(?P<ret>-?\d+)\.mp4$"
)


def mean_std(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return None, None
    m = sum(values) / len(values)
    s = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))  # population std, like numpy
    return m, s


def seed_dirs(folder: Path):
    return sorted((p for p in folder.glob("seed_*") if p.is_dir()),
                  key=lambda p: int(p.name.split("_")[1]))


def read_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def learning_curve(folder: Path):
    """100-episode moving average of the training return (original reward), mean ± std over seeds."""
    per_seed = []
    for sd in seed_dirs(folder):
        path = sd / "train.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        if not rows:
            continue
        returns = [float(r["env_return"]) for r in rows]
        ma, run = [], 0.0
        for i, r in enumerate(returns):
            run += r
            if i >= MA_WINDOW:
                run -= returns[i - MA_WINDOW]
            ma.append(run / min(i + 1, MA_WINDOW) if i + 1 >= MA_WINDOW else None)
        per_seed.append(ma)
    if not per_seed:
        return None
    n = min(len(s) for s in per_seed)
    # ~100 points per curve: every 200 episodes for tabular runs (20,000 episodes), every few for DQN (~500)
    step = max(1, min(CURVE_STEP, (n - MA_WINDOW) // 100))
    episodes = list(range(MA_WINDOW, n + 1, step))
    if episodes and episodes[-1] != n:
        episodes.append(n)
    mean, std = [], []
    for ep in episodes:
        m, s = mean_std([seed[ep - 1] for seed in per_seed])
        mean.append(round(m, 2))
        std.append(round(s, 2))
    return {"episode": episodes, "mean": mean, "std": std, "n_seeds": len(per_seed),
            "window": MA_WINDOW}


def learning_curve_steps(folder: Path):
    """Same moving average as learning_curve, but against cumulative environment steps,
    interpolated onto one log-spaced grid shared by all seeds."""
    per_seed = []
    for sd in seed_dirs(folder):
        path = sd / "train.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        if len(rows) < MA_WINDOW:
            continue
        returns = [float(r["env_return"]) for r in rows]
        steps, total = [], 0
        for r in rows:
            total += int(float(r["length"]))
            steps.append(total)
        ma, run = [], 0.0
        for i, r in enumerate(returns):
            run += r
            if i >= MA_WINDOW:
                run -= returns[i - MA_WINDOW]
            ma.append(run / MA_WINDOW)
        per_seed.append((steps[MA_WINDOW - 1:], ma[MA_WINDOW - 1:]))
    if not per_seed:
        return None
    lo = max(s[0][0] for s in per_seed)
    hi = min(s[0][-1] for s in per_seed)
    if hi <= lo:
        return None
    grid = [lo * (hi / lo) ** (i / (STEP_GRID_POINTS - 1)) for i in range(STEP_GRID_POINTS)]

    def interp(xs, ys, x):
        # xs increasing; binary search
        a, b = 0, len(xs) - 1
        while b - a > 1:
            mid = (a + b) // 2
            if xs[mid] <= x:
                a = mid
            else:
                b = mid
        if xs[b] == xs[a]:
            return ys[a]
        t = (x - xs[a]) / (xs[b] - xs[a])
        return ys[a] + t * (ys[b] - ys[a])

    mean, std = [], []
    for g in grid:
        m, sd_ = mean_std([interp(xs, ys, g) for xs, ys in per_seed])
        mean.append(round(m, 2))
        std.append(round(sd_, 2))
    return {"steps": [int(round(g)) for g in grid], "mean": mean, "std": std,
            "n_seeds": len(per_seed), "window": MA_WINDOW}


def steps_to_threshold_seed(train_csv: Path, threshold: float):
    """Environment steps until the 100-episode moving average first reaches threshold."""
    rows = read_csv(train_csv)
    if len(rows) < MA_WINDOW:
        return None
    total, run = 0, 0.0
    returns = [float(r["env_return"]) for r in rows]
    for i, r in enumerate(rows):
        total += int(float(r["length"]))
        run += returns[i]
        if i >= MA_WINDOW:
            run -= returns[i - MA_WINDOW]
        if i + 1 >= MA_WINDOW and run / MA_WINDOW >= threshold:
            return total
    return None


def step_efficiency(folder: Path, n_seeds: int):
    """Mean ± std over the seeds that reached each threshold, in environment steps."""
    out = {}
    dirs = [sd for sd in seed_dirs(folder) if (sd / "train.csv").exists()]
    if not dirs:
        return out
    for t in CONVERGENCE_THRESHOLDS:
        vals = [steps_to_threshold_seed(sd / "train.csv", float(t)) for sd in dirs]
        reached = [v for v in vals if v is not None]
        m, s = mean_std(reached)
        out[t] = {"mean": m, "std": s, "reached": len(reached), "n_seeds": n_seeds}
    return out


def per_seed_metrics(folder: Path):
    """Final greedy metrics of each seed, for the seed-level charts."""
    out = {}
    for sd in seed_dirs(folder):
        p = sd / "summary.json"
        if p.exists():
            final = json.loads(p.read_text()).get("final") or {}
            out[int(sd.name.split("_")[1])] = {k: final[k] for k in PER_SEED_KEYS if k in final}
    return out


def eval_curve(folder: Path):
    """Greedy evaluation during training (eval.csv), mean ± std over seeds."""
    per_seed = []
    for sd in seed_dirs(folder):
        path = sd / "eval.csv"
        if path.exists():
            rows = read_csv(path)
            if rows:
                per_seed.append({int(float(r["episode"])): r for r in rows})
    if not per_seed:
        return None
    episodes = sorted(set.intersection(*(set(s) for s in per_seed)))
    out = {"episode": episodes, "n_seeds": len(per_seed)}
    for key in ("mean_return", "rate_landed_on_pad", "rate_crash"):
        mean, std = [], []
        for ep in episodes:
            m, s = mean_std([float(seed[ep][key]) for seed in per_seed])
            mean.append(round(m, 4))
            std.append(round(s, 4))
        out[key] = {"mean": mean, "std": std}
    return out


def metric_block(summary):
    final = summary.get("final", {})
    out = {}
    for key, *_ in METRICS:
        if key in final:
            out[key] = {"mean": final[key]["mean"], "std": final[key]["std"], "n": final[key]["n"]}
    return out


def sample_efficiency(summary):
    out = {}
    for t, v in (summary.get("episodes_to_threshold") or {}).items():
        out[t] = {"mean": v.get("mean"), "std": v.get("std"), "reached": v.get("reached"),
                  "n_seeds": len(summary.get("seeds", []))}
    return out


def collect_videos(results_name: str, out_dir: Path, copy: bool):
    src = ROOT / "videos" / results_name
    if not src.is_dir():
        return []
    videos = []
    dst = out_dir / "media" / results_name
    for f in src.glob("*.mp4"):
        m = VIDEO_RE.match(f.name)
        if not m:
            continue
        if copy:
            dst.mkdir(parents=True, exist_ok=True)
            target = dst / f.name
            if not target.exists() or target.stat().st_size != f.stat().st_size:
                shutil.copy2(f, target)
        videos.append({
            "file": f"media/{results_name}/{f.name}",
            "seed": int(m["seed"]),
            "checkpoint": m["ckpt"],
            "episode": int(m["ep"]),
            "outcome": m["outcome"],
            "return": int(m["ret"]),
        })
    videos.sort(key=lambda v: (v["checkpoint"], v["episode"]))
    return videos


def per_seed_returns(folder: Path):
    """Final greedy return of each seed (from seed_k/summary.json)."""
    out = {}
    for sd in seed_dirs(folder):
        p = sd / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            ret = (s.get("final") or {}).get("mean_return")
            if ret is not None:
                out[int(sd.name.split("_")[1])] = ret
    return out


def video_seed_info(videos, seed_returns, mean):
    """Which seed the videos come from, and whether it is the one closest to the mean."""
    if not videos or not seed_returns or mean is None:
        return None
    seed = videos[0]["seed"]
    closest = min(seed_returns, key=lambda k: abs(seed_returns[k] - mean))
    ranked = sorted(seed_returns, key=lambda k: -seed_returns[k])
    return {"seed": seed, "seed_return": seed_returns.get(seed), "mean_return": mean,
            "closest_to_mean": seed == closest, "closest_seed": closest,
            "rank": ranked.index(seed) + 1 if seed in ranked else None,
            "n_seeds": len(seed_returns)}


def load_run(folder_name: str | None):
    if not folder_name:
        return None
    folder = ROOT / "results" / folder_name
    summary_path = folder / "summary.json"
    if not summary_path.exists():
        print(f"  ! missing {summary_path.relative_to(ROOT)}")
        return None
    summary = json.loads(summary_path.read_text())
    return folder, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="website/public", help="website folder (default: website/public)")
    ap.add_argument("--no-videos", action="store_true", help="do not copy videos")
    args = ap.parse_args()
    out_dir = (ROOT / args.out).resolve()

    spec = yaml.safe_load((ROOT / "experiments.yaml").read_text())
    entries = []
    for exp in spec["experiments"]:
        print(f"{exp['id']:>4}  {exp.get('results') or '-'}")
        entry = {k: exp.get(k) for k in
                 ("id", "title", "family", "results", "seeds", "parent", "changed", "why",
                  "outcome", "verdict", "finding")}
        run = load_run(exp.get("results"))
        if run:
            folder, summary = run
            entry["n_seeds"] = len(summary.get("seeds", []))
            entry["metrics"] = metric_block(summary)
            # learning speed in ENVIRONMENT STEPS (comparable across methods);
            # the episode-based numbers stay available as episode_efficiency
            entry["sample_efficiency"] = step_efficiency(folder, entry["n_seeds"])
            entry["episode_efficiency"] = sample_efficiency(summary)
            entry["train_episodes"] = summary.get("train_episodes")
            if "coverage" in summary:
                entry["coverage"] = summary["coverage"]
                entry["n_states"] = summary.get("n_states")
            if "wall_time_s" in summary:
                entry["wall_time_s"] = summary["wall_time_s"]
            entry["curve"] = learning_curve(folder)
            entry["curve_steps"] = learning_curve_steps(folder)
            entry["per_seed"] = per_seed_metrics(folder)
            entry["eval_curve"] = eval_curve(folder)
            entry["config"] = f"results/{exp['results']}/config.yaml"
            entry["videos"] = collect_videos(exp["results"], out_dir, not args.no_videos)
            entry["per_seed_return"] = per_seed_returns(folder)
            entry["video_seed"] = video_seed_info(
                entry["videos"], entry["per_seed_return"],
                entry["metrics"].get("mean_return", {}).get("mean"))
            if entry["n_seeds"] != exp.get("seeds"):
                print(f"  ! experiments.yaml says {exp.get('seeds')} seeds, "
                      f"summary.json has {entry['n_seeds']}")
        alt = FIVE_SEED_RUNS.get(exp["id"])
        alt_run = load_run(alt) if alt else None
        if alt_run:
            alt_folder, alt_summary = alt_run
            n_alt = len(alt_summary.get("seeds", []))
            entry["five_seed_run"] = {
                "results": alt,
                "n_seeds": n_alt,
                "metrics": metric_block(alt_summary),
                "sample_efficiency": step_efficiency(alt_folder, n_alt),
                "per_seed": per_seed_metrics(alt_folder),
            }
        entries.append(entry)

    data = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "evaluation": "Greedy policy after training, 100 fixed start states, original "
                      "environment reward. Mean ± std over seeds.",
        "metrics": [{"key": k, "label": l, "rate": r, "higher_is_better": h}
                    for k, l, r, h in METRICS],
        "experiments": entries,
    }
    touchdown = ROOT / "results" / "analysis" / "touchdown.json"
    if touchdown.exists():
        data["analyses"] = {"touchdown": json.loads(touchdown.read_text())}
        print(f"included {touchdown.relative_to(ROOT)}")
    else:
        print("  (no results/analysis/touchdown.json; run scripts/touchdown_analysis.py to add it)")
    target = out_dir / "data" / "leaderboard.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    size_kb = target.stat().st_size / 1024
    print(f"\nwrote {target} ({size_kb:.0f} KB, {len(entries)} experiments)")


if __name__ == "__main__":
    main()
