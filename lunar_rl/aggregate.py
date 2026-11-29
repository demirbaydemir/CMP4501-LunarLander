"""Combine per-seed results into mean ± std over seeds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _steps_to_threshold_from_csv(train_csv: Path) -> dict:
    """For runs made before steps_to_threshold was recorded: rebuild it from train.csv."""
    import pandas as pd
    from .trainer import CONVERGENCE_THRESHOLDS, steps_to_threshold
    t = pd.read_csv(train_csv)
    if not len(t):
        return {}
    ret, cum = t["env_return"].to_numpy(), t["length"].cumsum().to_numpy()
    return {str(th): steps_to_threshold(ret, cum, th) for th in CONVERGENCE_THRESHOLDS}


def load_seed_summaries(exp_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(exp_dir).glob("seed_*/summary.json")):
        s = json.loads(p.read_text())
        if "steps_to_threshold" not in s and (p.parent / "train.csv").exists():
            s["steps_to_threshold"] = _steps_to_threshold_from_csv(p.parent / "train.csv")
        out.append(s)
    return out


def _mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def aggregate_experiment(exp_dir: Path) -> dict:
    """Mean ± std over seeds of every final metric. Written to <exp_dir>/summary.json."""
    seeds = load_seed_summaries(exp_dir)
    if not seeds:
        raise FileNotFoundError(f"No seed results in {exp_dir}")
    out = {
        "name": seeds[0]["name"],
        "seeds": [s["seed"] for s in seeds],
        "final": {k: _mean_std([s["final"][k] for s in seeds]) for k in seeds[0]["final"]},
        "train_episodes": seeds[0]["train_episodes"],
        "train_steps": _mean_std([s["train_steps"] for s in seeds]),
        "wall_time_s": _mean_std([s["wall_time_s"] for s in seeds]),
    }
    for key in ("episodes_to_threshold", "steps_to_threshold"):
        thresholds = seeds[0].get(key) or {}
        if key == "steps_to_threshold" and not all(s.get(key) for s in seeds):
            continue  # references (random, heuristic) have no training
        out[key] = {
            t: {**_mean_std([s[key][t] for s in seeds]),
                "reached": sum(s[key][t] is not None for s in seeds)}
            for t in thresholds
        }
    if "coverage" in seeds[0]:
        out["coverage"] = _mean_std([s["coverage"] for s in seeds])
        out["n_states"] = seeds[0]["n_states"]
    with open(Path(exp_dir) / "summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out
