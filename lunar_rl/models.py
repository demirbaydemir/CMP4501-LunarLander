"""Finding and loading the trained agents shown on the website and in the report.

Every experiment in ``experiments.yaml`` points to a folder ``results/<run>/`` with one
``seed_<k>/`` folder per training seed. Each seed folder holds the config the agent was
trained with (``config.yaml``), its final evaluation (``summary.json``) and the trained agent
itself (``final_agent.npz``, the last checkpoint of training, written by
``scripts/export_models.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .agents import make_agent
from .config import load_config
from .env import make_env

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL_AGENT = "final_agent.npz"

# Experiments whose main results are a 10-seed run but that also have the 5-seed run used in
# the design-choice comparisons (same config, seeds 0-4). Same mapping as in
# scripts/build_leaderboard.py (kept separate so that script needs no Gymnasium).
FIVE_SEED_RUNS = {
    "Q0": "q_learning",
    "A8": "abl_angle_ground_pad_bins",
    "A9": "abl_low_far_shaping",
    "R": "random",
    "H": "heuristic",
    "DQN-0": "dqn",
    "DQN-H1": "dqn6_lr_1e-4",
}

# The headline comparison of the report (Table 3).
HEADLINE = ["R", "Q0", "A8", "A9", "DQN-0", "DQN-H1", "H"]
BEST = "DQN-H1"


def load_experiments() -> list[dict]:
    """Experiments in website order; only those that have a results folder."""
    data = yaml.safe_load((ROOT / "experiments.yaml").read_text())
    return [e for e in data["experiments"] if e.get("results")]


def seed_dirs(run_dir: Path) -> list[Path]:
    return sorted((p for p in Path(run_dir).glob("seed_*") if p.is_dir()),
                  key=lambda p: int(p.name.split("_")[1]))


def resolve(model: str) -> tuple[dict | None, Path]:
    """Experiment id (e.g. ``DQN-H1``, case-insensitive), results folder name (``dqn_final_10s``)
    or path -> (experiment entry or None, results folder)."""
    for e in load_experiments():
        if e["id"].lower() == model.lower():
            return e, RESULTS / e["results"]
    for e in load_experiments():
        if e["results"] == model:
            return e, RESULTS / model
    path = Path(model)
    if not path.is_absolute() and not path.exists():
        path = RESULTS / model
    if path.is_dir():
        return None, path
    ids = ", ".join(e["id"] for e in load_experiments())
    raise SystemExit(f"Unknown model {model!r}. Use an experiment id ({ids}) or a results folder.")


def final_checkpoint(seed_dir: Path) -> Path | None:
    """The trained agent of one seed: final_agent.npz, else the last training checkpoint."""
    seed_dir = Path(seed_dir)
    if (seed_dir / FINAL_AGENT).exists():
        return seed_dir / FINAL_AGENT
    ckpts = sorted((seed_dir / "checkpoints").glob("ep*.npz"))
    return ckpts[-1] if ckpts else None


def load_agent(seed_dir: Path, render_mode: str | None = None):
    """Build the environment and the trained agent of one seed. Returns (cfg, env, agent)."""
    seed_dir = Path(seed_dir)
    cfg = load_config(seed_dir / "config.yaml")
    env = make_env(cfg, render_mode=render_mode)
    seed = int(seed_dir.name.split("_")[1])
    agent = make_agent(cfg["agent"], env.action_space.n, seed=seed)
    if agent.learns:
        ckpt = final_checkpoint(seed_dir)
        if ckpt is None:
            raise SystemExit(f"No trained agent in {seed_dir} (expected {FINAL_AGENT}). "
                             "Run scripts/export_models.py after training.")
        agent.load(ckpt)
    return cfg, env, agent


def reported_final(seed_dir: Path) -> dict | None:
    """Final evaluation stored when the agent was trained."""
    p = Path(seed_dir) / "summary.json"
    return json.loads(p.read_text()).get("final") if p.exists() else None


def representative_seed(run_dir: Path) -> Path:
    """The seed whose reported return is closest to the mean over seeds (used for videos)."""
    dirs = seed_dirs(run_dir)
    finals = [(d, reported_final(d)) for d in dirs]
    finals = [(d, f["mean_return"]) for d, f in finals if f]
    if not finals:
        return dirs[0]
    mean = sum(r for _, r in finals) / len(finals)
    return min(finals, key=lambda dr: abs(dr[1] - mean))[0]
