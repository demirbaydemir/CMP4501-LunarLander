"""Record MP4 videos of a trained (or baseline) agent playing greedily.

Examples:
    # final policy of seed 0, 3 episodes
    python scripts/record_videos.py results/q_learning/seed_0 --episodes 3
    # an earlier checkpoint (fraction of training, as listed in the config)
    python scripts/record_videos.py results/q_learning/seed_0 --checkpoint 0.1
    # baselines have no checkpoint
    python scripts/record_videos.py results/random/seed_0

Videos use the fixed evaluation seeds, so different methods face the same start conditions.
Output: videos/<experiment>/<checkpoint>_ep<i>_<outcome>_<return>.mp4 (and a summary line per video).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # allow rendering without a display

import imageio.v2 as imageio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.agents import make_agent  # noqa: E402
from lunar_rl.config import load_config  # noqa: E402
from lunar_rl.env import make_env  # noqa: E402
from lunar_rl.evaluation import EVAL_SEED_OFFSET, run_episode  # noqa: E402
from lunar_rl.models import FINAL_AGENT, final_checkpoint  # noqa: E402


def pick_checkpoint(seed_dir: Path, fraction: float | None, cfg: dict) -> Path | None:
    if fraction is None:
        return final_checkpoint(seed_dir)   # final_agent.npz, else the last checkpoint
    ckpts = sorted((seed_dir / "checkpoints").glob("ep*.npz"))
    if not ckpts:
        return None
    fractions = sorted(cfg["training"].get("checkpoints", [1.0]))
    if cfg["training"].get("max_steps") and len(fractions) == len(ckpts):
        # step-budget runs (DQN): checkpoints are saved in the order of the fractions
        i = min(range(len(fractions)), key=lambda k: abs(fractions[k] - fraction))
        return ckpts[i]
    target = round(fraction * cfg["training"]["episodes"])
    return min(ckpts, key=lambda p: abs(int(p.stem[2:]) - target))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seed_dir", help="e.g. results/q_learning/seed_0")
    p.add_argument("--checkpoint", type=float, default=None,
                   help="fraction of training (e.g. 0.1); default: last checkpoint")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=EVAL_SEED_OFFSET)
    p.add_argument("--out", default=str(ROOT / "videos"))
    p.add_argument("--fps", type=int, default=50)
    a = p.parse_args()

    seed_dir = Path(a.seed_dir)
    cfg = load_config(seed_dir / "config.yaml")
    env = make_env(cfg, render_mode="rgb_array")
    agent = make_agent(cfg["agent"], env.action_space.n, seed=0)
    ckpt = pick_checkpoint(seed_dir, a.checkpoint, cfg)
    tag = "baseline"
    if ckpt is not None:
        agent.load(ckpt)
        tag = "final" if ckpt.name == FINAL_AGENT else ckpt.stem

    out = Path(a.out) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.episodes):
        frames: list = []
        stats = run_episode(env, agent, seed=a.first_seed + i, greedy=True, frames=frames)
        path = out / f"{seed_dir.name}_{tag}_ep{i}_{stats['outcome']}_{stats['env_return']:.0f}.mp4"
        imageio.mimsave(path, frames, fps=a.fps, macro_block_size=1)
        print(f"{path}  return={stats['env_return']:.1f}  outcome={stats['outcome']}  steps={stats['length']}")
    env.close()


if __name__ == "__main__":
    main()
