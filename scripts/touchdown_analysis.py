"""Touchdown analysis: in what state does the lander first touch the ground?

Loads the final checkpoint of every seed of one or more experiments, plays the fixed
evaluation episodes greedily, and records the state one step before the first ground
contact (first leg contact, or the end of the episode if no leg ever touches). Then compares
crashes with safe landings: vertical speed, horizontal speed, tilt and position.

No training. Writes a JSON file (default results/analysis/touchdown.json) with the summary
table and one point per episode (vy, vx, angle, x, outcome); the website reads that file.

Example:
    python scripts/touchdown_analysis.py results/q_shaped_10s results/dqn_10s results/dqn_final_10s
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
from lunar_rl.env import classify_outcome, make_env  # noqa: E402
from lunar_rl.evaluation import EVAL_SEED_OFFSET  # noqa: E402
from lunar_rl.models import final_checkpoint  # noqa: E402

GROUPS = {"crash": ["crash"], "landed": ["landed_on_pad", "landed_off_pad"]}


def touchdown_states(exp: Path, episodes: int):
    rows = []
    for sd in sorted(p for p in exp.glob("seed_*") if p.is_dir()):
        cfg_path = sd / "config.yaml" if (sd / "config.yaml").exists() else exp / "config.yaml"
        cfg = load_config(cfg_path)
        env = make_env(cfg)
        agent = make_agent(cfg["agent"], env.action_space.n, seed=0)
        ckpt = final_checkpoint(sd)
        if ckpt is not None:
            agent.load(ckpt)
        for i in range(episodes):
            obs, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
            prev, before_contact = obs, None
            done = False
            while not done:
                obs, _, term, trunc, _ = env.step(agent.act(obs, greedy=True))
                if before_contact is None and (obs[6] > 0.5 or obs[7] > 0.5 or term):
                    before_contact = prev   # last state before the first contact
                prev = obs
                done = term or trunc
            rows.append({"seed": sd.name, "outcome": classify_outcome(env, obs, term, trunc),
                         "state": None if before_contact is None else before_contact.tolist()})
        env.close()
    return rows


def describe(rows, group):
    S = np.array([r["state"] for r in rows if r["outcome"] in GROUPS[group] and r["state"]])
    if not len(S):
        return None
    vy, vx, ang, x = S[:, 3], S[:, 2], np.abs(S[:, 4]), np.abs(S[:, 0])
    return {
        "n": int(len(S)),
        "vy_mean": float(vy.mean()), "vy_p10": float(np.percentile(vy, 10)),
        "vy_p90": float(np.percentile(vy, 90)),
        "abs_vx_mean": float(np.abs(vx).mean()),
        "abs_angle_mean": float(ang.mean()), "abs_angle_p90": float(np.percentile(ang, 90)),
        "abs_x_mean": float(x.mean()), "share_over_pad": float((x <= 0.2).mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+")
    p.add_argument("--episodes", type=int, default=100, help="evaluation episodes per seed")
    p.add_argument("--out", default=str(ROOT / "results" / "analysis" / "touchdown.json"),
                   help="JSON file for the table and per-episode points")
    a = p.parse_args()

    table = {}
    for e in a.experiments:
        rows = touchdown_states(Path(e), a.episodes)
        table[Path(e).name] = {g: describe(rows, g) for g in GROUPS}
        table[Path(e).name]["n_episodes"] = len(rows)
        table[Path(e).name]["points"] = [
            {"seed": int(r["seed"].split("_")[1]), "outcome": r["outcome"],
             "vy": round(r["state"][3], 3), "vx": round(r["state"][2], 3),
             "angle": round(r["state"][4], 3), "x": round(r["state"][0], 3)}
            for r in rows if r["state"]
        ]

    print(f"\nState one step before the first ground contact ({a.episodes} fixed episodes per seed)")
    print(f"{'experiment':16} {'group':7} {'n':>4} {'vy mean':>8} {'vy p10..p90':>14} "
          f"{'|vx|':>6} {'|angle|':>8} {'|ang| p90':>9} {'|x|':>6} {'over pad':>8}")
    for name, t in table.items():
        for g in GROUPS:
            d = t[g]
            if d is None:
                print(f"{name:16} {g:7} {0:>4}")
                continue
            print(f"{name:16} {g:7} {d['n']:>4} {d['vy_mean']:8.2f} "
                  f"{d['vy_p10']:6.2f}..{d['vy_p90']:5.2f} {d['abs_vx_mean']:6.2f} "
                  f"{d['abs_angle_mean']:8.2f} {d['abs_angle_p90']:9.2f} {d['abs_x_mean']:6.2f} "
                  f"{100 * d['share_over_pad']:7.0f}%")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(table))
        print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
