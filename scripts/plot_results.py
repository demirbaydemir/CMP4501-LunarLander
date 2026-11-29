"""Compare experiments: learning curves, outcome breakdowns and result tables.

Example:
    python scripts/plot_results.py results/random results/heuristic results/q_learning --out figures

Experiments without training (random, heuristic) are drawn as horizontal reference lines.

Use --x steps to put environment steps on the x axis (log scale), so methods that use very
different numbers of episodes (tabular Q-learning vs. DQN) can be compared on one chart:
    python scripts/plot_results.py results/random_10s results/q_shaped_10s results/dqn --x steps --out figures/compare
Writes to --out:
    learning_curves.pdf/.png   training return (100-episode moving average), mean ± std over seeds
    eval_curves.pdf/.png       greedy evaluation return during training, mean ± std over seeds
    outcomes_<name>.pdf/.png   how training episodes end (crash, timeout, landed, ...) over time
    results_table.tex          booktabs table for the LaTeX report
    results_table.md           the same table in Markdown
    results.json               all aggregated numbers, for the website
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunar_rl.aggregate import aggregate_experiment  # noqa: E402
from lunar_rl.env import OUTCOMES  # noqa: E402

# Categorical colors in fixed order (validated colorblind-safe set); gray for references.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REFERENCE = {"random": "#8a8a8a", "heuristic": "#4d4d4d"}
OUTCOME_COLORS = dict(zip(OUTCOMES, ["#008a17", "#00b894", "#ec4647", "#f2a600", "#6a4ce2"]))
OUTCOME_LABELS = {"landed_on_pad": "Landed on pad", "landed_off_pad": "Landed off pad",
                  "crash": "Crash", "out_of_bounds": "Out of bounds", "timeout": "Timeout"}
SOLVED = 200

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#999999", "legend.frameon": False, "lines.linewidth": 2,
})


def load_train(exp: Path) -> list[pd.DataFrame]:
    dfs = []
    for p in sorted(exp.glob("seed_*/train.csv")):
        df = pd.read_csv(p)
        if len(df):
            if "total_steps" not in df:          # runs made before total_steps was logged
                df["total_steps"] = df["length"].cumsum()
            dfs.append(df)
    return dfs


def eval_x(exp: Path, x_axis: str) -> list[np.ndarray]:
    """x positions of the eval points of each seed (episode or environment step)."""
    xs = []
    for p in sorted(exp.glob("seed_*/eval.csv")):
        e = pd.read_csv(p)
        if x_axis == "episodes":
            xs.append(e["episode"].to_numpy(dtype=float))
        elif "total_steps" in e:
            xs.append(e["total_steps"].to_numpy(dtype=float))
        else:
            t = pd.read_csv(p.parent / "train.csv")
            cum = t["length"].cumsum().to_numpy()
            xs.append(cum[e["episode"].to_numpy() - 1].astype(float))
    return xs


def on_common_grid(xs: list[np.ndarray], ys: list[np.ndarray], log: bool, points: int = 300):
    """Interpolate every seed's curve onto one shared x grid, then mean and std across seeds."""
    lo = max(x[0] for x in xs)
    hi = min(x[-1] for x in xs)
    grid = np.geomspace(max(lo, 1.0), hi, points) if log else np.linspace(lo, hi, points)
    vals = np.stack([np.interp(grid, x, y) for x, y in zip(xs, ys)])
    return grid, vals.mean(0), vals.std(0)


def load_eval(exp: Path) -> list[pd.DataFrame]:
    return [pd.read_csv(p) for p in sorted(exp.glob("seed_*/eval.csv"))]


def mean_std_curves(dfs: list[pd.DataFrame], column: str, window: int = 100):
    """Moving average per seed, then mean and std across seeds (truncated to the shortest run)."""
    n = min(len(d) for d in dfs)
    curves = np.stack([d[column].rolling(window, min_periods=1).mean().to_numpy()[:n] for d in dfs])
    return np.arange(1, n + 1), curves.mean(0), curves.std(0)


def save(fig, out: Path, stem: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_references(ax, refs: dict, x_max: float):
    for name, s in refs.items():
        m, sd = s["final"]["mean_return"]["mean"], s["final"]["mean_return"]["std"]
        kind = next((k for k in REFERENCE if name.startswith(k)), None)
        color = REFERENCE.get(kind, "#8a8a8a")
        style = ":" if kind == "random" else "--"
        ax.axhline(m, color=color, linestyle=style, linewidth=1.5, label=f"{name} ({m:.0f})")
        if sd:
            ax.axhspan(m - sd, m + sd, color=color, alpha=0.12, linewidth=0)
    ax.axhline(SOLVED, color="#191919", linestyle="-.", linewidth=1, label=f"solved ({SOLVED})")
    ax.set_xlim(0, x_max)


def set_x(ax, x_axis: str, x_max: float):
    if x_axis == "steps":
        ax.set_xscale("log")
        ax.set_xlim(1e3, x_max)
        ax.set_xlabel("Environment steps (log scale)")
    else:
        ax.set_xlabel("Training episode")


def plot_learning_curves(learners, refs, out: Path, window: int, x_axis: str = "episodes"):
    fig, ax = plt.subplots(figsize=(7, 4))
    x_max = 1
    log = x_axis == "steps"
    for i, (name, exp) in enumerate(learners.items()):
        dfs = load_train(exp)
        if log:
            ma = [d["env_return"].rolling(window, min_periods=1).mean().to_numpy() for d in dfs]
            x, m, sd = on_common_grid([d["total_steps"].to_numpy(dtype=float) for d in dfs], ma, log)
        else:
            x, m, sd = mean_std_curves(dfs, "env_return", window)
        c = SERIES[i % len(SERIES)]
        ax.plot(x, m, color=c, label=f"{name} ({len(dfs)} seeds)")
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.2, linewidth=0)
        x_max = max(x_max, x[-1])
    draw_references(ax, refs, x_max)
    set_x(ax, x_axis, x_max)
    ax.set_ylabel(f"Return ({window}-episode moving average)")
    ax.set_title("Training return, mean ± std over seeds", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, out, "learning_curves" + ("_steps" if log else ""))


def plot_eval_curves(learners, refs, out: Path, x_axis: str = "episodes"):
    fig, ax = plt.subplots(figsize=(7, 4))
    x_max = 1
    log = x_axis == "steps"
    for i, (name, exp) in enumerate(learners.items()):
        dfs = load_eval(exp)
        if not dfs:
            continue
        c = SERIES[i % len(SERIES)]
        if log:
            x, m, sd = on_common_grid(eval_x(exp, x_axis), [d["mean_return"].to_numpy() for d in dfs],
                                      log, points=60)
            ax.plot(x, m, color=c, label=name)
        else:
            n = min(len(d) for d in dfs)
            x = dfs[0]["episode"].to_numpy()[:n]
            vals = np.stack([d["mean_return"].to_numpy()[:n] for d in dfs])
            m, sd = vals.mean(0), vals.std(0)
            ax.plot(x, m, color=c, marker="o", markersize=4, label=name)
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.2, linewidth=0)
        x_max = max(x_max, x[-1])
    draw_references(ax, refs, x_max)
    set_x(ax, x_axis, x_max)
    ax.set_ylim(bottom=max(ax.get_ylim()[0], -400))  # very early evaluations can be far below random
    ax.set_ylabel("Greedy evaluation return")
    ax.set_title("Greedy policy (ε = 0) on fixed evaluation seeds, mean ± std over seeds", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, out, "eval_curves" + ("_steps" if log else ""))


def plot_outcomes(name, exp: Path, out: Path, bucket: int | None):
    """Share of training episodes ending in each outcome, per bucket of episodes, averaged over seeds."""
    dfs = load_train(exp)
    n = min(len(d) for d in dfs)
    if not bucket:  # about 40 bars whatever the run length (20,000 episodes -> 500, 500 -> 12)
        bucket = max(1, n // 40)
    shares = []
    for d in dfs:
        d = d.iloc[:n].copy()
        d["bucket"] = (d["episode"] - 1) // bucket
        shares.append(pd.crosstab(d["bucket"], d["outcome"], normalize="index")
                      .reindex(columns=OUTCOMES, fill_value=0.0))
    share = sum(shares) / len(shares)
    x = share.index.to_numpy() * bucket + bucket / 2
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottom = np.zeros(len(share))
    for o in OUTCOMES:
        vals = share[o].to_numpy()
        ax.bar(x, vals, width=bucket * 0.9, bottom=bottom, color=OUTCOME_COLORS[o],
               label=OUTCOME_LABELS[o], edgecolor="white", linewidth=0.6)
        bottom += vals
    ax.set_ylim(0, 1)
    ax.set_xlim(0, (share.index.max() + 1) * bucket)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Share of episodes (per {bucket})")
    ax.set_title(f"How training episodes end: {name}", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.grid(False)
    save(fig, out, f"outcomes_{name}")


def fmt(ms: dict, scale: float = 1.0, digits: int = 1) -> str:
    if ms["mean"] is None:
        return "--"
    return f"{ms['mean'] * scale:.{digits}f} ± {ms['std'] * scale:.{digits}f}"


def results_rows(summaries: dict) -> list[dict]:
    rows = []
    for name, s in summaries.items():
        f = s["final"]
        conv = (s.get("episodes_to_threshold") or {}).get(str(SOLVED))
        conv0 = (s.get("episodes_to_threshold") or {}).get("0")
        steps100 = (s.get("steps_to_threshold") or {}).get("100")
        rows.append({
            "Method": name,
            "Avg. return": fmt(f["mean_return"]),
            "Success rate (%)": fmt(f["success_rate"], 100),
            "Landed on pad (%)": fmt(f["rate_landed_on_pad"], 100),
            "Crash (%)": fmt(f["rate_crash"], 100),
            "Timeout (%)": fmt(f["rate_timeout"], 100),
            "Episodes to MA ≥ 0": "--" if not conv0 else
                (f"{fmt(conv0, digits=0)} ({conv0['reached']}/{len(s['seeds'])})" if conv0["reached"] else "never"),
            f"Episodes to MA ≥ {SOLVED}": "--" if not conv else
                (f"{fmt(conv, digits=0)} ({conv['reached']}/{len(s['seeds'])})" if conv["reached"] else "never"),
            "Steps to MA ≥ 100": "--" if not steps100 else
                (f"{fmt(steps100, digits=0)} ({steps100['reached']}/{len(s['seeds'])})"
                 if steps100["reached"] else "never"),
        })
    return rows


def write_tables(summaries: dict, out: Path, n_eval: int):
    rows = results_rows(summaries)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    (out / "results_table.md").write_text("\n".join(md) + "\n")

    def tex(v):
        return v.replace("±", r"$\pm$").replace("%", r"\%").replace("≥", r"$\geq$")
    n_seeds = max(len(s["seeds"]) for s in summaries.values())
    lines = [
        r"\begin{table}[h]", r"  \centering", r"  \small",
        rf"  \caption{{Final greedy performance on {n_eval} fixed evaluation episodes, mean $\pm$ std "
        rf"over {n_seeds} seeds. Success: episode return $\geq {SOLVED}$. Convergence: first training "
        r"episode where the 100-episode moving average reaches the threshold (seeds that reached it).}",
        r"  \label{tab:results}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"    \toprule",
        "    " + " & ".join(rf"\textbf{{{tex(c)}}}" for c in cols) + r" \\", r"    \midrule",
    ]
    lines += ["    " + " & ".join(tex(r[c]).replace("_", r"\_") for c in cols) + r" \\" for r in rows]
    lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (out / "results_table.tex").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps(summaries, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+", help="result folders, e.g. results/q_learning")
    p.add_argument("--out", default=str(ROOT / "figures"))
    p.add_argument("--window", type=int, default=100, help="moving-average window for curves")
    p.add_argument("--bucket", type=int, default=None,
                   help="episodes per bar in outcome plots (default: about 40 bars)")
    p.add_argument("--x", choices=["episodes", "steps"], default="episodes",
                   help="x axis of the curves; 'steps' (log scale) to compare tabular and DQN")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, learners, refs = {}, {}, {}
    for e in a.experiments:
        exp = Path(e)
        s = aggregate_experiment(exp)
        summaries[s["name"]] = s
        (learners if s["train_episodes"] else refs)[s["name"]] = exp if s["train_episodes"] else s

    if learners:
        plot_learning_curves(learners, refs, out, a.window, a.x)
        plot_eval_curves(learners, refs, out, a.x)
        for name, exp in learners.items():
            plot_outcomes(name, exp, out, a.bucket)
    first = next(iter(Path(a.experiments[0]).glob("seed_*/final_eval.csv")))
    write_tables(summaries, out, n_eval=len(pd.read_csv(first)))
    print(f"Wrote figures and tables to {out}")
    print((out / "results_table.md").read_text())


if __name__ == "__main__":
    main()
