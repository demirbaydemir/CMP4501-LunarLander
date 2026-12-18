"""Figures for the report (README), drawn from the same data as the website.

Reads website/public/data/leaderboard.json (built by scripts/build_leaderboard.py, which also
includes results/analysis/touchdown.json) and writes the figures used in the README to assets/.

    python scripts/make_report_figures.py                  # PNG, for the README
    python scripts/make_report_figures.py --formats pdf    # PDF, for LaTeX
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# same palette as the website
TAB = ["#84b9f3", "#0f4a96"]          # tabular: baseline (light), final (dark)
DQN = ["#f9b48f", "#a84612"]          # DQN: baseline (light), final (dark)
REF = "#3b4049"
OUT = {"rate_landed_on_pad": ("Landed on pad", "#257de0"),
       "rate_landed_off_pad": ("Landed off pad", "#00b894"),
       "rate_timeout": ("Timeout (hovering)", "#f2a600"),
       "rate_out_of_bounds": ("Out of bounds", "#6a4ce2"),
       "rate_crash": ("Crash", "#ec4647")}
PT_COLORS = {"crash": "#ec4647", "landed_on_pad": "#257de0", "landed_off_pad": "#00b894"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e8eb", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


FORMATS = ["pdf"]


def save(fig, out: Path, name: str):
    for fmt in FORMATS:
        fig.savefig(out / f"{name}.{fmt}", dpi=200)


def compact(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def curves(E, out: Path):
    """Training learning curves of both methods against environment steps (log x)."""
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    runs = [("Q0", "Tabular baseline", TAB[0]), ("A9", "Tabular final", TAB[1]),
            ("DQN-0", "DQN baseline", DQN[0]), ("DQN-H1", "DQN final", DQN[1])]
    for rid, name, color in runs:
        c = E[rid]["curve_steps"]
        x, m, s = map(np.asarray, (c["steps"], c["mean"], c["std"]))
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, lw=1.6, label=name)
    for rid, name, ls in [("H", "Heuristic controller", "--"), ("R", "Random agent", ":")]:
        ax.axhline(E[rid]["metrics"]["mean_return"]["mean"], color=REF, ls=ls, lw=1, label=name)
    ax.axhline(200, color="#8a8f98", lw=0.8, ls="-.", label="Solved (200)")
    ax.set_xscale("log")
    ax.set_xlim(8e3, 1.2e7)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: compact(v)))
    ax.set_xlabel("Environment steps (log scale)")
    ax.set_ylabel("Training return\n(100-episode MA)")
    ax.set_ylim(-210, 275)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=4, frameon=False)
    save(fig, out, "curves")
    plt.close(fig)


def curves_by_method(E, out: Path):
    """Learning curves, one panel per method, as on the website (Results section).

    Training return (original reward, while exploring), 100-episode moving average, mean +- std
    over 10 seeds, against training episodes. Each panel has its own x axis; the y axis is shared.
    """
    cols = [("Tabular Q-learning", [("Q0", "Tabular baseline", "#84b9f3"), ("A8", "Tuned bins", "#257de0"),
                                    ("A9", "Tabular final", "#0f4a96")]),
            ("DQN", [("DQN-0", "DQN baseline", "#f9b48f"), ("DQN-H1", "DQN final", "#a84612")])]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (title, runs) in zip(axes, cols):
        for rid, name, color in runs:
            c = E[rid]["curve"]
            x, m, sd = map(np.asarray, (c["episode"], c["mean"], c["std"]))
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18, lw=0)
            ax.plot(x, m, color=color, lw=1.6, label=f"{rid} · {name}")
        ax.axhline(E["H"]["metrics"]["mean_return"]["mean"], color="#3b4049", ls="--", lw=0.9, label="Heuristic (eval)")
        ax.axhline(E["R"]["metrics"]["mean_return"]["mean"], color="#8a8f98", ls="--", lw=0.9, label="Random (eval)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Training episode")
        ax.set_xlim(0, max(max(E[r]["curve"]["episode"]) for r, _, _ in runs))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: compact(v)))
        ax.legend(loc="lower right", frameon=False, fontsize=6.6)
    axes[0].set_ylabel("Return (100-ep. MA)")
    save(fig, out, "curves_by_method")
    plt.close(fig)


def outcomes(E, out: Path):
    """How the 100 evaluation episodes end, mean over 10 seeds."""
    ids = [("R", "Random agent"), ("Q0", "Tabular baseline"), ("A8", "Tabular, tuned bins"),
           ("A9", "Tabular final"), ("DQN-0", "DQN baseline"), ("DQN-H1", "DQN final"),
           ("H", "Heuristic controller")]
    fig, ax = plt.subplots(figsize=(6.3, 2.1))
    y = np.arange(len(ids))[::-1]
    for (rid, _), yy in zip(ids, y):
        left = 0.0
        for k, (lab, col) in OUT.items():
            v = E[rid]["metrics"].get(k, {}).get("mean", 0.0) * 100
            ax.barh(yy, v, left=left, color=col, height=0.66, edgecolor="white", linewidth=0.8)
            if v >= 7:
                ax.text(left + v / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                        color="white" if k in ("rate_landed_on_pad", "rate_crash", "rate_out_of_bounds") else "black")
            left += v
    ax.set_yticks(y, [n for _, n in ids])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of evaluation episodes (%)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in OUT.values()]
    ax.legend(handles, [l for l, _ in OUT.values()], ncol=5, loc="lower center",
              bbox_to_anchor=(0.42, 1.0), frameon=False, handlelength=1, columnspacing=1)
    save(fig, out, "outcomes")
    plt.close(fig)


TAB_ROWS = [("Q0", "Baseline (uniform bins)"), ("A1", "Pad-aligned x bins"), ("A2", "Slower ε decay"),
            ("A3", "Finer bins near ground"), ("A4", "Finer angle bins"), ("A5", "Step penalty"),
            ("A6a", "γ = 0.999"), ("A6b", "γ = 0.95"), ("A6c", "Constant α = 0.1"),
            ("A7", "A3 + A4"), ("A8", "A7 + pad-aligned bins"), ("A9", "A8 + low/far shaping"),
            ("A10", "A9 + finer vx bins")]
DQN_ROWS = [("DQN-0", "Baseline"), ("DQN-D1", "No target network"), ("DQN-D2", "No replay"),
            ("DQN-D3", "Double DQN"), ("DQN-D4", "64×64 network"), ("DQN-D5", "Low/far shaping (A9)"),
            ("DQN-D6", "Slow-touchdown shaping"), ("DQN-D6b", "D6, half weight"),
            ("DQN-H1", "D6 + lr 1e-4 (final)"), ("DQN-H2", "D6 + lr 3e-4"),
            ("DQN-H3", "D6 + target every 1000"), ("DQN-H4", "D6 + longer ε decay"),
            ("DQN-H5", "D6 + γ = 0.999")]


def five_seed(e):
    """Per-seed final returns of the 5-seed run of an experiment."""
    run = e.get("five_seed_run") if e.get("n_seeds", 0) != 5 else e
    ps = (run or {}).get("per_seed") or {}
    return np.array([v["mean_return"] for _, v in sorted(ps.items(), key=lambda kv: int(kv[0]))])


def ablations(E, out: Path):
    """Seed-level effect of every 5-seed experiment: dots = seeds, bar = mean, diamond = parent mean."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.7), gridspec_kw={"wspace": 0.75})
    for ax, rows, color, lim, title in [
            (axes[0], TAB_ROWS, "#257de0", (-100, 220), "Tabular Q-learning"),
            (axes[1], DQN_ROWS, "#f47230", (-400, 320), "DQN")]:
        y = np.arange(len(rows))[::-1]
        for (rid, _), yy in zip(rows, y):
            e = E[rid]
            v = five_seed(e)
            jitter = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.09
            inside = (v >= lim[0]) & (v <= lim[1])
            ax.scatter(v[inside], yy + jitter[inside], s=11, color=color, alpha=0.8, lw=0.4,
                       edgecolor="white", zorder=3)
            for vv, jj in zip(v[~inside], jitter[~inside]):
                ax.scatter(lim[0] + 6 if vv < lim[0] else lim[1] - 6, yy + jj, marker="<" if vv < lim[0] else ">",
                           s=16, color=color, zorder=3)
            m = v.mean()
            if lim[0] <= m <= lim[1]:
                ax.plot([m, m], [yy - 0.32, yy + 0.32], color="black", lw=1.6, zorder=4)
            p = e.get("parent")
            if p and p in E:
                pm = five_seed(E[p]).mean()
                ax.scatter(np.clip(pm, *lim), yy, marker="D", s=16, facecolor="white", edgecolor="#555",
                           lw=0.9, zorder=2)
        ax.set_yticks(y, [f"{n} ({rid})" for rid, n in rows], fontsize=7)
        ax.set_xlim(*lim)
        ax.axvline(0, color="#b9bec6", lw=0.8)
        ax.set_xlabel("Greedy return per seed")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    save(fig, out, "ablations")
    plt.close(fig)


def touchdown(data, E, out: Path):
    """State one step before the first ground contact, one point per evaluation episode."""
    td = data.get("analyses", {}).get("touchdown")
    if not td:
        print("no touchdown data; run scripts/touchdown_analysis.py first")
        return
    panels = [("A9", "Tabular final"), ("DQN-0", "DQN baseline"), ("DQN-H1", "DQN final")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (rid, title) in zip(axes, panels):
        t = td[E[rid]["results"]]
        for oc in ("landed_off_pad", "landed_on_pad", "crash"):
            pts = [p for p in t["points"] if p["outcome"] == oc]
            ax.scatter([max(p["vy"], -1.4) for p in pts], [min(abs(p["angle"]) * 57.2958, 45) for p in pts],
                       s=3, alpha=0.35, color=PT_COLORS[oc], lw=0, label=oc.replace("_", " "))
        for grp, col in (("crash", "#ec4647"), ("landed", "#257de0")):
            g = t.get(grp)
            if g:
                ax.scatter(g["vy_mean"], g["abs_angle_mean"] * 57.2958, s=48, color=col, edgecolor="black",
                           lw=1.0, zorder=5)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(-1.4, 0.05)
        ax.set_ylim(0, 45)
        ax.set_xlabel("Vertical speed at contact")
    axes[0].set_ylabel("|Tilt| (degrees)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=4) for c in PT_COLORS.values()]
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=6))
    fig.legend(h, ["Crash", "Landed on pad", "Landed off pad", "Group mean"], ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.97), frameon=False)
    save(fig, out, "touchdown")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "website" / "public" / "data" / "leaderboard.json"))
    ap.add_argument("--out", default=str(ROOT / "assets"))
    ap.add_argument("--formats", nargs="+", default=["png"], help="pdf and/or png (default png, for the README)")
    a = ap.parse_args()
    FORMATS[:] = a.formats
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(a.data).read_text())
    E = {e["id"]: e for e in data["experiments"]}
    curves(E, out)
    curves_by_method(E, out)
    outcomes(E, out)
    ablations(E, out)
    touchdown(data, E, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
