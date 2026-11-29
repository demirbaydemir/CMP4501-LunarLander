# Learning to Land: Tabular Q-Learning vs. DQN on LunarLander-v3

CMP4501 Introduction to AI and Expert Systems, Fall 2026 (Bahçeşehir University).
We train tabular Q-learning and a Deep Q-Network on
[Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
(discrete actions) and study which design choices matter.
The report is in [`report/main.pdf`](report/main.pdf); the project website shows every
experiment with videos.

The repository contains every trained agent from the report and the website, so all
results can be checked **without training**.

## 1. Install

Python 3.10 or newer.

```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `box2d` fails to build, install SWIG first (`brew install swig` on macOS,
`sudo apt install swig` on Ubuntu) and run `pip install` again.

## 2. Check our results (no training)

Re-runs the trained agents on the same 100 evaluation episodes we used (fixed start states,
greedy policy, original reward) and prints the result next to the numbers in the report
and on the website:

```bash
python scripts/verify_models.py --headline     # main comparison of the report (Table 3), ~1-2 min
python scripts/verify_models.py                # every model on the website, ~5-15 min
python scripts/verify_models.py DQN-H1 A9      # selected models, by their id on the website
python scripts/verify_models.py --five-seed    # also the 5-seed runs used in Table 4
```

The table is also saved to `results/verification.md`. Expect small differences: the Box2D
physics differ slightly between operating systems (our runs were made on macOS, Apple
Silicon), and the tabular agent breaks ties between equal Q-values at random in states it
never visited. For example, on Linux the final DQN gives 228.6 ± 27.2 against 229.2 ± 26.7
in the report.

Model ids (as on the website):

| id | model |
|---|---|
| `DQN-H1` | **final DQN** (our best agent) |
| `DQN-0` | DQN baseline |
| `A9` | **final tabular Q-learning** (tuned bins + reward shaping) |
| `A8` | tabular Q-learning, tuned bins |
| `Q0` | tabular Q-learning, uniform bins (baseline) |
| `R`, `H` | random agent, Gymnasium's hand-written controller |
| `A1`-`A10`, `DQN-D1`-`DQN-D6b`, `DQN-H2`-`DQN-H5` | design-choice experiments (report Section 6) |

`python scripts/watch.py --list` prints all of them with a short description.

## 3. Watch an agent land

Opens a window and plays the agent live:

```bash
python scripts/watch.py                    # our best agent (final DQN), 10 episodes
python scripts/watch.py A9                 # final tabular agent
python scripts/watch.py Q0 --episodes 5    # tabular baseline
python scripts/watch.py DQN-H1 --seed 3    # another training seed
python scripts/watch.py --random-starts    # new start states instead of the evaluation ones
```

By default it shows the training seed whose score is closest to the average over seeds, on
the evaluation start states, so what you see matches the reported numbers.
To save videos instead: `python scripts/record_videos.py results/dqn_final_10s/seed_8 --episodes 10`
(written to `videos/`).

## 4. Report figures and website

```bash
python scripts/make_report_figures.py      # report/figures/*.pdf from the website data
python scripts/touchdown_analysis.py results/q_shaped_10s results/dqn_10s results/dqn_final_10s
cd website && npm install && npm run dev   # website on http://localhost:5173 (needs Node.js 22)
```

The website data (`website/public/data/leaderboard.json`) is built from `results/` and
`experiments.yaml` by `scripts/build_leaderboard.py`; that script also needs the training logs
(`train.csv`), which are not in the repository (see Section 5).

## 5. Train from scratch (optional)

Every experiment is a YAML file in `configs/`; one command trains and evaluates it over its
seeds. Use a new `--name` so the shipped results are not overwritten.

```bash
S="0 1 2 3 4 5 6 7 8 9"
# final tabular agent: 20,000 episodes per seed, ~6 min for 5 seeds in parallel
python scripts/run_experiment.py configs/ablations/low_far_shaping.yaml --name my_tabular --seeds $S --workers 5
# final DQN: 200,000 steps per seed, ~2 min per seed
python scripts/run_experiment.py configs/dqn_final.yaml --name my_dqn --seeds $S --workers 5
# keep the trained agents and check them
python scripts/export_models.py my_tabular my_dqn
python scripts/watch.py my_dqn
```

Each run writes `results/<name>/seed_<k>/` with `config.yaml`, the training log `train.csv`,
periodic evaluations `eval.csv`, the final evaluation `final_eval.csv` and `summary.json`, and
`results/<name>/summary.json` with mean ± std over seeds. Any config value can be changed from
the command line, e.g. `--set agent.gamma=0.95`. The config and results folder of every
experiment are listed in `experiments.yaml`; `EXPERIMENTS.md` has the exact commands, and
`FINDINGS.md` summarises the conclusions.

## Repository layout

```
configs/            experiment configurations (one YAML per experiment)
lunar_rl/           environment wrapper and reward shaping, discretizer, schedules, trainer
lunar_rl/agents/    random, heuristic, tabular Q-learning, DQN
scripts/            verify, watch, train, record videos, figures, website data
results/<run>/      per-seed configs, evaluations and trained agents (final_agent.npz)
report/             LaTeX source and PDF of the report
website/            project website (React + Vite), published with GitHub Pages
experiments.yaml    every experiment shown on the website, with its results folder
EXPERIMENTS.md      lab notebook: every experiment, command and result
FINDINGS.md         the conclusions drawn from the experiments
```
