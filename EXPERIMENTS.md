# Experiment log

One entry per experiment. Rule: **change one thing at a time** relative to the baseline
(`configs/q_learning.yaml`, never edited). Ablation configs live in `configs/ablations/` and
contain only what differs from the baseline. All numbers: final greedy evaluation on the same
100 fixed start states, mean ± std over 5 seeds, unless stated otherwise.

All final runs on the same machine (MacBook Pro, Apple Silicon), since Box2D results differ
slightly across platforms.

## Summary

| ID | Name | Change vs. baseline | Return | Success (≥200) | Landed on pad | Crash | Status |
|---|---|---|---|---|---|---|---|
| B0 | `random` | random actions | -193.9 ± 2.1 | 0.0% | 0.0% | 89.0% | done |
| B1 | `heuristic` | Gymnasium's hand-written controller | 256.6 ± 0.0 | 95.0% | 85.0% | 1.0% | done |
| Q0 | `q_learning` | **baseline** | 25.8 ± 23.1 | 17.2 ± 6.2% | 13.6 ± 4.9% | 45.4 ± 5.2% | done |
| A1 | `abl_pad_bins` | x bin edges aligned with the pad | 7.7 ± 19.8 | 15.0 ± 3.9% | 15.4 ± 5.3% | 51.4 ± 6.2% | done |
| A2 | `abl_slow_eps` | ε decay 0.9998 (floor at ep ~15k instead of ~6k) | 7.8 ± 38.1 | 16.6 ± 3.9% | 12.8 ± 3.3% | 51.8 ± 4.3% | done |
| A3 | `abl_ground_bins` | finer y and vy bins near the ground | 36.5 ± 22.6 | 21.8 ± 2.6% | 12.4 ± 2.0% | 51.0 ± 14.5% | done |
| A4 | `abl_angle_bins` | finer angle / angular-velocity bins around upright | **86.8 ± 27.8** | 17.8 ± 8.5% | **28.6 ± 6.1%** | **14.4 ± 3.2%** | done |
| A5 | `abl_step_penalty` | training reward r - 0.05 per step | 26.2 ± 23.8 | 18.2 ± 4.1% | 13.6 ± 1.6% | 46.0 ± 6.2% | done |
| A6a | `abl_gamma_0999` | γ = 0.999 | 42.0 ± 31.1 | 16.2 ± 3.4% | 17.6 ± 6.7% | 32.8 ± 11.3% | done |
| A6b | `abl_gamma_095` | γ = 0.95 | -29.6 ± 11.0 | 6.0 ± 2.3% | 5.8 ± 1.6% | 51.0 ± 3.4% | done |
| A6c | `abl_alpha_const` | constant α = 0.1 | 6.9 ± 21.1 | 15.4 ± 4.8% | 13.0 ± 3.4% | 51.2 ± 8.4% | done |
| A7 | `abl_angle_ground_bins` | A3 + A4 combined (angle + near-ground bins) | **119.7 ± 13.7** | **31.2 ± 7.9%** | **30.2 ± 9.2%** | 14.8 ± 3.7% | done |
| A8 | `abl_angle_ground_pad_bins` | A7 + pad-aligned x bins (A1) → **final config** | **127.3 ± 17.7** | **32.8 ± 4.0%** | **34.6 ± 7.7%** | **13.2 ± 2.0%** | done |
| A9 | `abl_low_far_shaping` | final config + shaping against descending far from the pad | **141.3 ± 30.1** | **35.8 ± 11.1%** | **45.4 ± 9.8%** | **6.4 ± 3.3%** | done |
| A10 | `abl_vx_bins` | A9 + finer vx bins around 0 | 100.6 ± 14.5 | 22.2 ± 5.9% | 39.4 ± 8.9% | 11.2 ± 4.1% | done (worse) |
| F | 10-seed comparison | see section F | | | | | done |

---

## Q0: baseline (`q_learning`)

- **Config:** `configs/q_learning.yaml`
- **Command:** `python scripts/run_experiment.py configs/q_learning.yaml --workers 5`
- **Result:** return 25.8 ± 23.1, success 17.2 ± 6.2%.
  Outcomes: landed on pad 13.6 ± 4.9%, landed off pad 23.2 ± 5.8%, crash 45.4 ± 5.2%,
  out of bounds 7.0 ± 1.4%, timeout 10.8 ± 3.4%.
  Training MA100 reaches 0 at episode 3773 ± 308 (5/5 seeds), 100 at 10828 ± 2032 (4/5 seeds),
  never 200. Only 6.9% of the 248,832 discrete states visited (8.5M training steps).
  About 6 minutes for 5 seeds in parallel.
- **Observations:**
  - Training return plateaus at about +60 from episode ~9000. Epsilon reaches its floor
    (0.05) at episode ~6000 (0.9995^k = 0.05 → k ≈ 5990).
  - Greedy evaluation (+26) is below the training moving average (+60). Not explained yet.
  - About a quarter of evaluation episodes land off the pad.

## A1: pad-aligned x bins (`abl_pad_bins`)

- **Config:** `configs/ablations/pad_bins.yaml`
- **Command:** `python scripts/run_experiment.py configs/ablations/pad_bins.yaml --workers 5`
- **Hypothesis:** Baseline x edges are at ±0.333, so the pad [-0.2, 0.2] shares bins with the
  area next to it and the agent cannot tell "above the pad" from "just off it". Edges at
  ±0.2 should raise the landed-on-pad rate and lower landed-off-pad. Table size unchanged.
- **Result:** return 7.7 ± 19.8 (baseline 25.8 ± 23.1), success 15.0 ± 3.9% (17.2 ± 6.2%).

  | Outcome | Baseline | A1 |
  |---|---|---|
  | Landed on pad | 13.6 ± 4.9% | 15.4 ± 5.3% |
  | Landed off pad | 23.2 ± 5.8% | **15.2 ± 3.8%** |
  | Crash | 45.4 ± 5.2% | 51.4 ± 6.2% |
  | Out of bounds | 7.0 ± 1.4% | 7.4 ± 3.1% |
  | Timeout | 10.8 ± 3.4% | 10.6 ± 4.7% |

  Coverage 7.0% (baseline 6.9%). MA100 ≥ 100 reached at 14260 ± 2648 (4/5 seeds),
  later than baseline (10828 ± 2032).
- **Conclusion:** Partly confirms the hypothesis. Off-pad landings drop by about 8 points
  (more than one std), so the agent can now tell when it is not above the pad. But those
  episodes do not become on-pad landings (+1.8 points, within noise); most turn into crashes
  instead. Return and success are lower but within one std of the baseline, so with 5 seeds
  there is no significant difference. The x resolution was not the main bottleneck: crashes
  (~50%) are, which points at control near the ground (vertical speed, angle), not position.

## A2: slower epsilon decay (`abl_slow_eps`)

- **Config:** `configs/ablations/slow_eps.yaml`
- **Command:** `python scripts/run_experiment.py configs/ablations/slow_eps.yaml --workers 5`
- **Motivation:** In the baseline, training return plateaus at episode ~9000, shortly after
  epsilon reaches its floor (episode ~6000). The plateau stays flat for the remaining 11,000
  episodes, so the limit looks like exploration, not training length.
- **Hypothesis:** Exploring for longer (epsilon floor reached at episode ~15,000) lets the
  agent visit more states and learn soft landings, giving a higher final return and fewer
  crashes. Expected cost: lower training return early on (more random actions).
- **Result:** final greedy return 7.8 ± 38.1 (baseline 25.8 ± 23.1), success 16.6 ± 3.9%
  (17.2 ± 6.2%), landed on pad 12.8 ± 3.3%, landed off pad 15.4 ± 4.6%, crash 51.8 ± 4.3%,
  timeout 11.8 ± 2.8%. Coverage 6.8%. MA100 ≥ 0 at 7229 ± 596 (baseline 3773), ≥ 100 at
  13148 ± 849 (4/5 seeds).

  Training return over the last 2,000 episodes (ε = 0.05 in both runs), per seed:

  | Seed | Baseline train | Baseline greedy eval | A2 train | A2 greedy eval |
  |---|---|---|---|---|
  | 0 | 64.2 | 64.0 | 65.3 | 23.2 |
  | 1 | 44.2 | 25.1 | 77.3 | 30.9 |
  | 2 | 67.3 | -8.3 | 77.6 | 7.7 |
  | 3 | 54.6 | 29.0 | 74.1 | 42.3 |
  | 4 | 64.1 | 19.0 | 54.4 | -65.1 |
  | mean | 58.9 | 25.8 | 69.7 | 7.8 |

- **Conclusion:** Mixed. Slower decay delays early learning as expected (MA100 ≥ 0 about 3,500
  episodes later) and gives a better training return at the end (69.7 vs 58.9, 4 of 5 seeds
  higher). But the greedy evaluation does not improve: it is lower on average and much more
  spread out (± 38), mainly because seed 4 collapses to -65.
- **New question:** in both runs the greedy evaluation is clearly worse than the training
  return of the same agent (e.g. baseline seed 2: +67 in training, -8 greedy). Two possible
  reasons: (a) the 100 fixed evaluation start states differ from training, or (b) the fully
  greedy policy itself is worse, e.g. it gets stuck repeating the same action in coarse
  states where some randomness would help. Next step (D1) separates the two.

## D1: greedy vs. slightly noisy evaluation (diagnostic, no training)

- **Command:** `python scripts/evaluate_policy.py results/q_learning --epsilons 0 0.05 0.1`
  (and the same for `results/abl_slow_eps`)
- **Idea:** evaluate the same trained Q-tables on the same 100 start states, once greedy and
  once with ε = 0.05 / 0.1. If ε = 0.05 scores close to the training return, the gap comes
  from the greedy policy (b). If it stays low, the evaluation start states are harder (a).
- **Result (`results/q_learning`):**

  | ε at evaluation | Return | Success | On pad | Crash | Timeout |
  |---|---|---|---|---|---|
  | 0 (greedy) | 21.9 ± 25.6 | 16.6 ± 5.9% | 13.4 ± 4.7% | 47.2 ± 5.8% | 10.6 ± 3.5% |
  | 0.05 | 31.1 ± 30.9 | 19.2 ± 7.7% | 14.8 ± 6.0% | 51.0 ± 8.4% | 6.6 ± 0.8% |
  | 0.1 | 33.6 ± 17.3 | 19.6 ± 2.2% | 16.0 ± 3.0% | 51.0 ± 6.1% | 7.6 ± 2.2% |

  Greedy return differs from Q0's final evaluation (21.9 vs 25.8) because in never-visited
  states all Q-values are 0 and ties are broken randomly, so even the "greedy" policy is
  random there (93% of states are never visited).
- **Conclusion:** Both explanations contribute. A little noise helps by about +10 return,
  mostly by cutting timeouts (10.6% → 6.6%): the deterministic policy sometimes gets stuck
  repeating an action, consistent with coarse bins merging different situations. But the
  differences are within one std over 5 seeds, and ε = 0.05 on the evaluation states (+31)
  is still far below the training return at ε = 0.05 (+59), so the evaluation start states
  also seem harder than average. Not investigated further; focus moved to crashes.

## Crash analysis (state at first ground contact)

Done in the cloud workspace with a 5,000-episode Q-learning agent (seed 2, ε = 0.05,
400 episodes); same pattern expected for the 20k agents. State one step before the first
leg contact (or termination):

| Outcome | n | vy mean (p10..p90) | abs(angle) mean (p90) |
|---|---|---|---|
| Crash | 226 | -0.68 (-1.20..-0.17) | 0.41 (0.93) |
| Landed on pad | 46 | -0.23 (-0.42..-0.16) | 0.13 (0.41) |
| Landed off pad | 58 | -0.20 (-0.30..-0.14) | 0.13 (0.42) |

Crashes are landings that are too fast and too tilted. In the baseline discretization the
lowest y bin covers 0 to 0.167, so the whole final approach is one bin, and one vy bin
(-0.5 to -0.167) contains both safe and unsafe touchdown speeds.

## A3: finer height and vertical-speed bins near the ground (`abl_ground_bins`)

- **Config:** `configs/ablations/ground_bins.yaml`
- **Command:** `python scripts/run_experiment.py configs/ablations/ground_bins.yaml --workers 5`
- **Hypothesis:** If the agent can see how close it is to the ground and whether its descent
  speed is safe, it can learn to brake in time: fewer crashes, more landings, higher return.
  Same number of bins per variable, so the table size is unchanged.
- **Result:** final greedy return 36.5 ± 22.6 (baseline 25.8 ± 23.1), success 21.8 ± 2.6%
  (17.2 ± 6.2%), landed on pad 12.4 ± 2.0%, landed off pad 19.6 ± 5.9%, crash 51.0 ± 14.5%,
  out of bounds 4.8 ± 3.2%, timeout 12.2 ± 5.4%.
  MA100 ≥ 100 reached by **5/5 seeds** at 9408 ± 2115 (baseline 4/5 at 10828 ± 2032).
  Training return over the last 2,000 episodes: 72.3 ± 7.8 (baseline 58.9 ± 8.5), higher in
  4 of 5 seeds (per seed: 85.5, 68.2, 62.1, 70.5, 75.4 vs 64.2, 44.2, 67.3, 54.6, 64.1).
  Training crash rate over the last 2,000 episodes unchanged (38.4% vs 38.6%).
- **Conclusion:** Best configuration so far on every summary number: higher return, higher
  and more consistent success (std 2.6 vs 6.2), every seed reaches MA100 ≥ 100, and faster.
  The training-return gain (+13.4) is about 2.6 standard errors (Welch t-test, 5 vs 5 seeds),
  the final greedy gains are within one std. But the hypothesis is **not** confirmed: crashes
  did not go down. The gain comes from better episodes among the non-crashing ones (fewer
  out-of-bounds, higher returns), not from turning crashes into landings. Touchdown tilt
  (|angle| 0.41 rad in crashes vs 0.13 in landings) is not addressed yet.


## A4: finer angle bins (`abl_angle_bins`)

- **Config:** `configs/ablations/angle_bins.yaml`
- **Hypothesis:** Crashes touch down tilted (|angle| ≈ 0.41 rad vs 0.13 for landings). Baseline
  angle bins are 0.25 rad wide, so "upright" and "tilted by 14°" look the same. Finer bins
  around 0 (and finer angular velocity) should let the agent level out before touchdown:
  fewer crashes.
- **Result:** final greedy return **86.8 ± 27.8** (baseline 25.8 ± 23.1), success 17.8 ± 8.5%
  (17.2 ± 6.2%), landed on pad **28.6 ± 6.1%** (13.6%), landed off pad 30.6% (23.2%),
  crash **14.4 ± 3.2%** (45.4%), out of bounds 6.6%, timeout 19.8% (10.8%).
  Training return over the last 2,000 episodes **116.0 ± 7.0** (58.9 ± 8.5), higher in every
  seed (126.2, 122.0, 109.7, 107.9, 114.3); training crash rate 13.5% (38.6%).
  MA100 ≥ 100 reached by 5/5 seeds at episode 5427 (baseline 4/5 at 10828).
- **Conclusion:** **Largest effect of all experiments; hypothesis confirmed.** Crashes drop from 45% to 14%
  and pad landings double. The return gain (+61) is far larger than the seed-to-seed spread,
  and every seed improves. Angle resolution near upright was the main bottleneck. Success
  (return ≥ 200) does not rise as much because many landings score just under 200, and
  timeouts rise (10.8% → 19.8%): the agent now often avoids crashing by hovering instead.

## A5: per-step penalty (`abl_step_penalty`)

- **Config:** `configs/ablations/step_penalty.yaml`
- **Reward:** R'(s, a, s') = R(s, a, s') - c with c = 0.05 (training only; metrics use R).
- **Hypothesis:** Fewer timeouts (hovering), since staying in the air now costs more.
  Risk: crashing also becomes relatively cheaper, so crashes might go up.
- **Result:** return 26.2 ± 23.8, success 18.2 ± 4.1%, landed on pad 13.6 ± 1.6%, crash 46.0 ± 6.2%,
  timeout 11.0% (baseline 10.8%). Training return last 2,000 episodes 54.6 ± 9.3 (58.9).
  MA100 ≥ 100 reached by 4/5 seeds, later (16199 vs 10828).
- **Conclusion:** No effect. Timeouts are unchanged, so a penalty of 0.05 per step was too small to change
  the hovering behaviour (the main engine already costs 0.3 per step), and learning is slightly
  slower. Worth retrying on top of A4, where timeouts are now the second-largest failure.

## A6: discount factor and learning rate (`abl_gamma_0999`, `abl_gamma_095`, `abl_alpha_const`)

- **Configs:** `configs/ablations/gamma_0999.yaml`, `gamma_095.yaml`, `alpha_const.yaml`
- **Hypotheses:**
  - γ = 0.999: episodes last ~400 steps but the baseline horizon 1/(1-γ) is ~100 steps, so a
    longer horizon may value the landing bonus better. Risk: slower, noisier learning.
  - γ = 0.95: horizon ~20 steps, expected to be clearly worse (sanity check).
  - constant α = 0.1 instead of the visit-based schedule: keeps adapting late in training;
    may help since the baseline plateaus, or may be noisier.
- **Result:** 
  | Setting | Return | Success | On pad | Crash | Train return (last 2k) | MA100 ≥ 100 |
  |---|---|---|---|---|---|---|
  | baseline (γ 0.99, visit α) | 25.8 ± 23.1 | 17.2 ± 6.2% | 13.6% | 45.4% | 58.9 ± 8.5 | 4/5 |
  | γ = 0.999 | 42.0 ± 31.1 | 16.2 ± 3.4% | 17.6% | 32.8% | 68.9 ± 6.3 | 5/5 |
  | γ = 0.95 | -29.6 ± 11.0 | 6.0 ± 2.3% | 5.8% | 51.0% | 13.2 ± 7.0 | 0/5 |
  | constant α = 0.1 | 6.9 ± 21.1 | 15.4 ± 4.8% | 13.0% | 51.2% | 25.3 ± 7.4 | 1/5 |
- **Conclusion:** γ = 0.95 is clearly worse, as expected (short horizon). γ = 0.999 is slightly better
  (fewer crashes, higher training return, all seeds reach 100) but the greedy gain is within
  noise and out-of-bounds rises (7% → 16%). Constant α = 0.1 is much worse than the
  visit-count schedule (training return 25 vs 59): with α fixed, rarely updated estimates and
  noisy late updates both hurt; the decreasing schedule from the lecture (slide 48) matters.

## A7: angle + near-ground bins combined (`abl_angle_ground_bins`)

- **Config:** `configs/ablations/angle_ground_bins.yaml`
- **Command:** `python scripts/run_experiment.py configs/ablations/angle_ground_bins.yaml --workers 5`
- **Hypothesis:** A4 fixed tilt (crashes) and A3 helped the landing quality. They change
  different variables, so combining them should be at least as good as A4 alone.
  Candidate for the final Q-learning configuration.
- **Result:** final greedy return **119.7 ± 13.7** (A4 86.8 ± 27.8, baseline 25.8 ± 23.1),
  success **31.2 ± 7.9%** (A4 17.8%, baseline 17.2%), landed on pad 30.2 ± 9.2%, landed off
  pad 36.0 ± 7.8%, crash 14.8 ± 3.7%, out of bounds 3.0 ± 1.9%, timeout 16.0 ± 1.4%.
  Training return over the last 2,000 episodes **133.8 ± 4.4** (per seed 129.9, 139.8, 138.1,
  129.2, 131.8; A4 116.0, baseline 58.9). MA100 ≥ 100 reached by 5/5 seeds at episode
  5995 ± 685 (baseline 10828, 4/5). State coverage 12.4% (baseline 6.9%).
- **Conclusion:** Best configuration. The two changes add up: A4 removes most crashes, A3 on
  top turns more of the remaining episodes into high-scoring landings (success 17.8% → 31.2%,
  fewer out-of-bounds and timeouts) and makes results much more consistent across seeds
  (return std 27.8 → 13.7). Learning is also about twice as fast as the baseline. Coverage
  nearly doubles: finer bins where the lander actually flies spread visits over more states.
  The largest remaining failure is now landing **off the pad** (36%).

## A8: A7 + pad-aligned x bins (`abl_angle_ground_pad_bins`)

- **Config:** `configs/ablations/angle_ground_pad_bins.yaml`
- **Command:** `python scripts/run_experiment.py configs/ablations/angle_ground_pad_bins.yaml --workers 5`
- **Hypothesis:** In A7, off-pad landings (36%) are the largest failure. In A1, pad-aligned x
  edges cut off-pad landings by about 8 points, but on the baseline those episodes became
  crashes because the agent could not control its tilt. A7 controls tilt well (crash 15%),
  so the same x edges may now turn off-pad landings into pad landings.
- **Result:** final greedy return 127.3 ± 17.7 (A7 119.7 ± 13.7), success 32.8 ± 4.0%
  (31.2 ± 7.9%), landed on pad 34.6 ± 7.7% (30.2%), landed off pad 31.2 ± 9.2% (36.0%),
  crash 13.2 ± 2.0% (14.8%), out of bounds 1.4% (3.0%), timeout 19.6 ± 6.8% (16.0%).
  Training return over the last 2,000 episodes **145.5 ± 4.6** (per seed 149.7, 140.7, 141.4,
  143.5, 152.3) vs A7 133.8 ± 4.4; training pad landings 39.4% vs 33.4%.
  MA100 ≥ 100 at episode 5779 ± 440 (5/5).
- **Conclusion:** Hypothesis confirmed, with a modest effect. Pad landings go up and off-pad
  landings go down by about 5 points in the greedy evaluation (within one std), and the
  training return is higher in every comparison of seeds (+11.7, about 4 standard errors).
  Unlike A1 on the baseline, the extra x resolution no longer turns into crashes, because
  the agent can now control its tilt: the benefit of one design choice depends on the
  others. **A8 is the final Q-learning configuration** (`configs/q_learning_final.yaml`).

## A9: shaping against descending far from the pad (`abl_low_far_shaping`)

- **Config:** `configs/ablations/low_far_shaping.yaml` (built on the final config, A8)
- **Command:** `python scripts/run_experiment.py configs/ablations/low_far_shaping.yaml --workers 5`
- **Observation (watching the A8 agent):** the agent reduces thrust as it gets close to the
  ground. When the lander is still far from the pad horizontally at that point, it rarely
  recovers and lands off the pad (31% of evaluation episodes).
- **Reward:** potential-based shaping (Ng et al., 1999), R' = R + γΦ(s') − Φ(s) with
  Φ(s) = −w · |x| · (1 − min(y, 1)), w = 100, Φ = 0 at terminal states.
  Φ ≈ 0 high up; Φ(x = 0.5, y = 0) = −50. Descending while far from the pad costs reward,
  moving over the pad before descending earns reward.
- **Hypothesis:** fewer off-pad landings, more pad landings. Potential-based shaping keeps
  the optimal policy unchanged in theory, so any effect should come from faster or better
  learning, not from a different goal. Note: the environment's own shaping term is
  Φ(s') − Φ(s) without γ, so it is not exactly potential-based; ours includes γ.
- **Result:** final greedy return 141.3 ± 30.1 (A8 127.3 ± 17.7), success 35.8 ± 11.1%
  (32.8 ± 4.0%), landed on pad **45.4 ± 9.8%** (34.6 ± 7.7%), landed off pad 28.6 ± 4.7%
  (31.2%), crash **6.4 ± 3.3%** (13.2 ± 2.0%), out of bounds 4.0% (1.4%), timeout 15.6% (19.6%).
  Per seed (return / pad / crash): 187.9 / 54% / 2%, 95.8 / 28% / 9%, 152.6 / 55% / 4%,
  141.8 / 47% / 6%, 128.3 / 43% / 11%.
  Training, last 2,000 episodes: return 144.2 (A8 145.5), pad landings 46.3% (A8 39.4%),
  higher in every seed (45.6, 41.8, 53.8, 46.4, 43.8).
- **Conclusion:** Pad landings rise by about 11 points and crashes halve, in the greedy
  evaluation and consistently in training. Off-pad landings drop only slightly: the shaping
  mostly turns crashes and timeouts near the pad into pad landings, rather than rescuing
  landers that are already far away. The training return under the original reward is
  unchanged, consistent with potential-based shaping not changing what is optimal but
  changing how the agent gets there. Greedy return is higher on average but with more spread
  (one weak seed, 95.8), so the gain is within one std over 5 seeds. Included in the
  10-seed comparison (F) to settle it.

## TODO before run F: horizontal drift

- **Observation (watching A9, 28 Nov):** the lander drifts a lot left and right.
- **To check first:** horizontal speed (vx) is the only variable whose bins were never
  changed. Baseline edges -1.0, -0.5, 0, 0.5, 1.0: everything from "still" to "drifting at
  0.5" is one bin on each side, so the agent cannot tell a small sideways drift from none.
  The heuristic controller keeps vx roughly within ±0.7 (p1..p99).
- **Candidate experiment (A10):** finer vx bins around 0 (same number of bins), on top of
  the current best config. Possibly also a vx term in the shaping.
- If A10 helps, include it in run F before running the 10 seeds.

## A10: finer horizontal-speed bins (`abl_vx_bins`)

- **Config:** `configs/ablations/vx_bins.yaml` (built on A9)
- **Command:** `python scripts/run_experiment.py configs/ablations/vx_bins.yaml --workers 5`
- **Change:** vx edges -1.0, -0.5, 0, 0.5, 1.0 → -0.5, -0.2, 0, 0.2, 0.5 (same bin count).
- **Hypothesis:** the agent can now see small sideways drift and correct it earlier: fewer
  off-pad landings (28.6% in A9), more pad landings (45.4% in A9).
- **Result:** final greedy return 100.6 ± 14.5 (A9 141.3 ± 30.1), success 22.2 ± 5.9%
  (35.8%), landed on pad 39.4 ± 8.9% (45.4%), landed off pad 26.4 ± 8.4% (28.6%),
  crash 11.2 ± 4.1% (6.4%), timeout 19.6% (15.6%). Coverage 16.3% (A9 11.6%).
  Training return over the last 2,000 episodes 116.8 (A9 144.2), lower in every seed
  (120.1, 108.1, 126.3, 119.9, 109.7 vs 155.4, 143.1, 145.0, 137.4, 140.0).
  500-episode moving average at episodes 5k / 10k / 15k / 20k: -6 / 79 / 115 / 122
  (A9: 32 / 116 / 130 / 152).
- **Conclusion:** Worse; not adopted. Off-pad landings barely change (within noise), and
  everything else gets worse. Two likely reasons: (1) everything faster than ±0.5 is now one
  bin, but the lander often moves faster than that on its way down (random initial push),
  so resolution was moved away from speeds that matter during the approach; (2) more
  distinct states are visited (coverage 11.6% → 16.3%), so each is visited less often and
  learning is slower: at every point of training A10 is behind A9 and still rising at the
  end. Finer bins are not free: they trade resolution against how often each state is
  visited. The drift seen in the videos is probably not caused by the vx bins alone.

## F: final comparison with 10 seeds

- **Why:** effects between ablations were often within one std over 5 seeds. The headline
  comparison in the report uses 10 seeds (0-9): random, heuristic, baseline Q-learning,
  final Q-learning (A8, state representation only), and final + shaping (A9).
- **Commands:**
  ```bash
  S="0 1 2 3 4 5 6 7 8 9"
  python scripts/run_experiment.py configs/random.yaml                      --name random_10s     --seeds $S --workers 5
  python scripts/run_experiment.py configs/heuristic.yaml                   --name heuristic_10s  --seeds $S --workers 5
  python scripts/run_experiment.py configs/q_learning.yaml                  --name q_baseline_10s --seeds $S --workers 5
  python scripts/run_experiment.py configs/q_learning_final.yaml            --name q_final_10s    --seeds $S --workers 5
  python scripts/run_experiment.py configs/ablations/low_far_shaping.yaml   --name q_shaped_10s   --seeds $S --workers 5
  python scripts/plot_results.py results/random_10s results/heuristic_10s results/q_baseline_10s results/q_final_10s results/q_shaped_10s --out figures/final
  ```
- **Result** (`figures/final/`, 10 seeds, 100 fixed evaluation episodes each):

  | Method | Return | Success (≥200) | On pad | Crash | Timeout | MA100 ≥ 0 |
  |---|---|---|---|---|---|---|
  | Random | -190.8 ± 4.7 | 0.0% | 0.0% | 89.4% | 0.0% | - |
  | Heuristic | 256.6 ± 0.0 | 95.0% | 85.0% | 1.0% | 0.0% | - |
  | Q-learning, baseline bins | 29.1 ± 29.3 | 19.6 ± 7.5% | 17.3 ± 7.6% | 42.4 ± 8.0% | 11.1 ± 3.9% | 3801 (10/10) |
  | Q-learning, final bins (A8) | 120.5 ± 22.9 | 30.1 ± 5.6% | 29.2 ± 8.4% | 14.7 ± 3.7% | 18.6 ± 5.6% | 3827 (10/10) |
  | Q-learning, final bins + shaping (A9) | **147.5 ± 25.1** | **37.8 ± 9.9%** | **48.1 ± 8.0%** | **6.1 ± 2.6%** | 15.7 ± 4.1% | 3816 (10/10) |

  Welch t-tests over the 10 per-seed values:
  - final bins vs. baseline: return p = 1e-6, success p = 0.004, pad p = 0.006,
    crash p = 4e-7 (all significant).
  - shaping vs. final bins: return p = 0.03, pad landings p = 0.0001, crash p = 3e-5,
    off-pad p = 0.035 (significant); success p = 0.06 and timeout p = 0.23 (not significant).
  - One A9 seed reached a 100-episode training average ≥ 200 (episode 15529); none of the others.
  - A9 per-seed returns: 187.9, 95.8, 152.6, 141.8, 128.3, 131.8, 162.8, 172.8, 165.3, 136.0.
    Median seed for videos: seed 2 (152.6) or seed 3 (141.8).
  - Training-return curves of A8 and A9 overlap (both measured with the original reward):
    the shaping changes how the agent lands, not the return it collects during training.
- **Conclusion:** The 10-seed run confirms the 5-seed findings. Choosing the bin placement
  by experiment (A8) raises the return from 29 to 121 and cuts crashes from 42% to 15%.
  The shaping (A9) adds a further significant gain: pad landings 29% → 48%, crashes
  15% → 6%, return 121 → 148. **A9 is the final Q-learning method.** It covers 75% of the
  gap between the random agent and the heuristic controller in return, but still lands on
  the pad in only about half of the episodes, vs. 85% for the heuristic.

---

# Method 2: DQN

Code: `lunar_rl/agents/dqn.py`. Config: `configs/dqn.yaml`; ablations in `configs/dqn_ablations/`.
The network sees the raw 8-dimensional state (no bins). Budget 200,000 environment steps per
seed (~430-1,900 episodes), about 2 minutes per seed on the MacBook. Evaluation identical to
the tabular runs (same 100 fixed start states, greedy, original reward). 5 seeds each.
Starting hyperparameters from the tuned LunarLander DQN settings in RL Baselines3 Zoo
(Raffin, 2020), cited in the config; a sensitivity study on them is planned.

## Summary (5 seeds)

| Name | Change vs. DQN baseline | Return | Success | On pad | Off pad | Crash | Timeout | Steps to MA ≥ 100 |
|---|---|---|---|---|---|---|---|---|
| `dqn` | baseline | 203.6 ± 20.3 | 67.6 ± 12.5% | 66.6 ± 12.5% | 2.0% | 18.0 ± 4.3% | 13.2 ± 12.4% | 108,562 (5/5) |
| `dqn_no_target` | no target network | -232.7 ± 404.8 | 37.6 ± 46.2% | 37.6% | 0.4% | 60.2 ± 48.7% | 1.8% | 66,645 (4/5) |
| `dqn_no_replay` | no experience replay | -30.7 ± 70.6 | 13.4 ± 8.7% | 9.0% | 11.2% | 71.2 ± 22.0% | 8.6% | never (0/5) |
| `dqn_double` | Double DQN target | 215.6 ± 51.5 | 67.2 ± 29.3% | 61.0% | 10.4% | 5.8 ± 5.9% | 21.0 ± 26.0% | 96,428 (4/5) |
| `dqn_small_net` | hidden [64, 64] | 167.9 ± 64.1 | 50.4 ± 28.8% | 50.8% | 11.2% | 20.0 ± 19.4% | 18.0 ± 12.8% | 116,604 (4/5) |
| `dqn_shaping` | A9 shaping (low & far) | 181.4 ± 63.4 | 52.6 ± 30.7% | 50.8% | 2.4% | 6.0 ± 4.9% | 34.4 ± 35.8% | 91,453 (5/5) |

For comparison, tabular Q-learning final (A9, 10 seeds): return 147.5 ± 25.1, pad 48.1%,
off pad 27.5%, crash 6.1%; MA ≥ 100 after ~2.0M steps (DQN baseline: ~109k, ~18x fewer).

## DQN-0: baseline (`dqn`)

- **Result:** return 203.6 ± 20.3 (mean above the 200 "solved" level), success 67.6%, pad
  66.6%, off pad 2.0%, crash 18.0%, timeout 13.2% (one seed 38%). Per-seed return 202.5,
  229.4, 175.4, 188.3, 222.5.
- **Versus tabular A9:** higher return (204 vs 148) and pad landings (67% vs 48%); off-pad
  landings almost gone (2% vs 28%): with the exact position it aligns with the pad. Reaches
  a training average of 0 / 100 after ~56k / ~109k steps vs. ~821k / ~2.0M for tabular A9.
  But **more crashes** (18% vs 6%).
- **Observation (watching seed 0):** crashes are near-perfect landings that touch down
  slightly too fast, not tilted approaches like the tabular agent's. To check with a
  touchdown analysis.
- **Instability:** greedy evaluations during training swing a lot (seed 4: 46 → 248 within
  the last 8 evaluations). The final score depends on the exact stopping point.

## DQN-D1: no target network (`dqn_no_target`)

- **Result:** bimodal. 2 seeds end as the best DQN agents so far (280.0 with 97% pad
  landings; 245.8), 3 seeds collapse completely (return -563, 100% crash, every episode
  ~67 steps: the lander dives straight down). All 3 collapsed seeds had reached a greedy
  evaluation of 191-266 earlier in training before diverging.
- **Conclusion:** without a target network learning can work very well but is unstable:
  the moving target lets errors feed back into themselves until the Q-values blow up.
  The clearest demonstration of why DQN uses a target network (mean ± std 233 ± 405 is
  misleading here; report the per-seed outcome).

## DQN-D2: no experience replay (`dqn_no_replay`)

- **Result:** return -30.7 ± 70.6, crash 71%, no seed reaches a training average of 100.
  Per-seed return 19.2, 39.2, -152.0, -67.7, 7.7. Best greedy evaluation during training
  118-205, but not kept.
- **Conclusion:** the largest drop of all components. Learning from each transition once, in
  order, makes the network chase the most recent situation and forget earlier ones; it
  performs at the level of the tabular baseline despite seeing the exact state.

## DQN-D3: Double DQN (`dqn_double`)

- **Result:** return 215.6 ± 51.5 (baseline 203.6 ± 20.3), crash **5.8%** (18.0%), but
  timeout 21% and off pad 10%. Three seeds are the best runs of the study (272.9 / 263.6 /
  232.2, pad landings 95% / 97% / 67%), two are weaker (156.5 with 72% timeouts; 153.0
  with 40% off-pad landings).
- **Conclusion:** mixed. Fewer crashes and the best individual agents, but more spread
  across seeds, so with 5 seeds not significantly better than the baseline.

## DQN-D4: smaller network (`dqn_small_net`)

- **Result:** return 167.9 ± 64.1, success 50.4%, crash 20%. Per seed 192.3, 67.9, 120.3,
  225.5, 233.8.
- **Conclusion:** a 64x64 network (~4.9k weights, ~200x fewer numbers than the 1M-entry
  Q-table) can still land well (two seeds above 225), but less reliably than 256x256.

## DQN-D5: low & far shaping from tabular A9 (`dqn_shaping`)

- **Result:** return 181.4 ± 63.4, crash **6.0%** (baseline 18.0%), off pad 2.4% (2.0%),
  timeout **34.4%** (13.2%): two seeds hover in 83% and 73% of episodes; one seed flies out
  of bounds in 29%. Best seed 255.9 (90% pad).
- **Conclusion:** as in tabular A4/A9, the shaping cuts crashes about threefold, but here
  the agent often avoids crashing by hovering instead of landing. Off-pad landings, the
  problem the shaping was designed for, are already rare with DQN, so the net effect is
  negative on average. Shaping helped tabular mainly by compensating for what coarse bins
  hide.

## Overall (DQN ablations)

- Replay and target network are both essential: removing replay breaks learning, removing
  the target network makes it diverge in 3 of 5 seeds.
- DQN results vary a lot with the stopping point and the seed. Several variants (Double,
  shaping, no target) produce individual agents better than the baseline but less reliably.
  Next: hyperparameter sensitivity, aimed partly at this instability (learning rate,
  target update interval, epsilon schedule, γ).

## DQN-CA: touchdown analysis (why does DQN crash?)

- **Command:** `python scripts/touchdown_analysis.py results/dqn results/dqn_double`
  (no training; final checkpoints, the 100 fixed evaluation episodes per seed). Run in the
  cloud workspace on the Mac's checkpoints, so counts can differ by a few episodes from the
  Mac's own evaluation (Box2D differs slightly across platforms).
- **Observation it tests (watching DQN-0):** crashes look like good landings, centred, that
  touch down slightly too fast.
- **Result:** state one step before the first ground contact.

  | Agent | Group | n | vy mean (p10..p90) | abs(vx) | abs(angle) mean (p90) | over pad |
  |---|---|---|---|---|---|---|
  | DQN-0 | crash | 91 | -0.56 (-1.20..-0.25) | 0.43 | 0.17 (0.39) | 59% |
  | DQN-0 | landed | 342 | -0.24 (-0.40..-0.10) | 0.20 | 0.08 (0.17) | 90% |
  | Double (D3) | crash | 27 | -0.23 (-0.52..-0.10) | 0.19 | 0.07 (0.14) | 26% |
  | Double (D3) | landed | 358 | -0.15 (-0.26..-0.06) | 0.13 | 0.06 (0.12) | 81% |

  Tabular crashes for comparison (crash analysis, 5k agent): vy -0.68, abs(angle) 0.41.
- **Conclusion:** the observation holds. DQN crashes arrive more than twice as fast as its
  safe landings (and twice as fast sideways), mostly over the pad, and much less tilted than
  the tabular crashes (0.17 vs 0.41 rad): the problem is speed, not orientation.
  Double DQN lands more slowly overall (-0.15 vs -0.24), which explains its fewer crashes;
  its remaining crashes are slow and mostly off the pad, a different failure.

## DQN-D6: shaping for a slow touchdown (`dqn_slow_landing`, `dqn_slow_landing_w50`)

- **Configs:** `configs/dqn_ablations/slow_landing.yaml` (w = 100),
  `configs/dqn_ablations/slow_landing_w50.yaml` (w = 50). Built on DQN-0.
- **Reward:** potential-based shaping Φ(s) = -w · ||(vx, vy)|| · (1 - min(y, 1)): ~0 high
  up, most negative when low and fast. Φ(vy = -0.56, ground) = -56 vs -24 at -0.24 (w = 100).
  The environment already penalizes speed (100 · ||v||) at every height; this term doubles
  (w = 100) or adds half again (w = 50) near the ground.
- **Hypothesis:** fewer crashes by slowing down before touchdown, without the hovering seen
  in DQN-D5; two weights to see a dose-response and whether the weaker one avoids hovering.
- **Result:**

  | Setting | Return | Success | On pad | Crash | Out of bounds | Timeout | Steps to MA ≥ 100 | MA ≥ 200 reached |
  |---|---|---|---|---|---|---|---|---|
  | DQN-0 (baseline) | 203.6 ± 20.3 | 67.6% | 66.6% | 18.0% | 0.2% | 13.2% | 108,562 | 1/5 seeds |
  | D6, w = 100 | 126.3 ± 225.6 | 70.2% | 72.2% | **4.6%** | 15.2% | 7.4% | **56,299** | **4/5** |
  | D6b, w = 50 | 207.0 ± 60.1 | 65.0% | 63.6% | 16.2% | 0.2% | 18.6% | 70,855 | 2/5 |

  Per seed, w = 100: 254.2 (93% pad, 3% crash), 217.8 (85%, 4%), 244.6 (87%, 8%),
  **-324.3** (seed 3: diverged late in training, 74% out of bounds, greedy evaluation fell to
  -1657 after peaking at 212), 239.1 (96%, 1%). Median 239.1 (baseline median 202.5).
  Without seed 3: 238.9 ± 13.6, crash 4%, pad 90%.
  Per seed, w = 50: 135.1 (44% crash), 244.0, 132.9 (63% timeout), 256.0, 267.1.
- **Conclusion:** hypothesis confirmed for 4 of 5 seeds at w = 100: crashes fall from 18% to
  under 5%, pad landings rise to 85-96%, without the hovering seen in DQN-D5, and learning is
  about twice as fast (MA ≥ 100 after 56k vs 109k steps; 4 of 5 seeds reach MA ≥ 200 vs 1 of
  5). But one seed diverged, which drags the mean below the baseline: the shaping helps what
  the agent learns, not the general instability of DQN training. w = 50 lies in between
  (dose-response): weaker shaping, weaker effect, and two weak seeds.
  **Candidate final DQN = DQN-D6 (w = 100)**, to be tuned for stability and compared with the
  baseline over 10 seeds.

## DQN hyperparameter sensitivity (on DQN-D6)

- **Why:** the starting hyperparameters come from RL Baselines3 Zoo (cited), so we show how
  sensitive the method is to them, one at a time, on the candidate final configuration
  (DQN-D6, w = 100). Second aim: DQN-D6's one weakness, a seed that diverged late in
  training; learning rate and target update interval are the usual levers for stability.
- **Configs:** `configs/dqn_hparams/` (each changes exactly one value of DQN-D6).

| ID | Name | Change vs. DQN-D6 | Return (median seed) | Success | On pad | Crash | Timeout | Diverged seeds |
|---|---|---|---|---|---|---|---|---|
| D6 | `dqn_slow_landing` | (reference) | 126.3 ± 225.6 (239.1) | 70.2% | 72.2% | 4.6% | 7.4% | 1/5 |
| H1 | `dqn6_lr_1e-4` | learning rate 0.00063 → 0.0001 | **231.7 ± 26.2** (median 248.2) | **82.8%** | 76.2% | 4.8% | 10.2% | **0/5** |
| H2 | `dqn6_lr_3e-4` | learning rate 0.00063 → 0.0003 | 208.8 ± 58.7 (241.2) | 74.8% | 75.6% | 13.6% | 7.4% | 0/5 (one weak seed, 48% crash) |
| H3 | `dqn6_target_1000` | target update 250 → 1000 steps | 184.7 ± 47.8 (188.7) | 54.4% | 50.8% | 13.8% | 29.6% | 0/5 |
| H4 | `dqn6_eps_60k` | ε decay 24k → 60k steps | 139.7 ± 119.9 (227.9) | 50.4% | 47.2% | 7.4% | 31.6% | 0/5 (two weak seeds) |
| H5 | `dqn6_gamma_0999` | γ 0.99 → 0.999 | -1540.5 ± 824.5 | 0% | 0% | 0% | 0.6% | **5/5** (99% out of bounds) |

- **Command:**
  ```bash
  for f in lr_1e-4 lr_3e-4 target_1000 eps_60k gamma_0999; do
    python scripts/run_experiment.py configs/dqn_hparams/$f.yaml --workers 5 --quiet
  done
  ```
- **Result:** see the table. Learning speed (environment steps until the 100-episode
  training average reaches 100 / 200, seeds that reached it):
  D6 56k (5/5) / 102k (4/5); H1 107k (5/5) / 149k (**5/5**); H2 78k (5/5) / 134k (5/5);
  H3 77k (5/5) / 158k (2/5); H4 83k (4/5) / never; H5 54k (1/5) / never.
  Per seed, H1: 248.8, 217.0, 257.5, 248.2, 187.1 (crash 0-13%, no divergence).
  H5: all five seeds end with the lander flying off the screen (returns -626 to -3076).
- **Conclusion:**
  - **Learning rate is the decisive setting.** A 6x smaller rate (H1) removes the divergence
    (0/5 seeds), gives the best and most consistent result of all DQN runs (231.7 ± 26.2,
    success 82.8%, every seed reaches a training average of 200), at the cost of learning
    about half as fast early on. H2 (half the rate) is in between.
  - A slower target refresh (H3) and longer exploration (H4) are worse: more hovering.
  - γ = 0.999 (H5) breaks training completely: with a ~1000-step horizon the value targets
    become about ten times larger and learning diverges in every seed. Not tested on the
    baseline DQN, so the interaction with the shaping term is not separated.
  - **Final DQN = DQN-D6 + learning rate 0.0001** (`configs/dqn_final.yaml`, identical to H1).
  - Caveat: the setting was chosen on the same fixed evaluation states it is scored on, which
    favours it slightly; the 10-seed comparison (seeds 5-9 are new) partly checks this.

## DQN-F: final comparison with 10 seeds

- **Commands:**
  ```bash
  S="0 1 2 3 4 5 6 7 8 9"
  python scripts/run_experiment.py configs/dqn.yaml       --name dqn_10s       --seeds $S --workers 5
  python scripts/run_experiment.py configs/dqn_final.yaml --name dqn_final_10s --seeds $S --workers 5
  ```
- **Result** (10 seeds, 100 fixed evaluation episodes each):

  | Method | Return | Success | On pad | Off pad | Crash | Timeout | Seeds with training MA ≥ 200 |
  |---|---|---|---|---|---|---|---|
  | DQN baseline (`dqn_10s`) | 211.6 ± 30.0 | 66.9 ± 23.8% | 66.0% | 1.7% | 12.5 ± 8.3% | 19.3 ± 26.7% | 3/10 |
  | **DQN final** (`dqn_final_10s`) | **229.2 ± 26.7** | **79.4 ± 12.6%** | **76.7%** | 7.1% | **6.5 ± 9.1%** | **9.6 ± 6.6%** | **9/10** |
  | Tabular final (A9, `q_shaped_10s`) | 147.5 ± 25.1 | 37.8% | 48.1% | 27.5% | 6.1% | 15.7% | 1/10 |

  Per-seed return, final: 248.8, 217.0, 257.5, 248.2, 187.1, 178.2, 224.8, 259.4, 231.4, 239.9
  (median 235.6; closest to the mean: seed 8). Baseline: 202.5, 229.4, 175.4, 188.3, 222.5,
  236.4, 249.4, 216.6, 243.2, 151.8 (median 219.6; closest to the mean: seed 7).
  No seed diverged in either run. Steps until training MA ≥ 100: ~100k for both.
  Tests (10 vs 10 seeds): return p = 0.20 (Welch), 0.19 (Mann-Whitney); success p = 0.19;
  crash p = 0.16; seeds reaching training MA ≥ 200, 9/10 vs 3/10: p = 0.02 (Fisher exact).
  Final DQN vs. tabular final: return p = 3e-6.
- **Conclusion:** the final DQN is better than the baseline DQN on every main metric (return
  +18, success +12.5 points, crashes and timeouts halved) and much more consistent in
  reaching the "solved" level during training (9/10 vs 3/10 seeds, significant), but with
  10 seeds the differences in the final evaluation are not statistically significant: DQN's
  seed-to-seed spread is large. The held-out seeds 5-9 behave like seeds 0-4 (final:
  178-259), so the choice of learning rate does not look like a lucky pick on seeds 0-4.
  Both DQN variants clearly beat the best tabular agent (229 vs 148, p = 3e-6).
  **Final method 2 = DQN final** (`configs/dqn_final.yaml`).
