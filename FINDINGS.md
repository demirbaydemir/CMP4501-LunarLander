# Key findings (Q-learning and DQN)

The conclusions we draw from the experiments, in one place. Each finding points to the
experiments in `EXPERIMENTS.md` that support it. Used for the report (Results, Analysis,
Discussion) and for the website. Numbers: final greedy evaluation on 100 fixed start states,
mean ± std over seeds (10 seeds for run F, 5 for the ablations).

## Headline result, tabular Q-learning (run F, 10 seeds)

| Method | Return | Success (≥200) | On pad | Crash |
|---|---|---|---|---|
| Random | -190.8 ± 4.7 | 0% | 0% | 89% |
| Q-learning, baseline bins | 29.1 ± 29.3 | 19.6% | 17.3% | 42.4% |
| Q-learning, final bins (A8) | 120.5 ± 22.9 | 30.1% | 29.2% | 14.7% |
| **Q-learning, final bins + shaping (A9), final method** | **147.5 ± 25.1** | **37.8%** | **48.1%** | **6.1%** |
| Heuristic controller (reference) | 256.6 | 95% | 85% | 1% |

- The final method covers about 75% of the return gap between the random agent and the
  heuristic controller.
- Both steps are statistically significant (Welch t-test, 10 seeds): final bins vs. baseline
  (return p = 1e-6, crash p = 4e-7); shaping vs. final bins (return p = 0.03, pad landings
  p = 0.0001, crash p = 3e-5). The success-rate gain from shaping is borderline (p = 0.06).
- One A9 seed reached a 100-episode training average of 200 (the "solved" level).

## Headline result across both methods (10 seeds each)

| Method | Return | Success (≥200) | On pad | Off pad | Crash | Timeout | Steps to train MA ≥ 100 |
|---|---|---|---|---|---|---|---|
| Random | -190.8 ± 4.7 | 0% | 0% | - | 89% | 0% | - |
| Tabular Q-learning, final (A9) | 147.5 ± 25.1 | 37.8% | 48.1% | 27.5% | 6.1% | 15.7% | ~2.0M |
| DQN baseline | 211.6 ± 30.0 | 66.9% | 66.0% | 1.7% | 12.5% | 19.3% | ~100k |
| **DQN final** | **229.2 ± 26.7** | **79.4%** | **76.7%** | 7.1% | 6.5% | 9.6% | ~101k |
| Heuristic controller (reference) | 256.6 | 95% | 85% | - | 1% | 0% | - |

- DQN final vs. tabular final: return p = 3e-6 (Welch). DQN learns from ~20x fewer
  environment steps (200k budget vs. ~11M used by the tabular runs).
- DQN final vs. DQN baseline: better on every metric, and 9/10 vs 3/10 seeds reach a
  training average of 200 (p = 0.02, Fisher); but the final-evaluation differences are not
  significant with 10 seeds (return p = 0.20, success p = 0.19, crash p = 0.16). See F13.

# Part 1: tabular Q-learning

## F1. State representation is the main bottleneck

- With uniform bins the agent visits only ~7% of the 248,832 states and plateaus at a
  training return of ~60 after episode ~9,000 (Q0).
- Changing only **where** the bin edges are (same number of bins, same table size) raised
  the return from 29 to 121 (A8 vs. baseline, 10 seeds). No other change came close.
- Supports: Q0, A1, A3, A4, A7, A8, F.

## F2. Crashes came from blindness to tilt at touchdown

- Crash analysis: at first ground contact, crashes have vertical speed ≈ -0.68 and
  |angle| ≈ 0.41 rad (~23°); safe landings ≈ -0.2 and ≈ 0.13 rad (~7°).
- Baseline angle bins were 0.25 rad (~14°) wide: "upright" and "clearly tilted" were the
  same state. Finer angle bins around upright (A4) cut crashes from 45% to 14% and raised
  the return from 26 to 87, the largest single effect.
- Supports: crash analysis, A4.

## F3. Design choices interact

- Pad-aligned x bins **alone** (A1) reduced off-pad landings, but those episodes turned into
  crashes: the agent tried to reach the pad without being able to control its tilt.
- The **same** change on top of angle and near-ground bins (A8) helped: once tilt was
  controlled, the extra position information could be used.
- Near-ground bins (A3) improved landing quality but not crashes; combined with angle bins
  (A7) the two effects added up (return 87 → 120, success 18% → 31%).
- Lesson: the value of a design choice depends on the others; evaluating changes one at a
  time from a fixed baseline can miss this.
- Supports: A1, A3, A4, A7, A8.

## F4. Finer is not always better: resolution vs. visits per state

- Finer vx bins (A10) made things worse (return 141 → 101, lower in every seed). States
  visited rose from 11.6% to 16.3%, so each state was visited less often and learning was
  slower at every point of training; everything faster than ±0.5 also became one bin.
- Finer bins helped where the lander spends a lot of time and where decisions are critical
  (angle near upright, height near the ground), and hurt elsewhere.
- Supports: A10, coverage numbers across experiments.

## F5. Reward shaping from an observation of the agent's behaviour worked

- Watching the agent: once low and far from the pad, it rarely recovered.
- Potential-based shaping Φ(s) = -100 · |x| · (1 - min(y, 1)) (Ng et al., 1999): descending
  far from the pad costs reward, getting over the pad first earns it.
- Result (10 seeds): pad landings 29% → 48%, crashes 15% → 6%, return 121 → 148.
- Mechanism differs from the hypothesis: off-pad landings fell only a little (35% → 28%);
  mostly crashes and timeouts **near** the pad turned into pad landings.
- The training-return curves with and without shaping overlap (both measured with the
  original reward), yet the greedy policies land very differently: the shaping changed
  how the agent lands, not the reward it collects while exploring. Consistent with
  potential-based shaping preserving the optimal policy while guiding learning.
- A simple per-step penalty (A5, -0.05) had no effect: too small next to the main engine's
  own cost of 0.3 per step.
- Supports: A5, A9, F.

## F6. Hyperparameters: the lecture's decreasing learning rate matters

- Visit-count learning rate α = max(0.01, 10 / (10 + N(s,a))) (CMP4501 RL I, slide 48) vs.
  constant α = 0.1: training return 59 vs. 25 (A6c).
- γ = 0.95 (horizon ~20 steps) is clearly worse than 0.99: the landing bonus is too far
  away (A6b). γ = 0.999 is slightly better but within noise (A6a).
- Slower ε decay (A2) improved the training return but not the greedy evaluation.
- Supports: A2, A6.

## F7. Where the final agent still fails

- Final method (A9, 10 seeds): landed off pad 27.5%, timeout (hovering) 15.7%, crash 6.1%.
- Observed in videos: sideways drift and overcorrection; hovering until the time limit
  when it cannot decide to land.
- Greedy evaluation is below the training return at ε = 0.05; a little action noise helps
  (+10 return, fewer timeouts): with coarse states the deterministic policy can get stuck
  repeating an action. In never-visited states all Q-values are 0, so even the greedy
  policy acts randomly there (D1).
- Supports: D1, A9, F, videos.

## F8. Tabular limit and motivation for the second method

- Our final result (148) is in the range reported for well-designed tabular methods on this
  task; naive discretization stays near random, and reliably solving it (≥ 200) generally
  needs function approximation.
- All our findings point to the same cause: a coarse, hand-designed state representation.
  The second method (approximate Q-learning / DQN, RL II) removes the bins altogether.

# Part 2: DQN

Details: EXPERIMENTS.md, section "Method 2: DQN". 5 seeds per experiment unless stated.

## F9. Removing the bins removes the tabular agent's main failure

- DQN sees the exact state and generalizes between similar states. Off-pad landings, the
  tabular agent's largest failure (27.5%), almost disappear (1.7% baseline DQN).
- It reaches a training average of 100 after ~100k environment steps vs. ~2.0M for the best
  tabular agent (~20x fewer), and its average return is above the "solved" level of 200.
- Confirms F1/F8 from the other side: the limit of the tabular method was its
  representation. Supports: DQN-0, DQN-F.

## F10. Experience replay and the target network are both essential

- No replay (DQN-D2): 71% crashes, no seed reaches a training average of 100; the network
  chases its latest situation and forgets the rest. The largest drop of all components.
- No target network (DQN-D1): 3 of 5 seeds diverge completely (every episode a straight dive,
  return -563) after having reached 190-266 earlier; the other 2 become very good agents.
  Learning can work but is unstable: the moving target feeds errors back into itself.
- The two ideas that made DQN work (Mnih et al., 2015), shown directly on this task.
  Supports: DQN-D1, DQN-D2.

## F11. DQN fails differently from the tabular agent: speed, not tilt

- Touchdown analysis: DQN crashes touch down more than twice as fast as its safe landings
  (vertical speed -0.56 vs -0.24, sideways 0.43 vs 0.20), mostly over the pad, and only
  slightly tilted (0.17 rad, vs 0.41 for tabular crashes).
- Double DQN descends more slowly overall (-0.15), which explains its fewer crashes (6% vs 18%).
- Supports: DQN-CA, DQN-D3; compare F2.

## F12. A reward designed from the failure analysis fixed it; one from the other method did not

- Slow-touchdown shaping Φ = -100 · speed · (1 - height) (DQN-D6), designed from F11:
  crashes 18% → under 5% and pad landings 85-96% in 4 of 5 seeds, learning about twice as
  fast. Half the weight gave about half the effect (dose-response).
- The tabular shaping (low & far, A9) reused on DQN (DQN-D5): crashes down but the agent
  hovers instead (timeouts 13% → 34%); off-pad landings, its target, were already rare.
  It mainly made up for what the tabular bins hid.
- Lesson: shaping works when it targets the failure the agent actually has; and avoiding
  crashes by hovering is a recurring side effect (also in tabular A4).
- Supports: DQN-D5, DQN-D6, DQN-D6b.

## F13. Learning rate controls DQN's instability; seed-to-seed spread stays large

- On DQN-D6, a 6x smaller learning rate (H1) removed the divergence (0/5 seeds vs 1/5) and
  gave the best 5-seed result (231.7 ± 26.2, success 83%, all seeds reach MA ≥ 200).
- Slower target refresh (H3) and longer exploration (H4) were worse (more hovering);
  γ = 0.999 (H5) diverged in all 5 seeds (agents fly off the screen).
- Starting hyperparameters came from RL Baselines3 Zoo (cited); the sweep shows which ones
  matter here.
- 10-seed check with 5 unseen seeds (DQN-F): final DQN better on every metric and far more
  reliable (9/10 vs 3/10 seeds reach MA ≥ 200, p = 0.02), but final-score differences are
  within DQN's large seed-to-seed spread (p ≈ 0.2). Honest wording for the report: "better
  and more reliable learning; final-score difference not significant with 10 seeds".
- Supports: DQN-H1..H5, DQN-F.

## F14. How much capacity is needed

- A 64x64 network (~4.9k weights, about 200x fewer numbers than the 1M-entry Q-table) still
  lands well in some seeds (two above 225), but less reliably (168 vs 204).
- Supports: DQN-D4.
