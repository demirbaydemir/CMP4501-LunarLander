# Learning to Land: Tabular Q-Learning vs. Deep Q-Networks on LunarLander-v3

**CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026, Bahçeşehir University. Group 18.**

| Name | Student No |
|---|---|
| Demir Baydemir | 2366840 |
| Efe Can Samsa | 2364542 |
| Mehmet Pektaş | 2200015 |

**Environment:** Gymnasium [`LunarLander-v3`](https://gymnasium.farama.org/environments/box2d/lunar_lander/) (discrete actions)
**Project website** (every experiment, interactive charts, videos of all agents): <https://demirbaydemir.github.io/CMP4501-LunarLander/>

This README is our project report. The repository contains every trained agent in this report,
so all results can be checked without training (see [How to run](#8-how-to-run)).

<p align="center">
  <img src="assets/dqn_final.gif" width="360" alt="Final DQN agent landing on the pad">
  <br><em>Our final agent (DQN) landing on the pad.</em>
</p>

## Summary

In LunarLander an agent must land a spacecraft on a pad by choosing one of four engine
commands at every step, from a continuous eight-dimensional state, with a reward that is
dominated by rare terminal events (landing or crashing). We compare **tabular Q-learning** on a
discretized state with a **Deep Q-Network (DQN)** that reads the raw state, and use controlled
one-change-at-a-time experiments and a failure analysis to explain what limits each method.

- For tabular Q-learning, *where* the bin edges are placed is the dominant design choice: it
  raises the greedy return from **29.1 ± 29.3** to **120.5 ± 22.9** (10 seeds). A
  potential-based shaping term, designed from watching the agent, raises it to **147.5 ± 25.1**.
- DQN removes the discretization and reaches **211.6 ± 30.0** with its baseline settings. A
  failure analysis showed that its crashes are touchdowns that are too fast; a slow-touchdown
  shaping term with a smaller learning rate gives **229.2 ± 26.7**, **76.7%** landings on the
  pad and **6.5%** crashes, from about **20× fewer** environment steps than the tabular agent.
- References: random agent −190.8, Gymnasium's hand-written controller 256.6.

### Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Methods](#2-methods)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Results](#6-results)
7. [Videos](#7-videos)
8. [How to run](#8-how-to-run)
9. [Discussion, limitations and next steps](#9-discussion-limitations-and-next-steps)

[References](#references) · [Team contributions](#team-contributions) · [AI use declaration](#ai-use-declaration)

---

## 1. Environment and problem

<p align="center">
  <img src="assets/env.png" width="900" alt="Three frames of one episode">
  <br><em>Three frames of one evaluation episode of the final DQN agent: the lander starts at the top with a random push (left),
  descends while correcting its tilt with the side engines (middle) and comes to rest between the flags that mark the pad (right; return 271).</em>
</p>

We use `LunarLander-v3` from Gymnasium 1.4.0 [8], simulated with the Box2D physics engine
(`box2d-py` 2.3.8), with discrete actions and default settings (no wind). A lander starts at the
top of the screen with a random push and has to come to rest on a pad between two flags by
firing its main engine or one of its side engines. The pad is always at $(0,0)$; the terrain
and the initial push change between episodes.

It is hard for a learning agent because the state is continuous (a tabular method must
discretize it, an approximate one must generalize), because the decisive reward ($+100$ for
coming to rest, $-100$ for a crash) arrives only at the end of episodes of several hundred
steps, and because a small tilt or a slightly too fast descent near the ground decides between
landing and crashing.

### Observations

The state is $s = (x, y, v_x, v_y, \theta, \omega, c_l, c_r)$:

| Variable | Meaning |
|---|---|
| $x, y$ | horizontal and vertical position ($x = 0$ at the pad centre, $y = 0$ at pad height) |
| $v_x, v_y$ | horizontal and vertical velocity |
| $\theta, \omega$ | angle and angular velocity |
| $c_l, c_r \in \lbrace 0,1 \rbrace$ | whether the left / right leg touches the ground |

The state is fully observed (velocities are part of the observation). Transitions are
deterministic given the physics, except for the random initial push and terrain at reset and a
small random dispersion of the engine impulses.

### Actions

Four discrete actions: **0** do nothing, **1** fire the left orientation engine, **2** fire the
main engine, **3** fire the right orientation engine.

### Goal

The problem is an episodic MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$. The agent maximises
the expected discounted return

$$
G_t = \sum_{k=0}^{T-t-1} \gamma^{k}\, r_{t+k+1}, \qquad \gamma = 0.99,
$$

where $T \le 1000$ is the episode length. The per-step reward of the environment is

$$
R(s,a,s') =
\begin{cases}
+100 & \text{if the lander comes to rest in } s',\\
-100 & \text{if it crashes or leaves the screen in } s',\\
\Psi(s') - \Psi(s) - c(a) & \text{otherwise,}
\end{cases}
$$

with the environment's own shaping

$$
\Psi(s) = -100\sqrt{x^2+y^2} - 100\sqrt{v_x^2+v_y^2} - 100\,\lvert\theta\rvert + 10\,(c_l + c_r)
$$

(moving towards the pad, slowing down, staying upright and touching down are rewarded) and fuel
cost $c(a) = 0.3$ for the main engine, $0.03$ for a side engine and $0$ for doing nothing.
The terminal $\pm 100$ replaces the step reward, and coming to rest takes precedence.
**An episode with return $\ge 200$ counts as solved.**

| Component | Description |
|---|---|
| States $\mathcal{S}$ | $\mathbb{R}^6 \times \lbrace 0,1 \rbrace^2$ |
| Actions $\mathcal{A}$ | 4: do nothing, left engine, main engine, right engine |
| Termination | crash (body touches the ground), $\lvert x\rvert \ge 1$ (out of the screen), or lander at rest |
| Truncation | 1000 steps (time limit; treated as non-terminal when learning) |

To understand failures we classify how every evaluation episode ends: **landed on pad** (at rest
with $\lvert x\rvert \le 0.2$), **landed off pad**, **crash**, **out of bounds**, or **timeout**
(still flying, typically hovering, after 1000 steps).

---

## 2. Methods

We compare two value-based methods from the course. Both learn an action-value function
$Q(s,a)$, the expected return of taking action $a$ in state $s$ and acting optimally afterwards,
with the same bootstrapped Q-learning target. They differ in how $Q$ is represented.

### Method A: tabular Q-learning on a discretized state

**State representation.** A discretization function maps the continuous part of the state to a
table index:

$$
\phi(s) = \big(b_1(x),\ b_2(y),\ b_3(v_x),\ b_4(v_y),\ b_5(\theta),\ b_6(\omega),\ c_l,\ c_r\big),
$$

where $b_i(z)$ is the index of the interval of $z$ between consecutive bin edges (values beyond
the outer edges fall into the outer bins). We use $(6,6,6,6,8,6)$ bins, so there are
$6^5 \cdot 8 \cdot 2^2 = 248832$ discrete states.

- **Baseline (Q0):** uniform bins over fixed ranges, $x \in [-1,1]$, $y \in [-0.1, 1.5]$,
  $v_x \in [-1.5,1.5]$, $v_y \in [-1.5, 0.5]$, $\theta \in [-1,1]$, $\omega \in [-2,2]$.
- **Final agent (A9):** the same number of bins, but the edges are placed where decisions are
  made ([Section 5](#5-experiments-and-comparisons)):

| Variable | Inner bin edges of the final agent | Why |
|---|---|---|
| $x$ | −0.6, −0.2, 0, 0.2, 0.6 | inner edges on the pad borders |
| $y$ | 0.05, 0.15, 0.3, 0.6, 1 | fine near the ground |
| $v_y$ | −1, −0.6, −0.4, −0.25, −0.1 | fine for slow descent |
| $\theta$ | −0.5, −0.25, −0.1, 0, 0.1, 0.25, 0.5 | fine around upright |
| $\omega$ | −0.8, −0.3, 0, 0.3, 0.8 | fine around upright |
| $v_x$ | unchanged (uniform) | |

**Update rule.** Q-learning [3, 1] uses the off-policy temporal-difference update on
$\hat s = \phi(s)$:

$$
Q(\hat s_t,a_t) \leftarrow Q(\hat s_t,a_t) + \alpha_t \big[\, y_t - Q(\hat s_t,a_t) \,\big],
\qquad
y_t =
\begin{cases}
r_{t+1} & \text{if } s_{t+1} \text{ is terminal},\\
r_{t+1} + \gamma \max_{a'} Q(\hat s_{t+1},a') & \text{otherwise.}
\end{cases}
$$

The learning rate decreases with the visit count $N(\hat s,a)$ of the updated pair:

$$
\alpha_t = \max\left(0.01,\ \frac{10}{10 + N(\hat s_t, a_t)}\right),
$$

so early estimates move quickly and well-visited ones average over many noisy samples ($N$ is
incremented before $\alpha$ is computed). Episodes cut by the time limit are bootstrapped like
non-terminal steps, since the lander has not reached a terminal state. Q-values start at 0 and
ties between equal Q-values are broken at random.

**Training loop** (our implementation):

```
initialise Q(ŝ,a) = 0 and visit counts N(ŝ,a) = 0
for episode k = 1 … 20,000:
    set ε_k (Section 4); observe the initial state s
    while the episode has not ended (termination or time limit):
        ŝ = φ(s); choose a ε_k-greedily from Q(ŝ,·), ties broken at random
        take a, observe r (+ shaping term F, if used) and s'
        N(ŝ,a) += 1; compute α_t
        update Q(ŝ,a) with the rule above; s = s'
```

### Method B: Deep Q-Network (DQN)

DQN [5] replaces the table by a neural network $Q_\theta(s,\cdot)$ that maps the raw 8-dimensional
state to the four action values: an MLP $8 \to 256 \to 256 \to 4$ with ReLU units (69,124
weights). It minimises the Huber loss $\ell_H$ (threshold 1) between $Q_\theta(s,a)$ and a
target computed with a separate, periodically copied **target network** $\theta^-$, on
mini-batches $\mathcal{B}$ drawn uniformly from a **replay buffer** $\mathcal{D}$ of past
transitions [7]:

$$
L(\theta) = \frac{1}{\lvert\mathcal{B}\rvert} \sum_{(s,a,r,s',d) \in \mathcal{B}}
\ell_H\Big( Q_\theta(s,a) - \big[\, r + \gamma\,(1-d) \max_{a'} Q_{\theta^-}(s',a') \,\big] \Big),
$$

where $d = 1$ only for true termination (not for the time limit). Parameters are updated with
Adam [10] and gradient-norm clipping at 10, and $\theta^- \leftarrow \theta$ every 250
environment steps. In the Double DQN variant [6] (experiment D3) the target uses
$Q_{\theta^-}(s', \arg\max_{a'} Q_\theta(s',a'))$ to reduce over-estimation.

**Training loop** (our implementation):

```
initialise Q_θ randomly, θ⁻ = θ, empty replay buffer D (capacity 50,000)
for environment step k = 1 … 200,000:
    choose a ε_k-greedily from Q_θ(s,·); take it, observe r (+ F, if used), s', termination d
    store (s, a, r, s', d) in D; s = s' (reset if the episode ended)
    if k ≥ 1000 and k mod 4 == 0:
        do 4 Adam steps on L(θ), each on a mini-batch of 128 from D
    if k mod 250 == 0:  θ⁻ = θ
```

**Why the two methods differ.** The table learns every bin separately and cannot tell states
inside one bin apart. The network sees the exact state and generalises between nearby states,
at the cost of instability, which replay (decorrelating samples) and the target network (a
fixed regression target between copies) are meant to control.

### Baselines

- **Random agent:** chooses actions uniformly.
- **Hand-written controller:** the PID-like `heuristic` that ships with Gymnasium [8] in
  `lunar_lander.py`; it targets a hover angle and height from the current state and needs no
  learning. We use it as an upper reference.

### Hyperparameters of the final agents

Values in brackets: DQN baseline where different.

| Hyperparameter | Method A: tabular Q-learning | Method B: DQN |
|---|---|---|
| State representation | $\phi$: 248,832 bins | raw 8-d state |
| Function | table, $Q_0 = 0$ | MLP $8 \to 256 \to 256 \to 4$ |
| Learning rate | $\max(0.01,\ 10/(10+N))$ | Adam, $10^{-4}$ [$6.3 \cdot 10^{-4}$] |
| Discount factor $\gamma$ | 0.99 | 0.99 |
| Exploration | $\varepsilon$: $1 \to 0.05$, $\times 0.9995$ per episode | $\varepsilon$: $1 \to 0.1$ linearly over 24k steps |
| Replay buffer / batch | – | 50,000 / 128, start after 1,000 steps |
| Updates | every step | 4 gradient steps every 4 steps |
| Target network | – | copied every 250 steps |
| Training shaping | $\Phi_{\text{far}}$ | $\Phi_{\text{fast}}$ [none] |
| Training budget | 20,000 episodes (8.4M–11.3M steps) | 200,000 steps (385–641 episodes) |
| Seeds | 5 (ablations), 10 (final) | 5 (ablations), 10 (final) |

Tabular values follow the course (decreasing learning rate) and were checked with ablations
($\gamma$, constant $\alpha$, slower exploration decay). DQN starting values (network size,
learning rate, batch and buffer size, target-update interval, exploration schedule, update
frequency) are the tuned LunarLander settings of RL Baselines3 Zoo [9]; we then varied the
learning rate, target-update interval, exploration length and $\gamma$ one at a time (5 seeds
each) and changed only the learning rate.

---

## 3. Reward and penalty design

All reported returns and success rates use the **original** environment reward. For training,
some agents add a potential-based shaping term [4]:

$$
R'(s,a,s') = R(s,a,s') + \underbrace{\gamma\,\Phi(s') - \Phi(s)}_{F(s,s')},
\qquad \Phi(s_{\text{terminal}}) = 0 .
$$

Potential-based shaping provably leaves the optimal policy unchanged: it only changes how
quickly and in which direction learning proceeds, so it cannot teach the agent to exploit the
shaping itself. We designed two potentials, **each from a failure we observed in the agents**:

$$
\Phi_{\text{far}}(s) = -100 \cdot \lvert x\rvert \cdot (1 - \bar y),
\qquad
\Phi_{\text{fast}}(s) = -100 \cdot \sqrt{v_x^2 + v_y^2} \cdot (1 - \bar y),
\qquad
\bar y = \min(\max(y,0),1).
$$

| Change | What it does | Why we added it | Effect |
|---|---|---|---|
| $\Phi_{\text{far}}$ (final tabular agent, A9) | costly to come low while far from the pad | the tabular agent often descended next to the pad and rarely recovered from there | pad landings 29% → 48%, crashes 15% → 6% (10 seeds) |
| $\Phi_{\text{fast}}$ (final DQN, D6/H1) | costly to be fast close to the ground | DQN's crashes were touchdowns that were too fast ([Section 9](#9-discussion-limitations-and-next-steps)) | crashes 18% → 4.6% (5 seeds), fastest learning |
| $\Phi_{\text{fast}}$ at half weight (D6b) | same, $\times 0.5$ | check whether the strength matters | about half the effect |
| $\Phi_{\text{far}}$ reused on DQN (D5) | tabular shaping on DQN | check whether a fix transfers between methods | traded crashes for hovering (timeouts 13% → 34%) |
| Flat step penalty $R' = R - 0.05$ (A5) | penalise every step | push the agent to finish instead of hovering | no effect: $-0.05$ is small next to the main engine's cost of $0.3$ |

Both potentials are zero high above the ground ($y \ge 1$), where the factor $1-\bar y$ vanishes,
so they only act during the final approach. The same shaping did not transfer between the two
methods, because the two methods fail in different ways.

---

## 4. Exploration

Both methods use $\varepsilon$-greedy action selection: with probability $\varepsilon$ a
uniformly random action, otherwise $\arg\max_a Q(s,a)$. The tabular agent decays $\varepsilon$
per **episode** $k$ (exponentially), the DQN agent per **environment step** $k$ (linearly):

$$
\varepsilon^{\text{tab}}_k = \max\left(0.05,\ 0.9995^{\,k}\right),
\qquad
\varepsilon^{\text{DQN}}_k = \max\left(0.1,\ 1 - \frac{0.9\,k}{24000}\right).
$$

| | Start | Floor | Floor reached after | Share of training at the floor |
|---|---|---|---|---|
| Tabular | 1.0 | 0.05 | about 6,000 of 20,000 episodes | ~70% |
| DQN | 1.0 | 0.1 | 24,000 of 200,000 steps | 88% |

So both agents start fully random, explore heavily while their estimates are poor, and then
mostly exploit while still taking a random action 5–10% of the time. Evaluation is always
greedy ($\varepsilon = 0$).

What we tried:

- **Slower decay for the tabular agent** (A2, $0.9998$ per episode, floor after ~15,000
  episodes): no improvement (return 7.8 vs. 25.8, within noise). The tabular agent's limit is
  its state representation, not too little exploration.
- **Longer exploration for DQN** (H4, decay over 60k steps instead of 24k): pad landings fell
  from 72% to 47% compared with its parent D6, and one seed diverged (return 139.7 ± 119.9).
- A side observation: for the tabular baseline, a little action noise at evaluation
  ($\varepsilon = 0.05$) adds about 10 return, because with coarse states a deterministic policy
  can get stuck repeating an action.

---

## 5. Experiments and comparisons

### Protocol

- **Seeds.** Every experiment is repeated with 5 seeds (0–4); the main comparison uses 10 seeds
  (0–9). A seed fixes the network initialisation, the exploration and the training episodes.
- **Evaluation.** After training, the greedy policy is run on **the same 100 start states for
  every agent and seed** (environment seeds 10,000–10,099, never used in training) with the
  original reward. Each seed gives one value per metric; we report mean ± standard deviation
  over seeds, and compare methods with Welch's $t$-test on the per-seed values.
- **Metrics.** *Return*: mean undiscounted original return of the 100 evaluation episodes.
  *Success*: share of episodes with return $\ge 200$. *On pad / crash / timeout*: share of
  episodes that end that way. *Learning speed*: environment steps until the 100-episode moving
  average of the training return first reaches 100. We count environment steps, not episodes,
  because a tabular run has 20,000 episodes and a DQN run about 500.
- **Compute.** All runs used the CPU of one laptop (MacBook Pro, Apple Silicon) with Python 3.14,
  NumPy 2.5 and PyTorch 2.15, one process per seed. A 5-seed tabular experiment takes about
  6 minutes in parallel; one DQN seed about 2 minutes.

### All experiments in one ranking

This is the ranking from our [project website](https://demirbaydemir.github.io/CMP4501-LunarLander/#leaderboard),
where it is interactive (other metrics, filters, click a bar to open the experiment).
Each bar is one experiment, evaluated the same way; **solid bars are 10-seed runs, hatched bars
5-seed ablations.**

<p align="center">
  <img src="assets/leaderboard.png" width="900" alt="Ranking of all experiments by pad landings">
</p>

### Learning curves

<p align="center">
  <img src="assets/curves.png" width="900" alt="Learning curves">
  <br><em>Training return (original reward, while exploring), 100-episode moving average, mean ± std over 10 seeds (shaded),
  against environment steps on a log scale. Horizontal lines: greedy return of the two reference agents and the "solved" level of 200.</em>
</p>

DQN reaches a training average of 100 after about 100k environment steps, against 2.0M for the
final tabular agent, and crosses the solved level inside its 200k-step budget, which no tabular
configuration does on average.

**Learning curves, one panel per method** (as on the website). The same training curves against
training episodes. Each panel has its own x axis; the y axis is the same in both panels.

<p align="center">
  <img src="assets/curves_by_method.png" width="900" alt="Learning curves, one panel per method">
  <br><em>Training return (original reward, while exploring), 100-episode moving average, mean ± std over 10 seeds (shaded).
  Dashed: greedy evaluation return of the agents that do not learn. A tabular run lasts 20,000 episodes, a DQN run about 400.</em>
</p>

The tuned bins (A8) are what separates the tabular agent from its baseline, which levels off at
a training return of about 60; the shaping of A9 changes the curve little but changes how the
greedy policy lands (Section 6). Both DQN runs climb steadily; the final DQN keeps improving
until the end of its budget, while the baseline levels off near 130 with a much wider spread
between seeds.

### Effect of each design choice (ablations)

Each experiment changes **one thing** relative to its parent and is run with 5 seeds.

<p align="center">
  <img src="assets/ablations.png" width="900" alt="Effect of each design choice">
  <br><em>Dots: greedy return of each seed; black bar: mean; hollow diamond: mean of the parent experiment, so the distance from
  diamond to bar is the effect of the change. Arrows: seeds below the axis (diverged runs, as low as −3,076 for γ = 0.999).</em>
</p>

Mean ± std over 5 seeds (greedy evaluation). Parent in brackets. *Steps*: environment steps
until the training moving average reaches 100 (k = thousand, M = million), with the number of
seeds that did when not all.

**Tabular Q-learning**

| Experiment | Change | Return | On pad (%) | Crash (%) | Steps |
|---|---|---|---|---|---|
| Q0 | baseline, uniform bins | 25.8 ± 23.1 | 13.6 ± 4.9 | 45.4 ± 5.2 | 4.1M (4/5) |
| A1 | pad-aligned $x$ bins [Q0] | 7.7 ± 19.8 | 15.4 ± 5.3 | 51.4 ± 6.2 | 5.6M (4/5) |
| A2 | slower $\varepsilon$ decay, 0.9998 [Q0] | 7.8 ± 38.1 | 12.8 ± 3.3 | 51.8 ± 4.3 | 4.3M (4/5) |
| A3 | finer $y$, $v_y$ bins near ground [Q0] | 36.5 ± 22.6 | 12.4 ± 2.0 | 51.0 ± 14.5 | 2.8M |
| A4 | finer $\theta$, $\omega$ bins around upright [Q0] | 86.8 ± 27.8 | 28.6 ± 6.1 | 14.4 ± 3.2 | 1.9M |
| A5 | step penalty −0.05 [Q0] | 26.2 ± 23.8 | 13.6 ± 1.6 | 46.0 ± 6.2 | 6.6M (4/5) |
| A6a | $\gamma = 0.999$ [Q0] | 42.0 ± 31.1 | 17.6 ± 6.7 | 32.8 ± 11.3 | 5.3M |
| A6b | $\gamma = 0.95$ [Q0] | −29.6 ± 11.0 | 5.8 ± 1.6 | 51.0 ± 3.4 | never |
| A6c | constant $\alpha = 0.1$ [Q0] | 6.9 ± 21.1 | 13.0 ± 3.4 | 51.2 ± 8.4 | 5.6M (1/5) |
| A7 | A3 + A4 [A4] | 119.7 ± 13.7 | 30.2 ± 9.2 | 14.8 ± 3.7 | 1.8M |
| A8 | A7 + pad-aligned $x$ bins [A7] | 127.3 ± 17.7 | 34.6 ± 7.7 | 13.2 ± 2.0 | 1.8M |
| **A9** | A8 + shaping $\Phi_{\text{far}}$ [A8] | **141.3 ± 30.1** | **45.4 ± 9.8** | 6.4 ± 3.3 | 2.1M |
| A10 | A9 + finer $v_x$ bins [A9] | 100.6 ± 14.5 | 39.4 ± 8.9 | 11.2 ± 4.1 | 3.7M |

**DQN**

| Experiment | Change | Return | On pad (%) | Crash (%) | Steps |
|---|---|---|---|---|---|
| D0 | baseline | 203.6 ± 20.3 | 66.6 ± 12.5 | 18.0 ± 4.3 | 109k |
| D1 | no target network [D0] | −232.7 ± 404.8 | 37.6 ± 46.1 | 60.2 ± 48.7 | 67k (4/5) |
| D2 | no experience replay [D0] | −30.7 ± 70.6 | 9.0 ± 7.6 | 71.2 ± 22.0 | never |
| D3 | Double DQN [D0] | 215.6 ± 51.5 | 61.0 ± 32.8 | 5.8 ± 5.9 | 96k (4/5) |
| D4 | smaller network, 64 × 64 [D0] | 167.9 ± 64.1 | 50.8 ± 28.7 | 20.0 ± 19.4 | 117k (4/5) |
| D5 | shaping $\Phi_{\text{far}}$ of Method A [D0] | 181.4 ± 63.4 | 50.8 ± 30.4 | 6.0 ± 4.9 | 91k |
| D6 | shaping $\Phi_{\text{fast}}$ [D0] | 126.3 ± 225.6 | 72.2 ± 36.3 | 4.6 ± 2.6 | 56k |
| D6b | $\Phi_{\text{fast}}$, half weight [D6] | 207.0 ± 60.1 | 63.6 ± 34.0 | 16.2 ± 16.4 | 71k |
| **H1** | learning rate $10^{-4}$ [D6] | **231.7 ± 26.2** | **76.2 ± 15.9** | 4.8 ± 4.6 | 107k |
| H2 | learning rate $3 \cdot 10^{-4}$ [D6] | 208.8 ± 58.7 | 75.6 ± 22.8 | 13.6 ± 17.5 | 78k |
| H3 | target copy every 1000 steps [D6] | 184.7 ± 47.8 | 50.8 ± 25.8 | 13.8 ± 9.4 | 77k |
| H4 | $\varepsilon$ decay over 60k steps [D6] | 139.7 ± 119.9 | 47.2 ± 29.4 | 7.4 ± 5.5 | 83k (4/5) |
| H5 | $\gamma = 0.999$ [D6] | −1540.5 ± 824.5 | 0.0 | 0.0 | 54k (1/5) |

### What we learned from the ablations

**Where the bin edges are matters more than how many.** With uniform bins the agent visits only
6.9% of the states. The largest single effect is finer angle bins around upright (A4: crashes
45% → 14%, return 26 → 87): the baseline bins are 14° wide, so "upright" and "clearly tilted"
were one state, while crashes come down tilted. Finer bins near the ground (A3) helped little
alone but added to A4 (A7, return 120).

**Choices interact.** Pad-aligned $x$ bins alone (A1) made things worse, since the agent aimed
for the pad without controlling its tilt, but helped on top of A7 (A8). Testing every change
only against the baseline would have rejected it.

**Finer is not always better.** Finer $v_x$ bins (A10) lowered the return in every seed
(141 → 101): coverage rose from 11.6% to 16.3% of the states, so each state was visited less
often and learning slowed. Resolution pays off only where the lander spends time and decisions
matter.

**Tabular hyperparameters.** The visit-count learning rate beats a constant $\alpha = 0.1$
(A6c: return 7 vs. 26); $\gamma = 0.95$ (a horizon of about 20 steps) is clearly worse (A6b);
$\gamma = 0.999$ and slower exploration (A2) stayed within noise.

**DQN needs both of its stabilisers.** Without replay (D2) crashes rise to 71% and no seed
reaches a training average of 100. Without the target network (D1) three seeds diverge to a
straight dive (−563) after having reached 190–266, while two become the best agents of the
study (280, 97% pad landings): learning works but is unstable. Double DQN (D3) crashes less
(6% vs. 18%) but two seeds hover. A 64 × 64 network (D4, about 5k weights, 200 times fewer
numbers than the Q-table) lands well in some seeds, less reliably.

**DQN reward and hyperparameters.** $\Phi_{\text{fast}}$ (D6), designed from DQN's own failures,
cut crashes to 4.6%, gave 85–96% pad landings in four seeds and learned fastest (56k steps), but
one seed diverged (−324). A six times smaller learning rate (H1) removed the divergence and gave
the best 5-seed result, which became the final DQN. Slower target copies (H3) and longer
exploration (H4) were worse, and $\gamma = 0.999$ (H5) diverged in every seed.

A recurring side effect is that **fewer crashes come with more timeouts** (A4, D5, H3, H4):
hovering avoids the −100 penalty at the cost of fuel only.

---

## 6. Results

Final greedy evaluation on the 100 fixed start states, mean ± std over **10 seeds**.
*Steps to learn*: environment steps until the 100-episode moving average of the training return
reaches 100 (seeds that reached it).

| Agent | Return | Success (%) | On pad (%) | Crash (%) | Steps to learn |
|---|---|---|---|---|---|
| Random agent | −190.8 ± 4.7 | 0.0 | 0.0 | 89.4 ± 2.1 | – |
| Tabular, uniform bins (baseline, Q0) | 29.1 ± 29.3 | 19.6 ± 7.5 | 17.3 ± 7.6 | 42.4 ± 8.0 | 4.9M (9/10) |
| Tabular, tuned bins (A8) | 120.5 ± 22.9 | 30.1 ± 5.6 | 29.2 ± 8.4 | 14.7 ± 3.7 | 1.9M |
| **Tabular final** (+ $\Phi_{\text{far}}$, A9) | **147.5 ± 25.1** | 37.8 ± 9.9 | 48.1 ± 8.0 | 6.1 ± 2.6 | 2.0M |
| DQN baseline (DQN-0) | 211.6 ± 30.0 | 66.9 ± 23.8 | 66.0 ± 24.1 | 12.5 ± 8.3 | 100k |
| **DQN final** (+ $\Phi_{\text{fast}}$, lr $10^{-4}$, DQN-H1) | **229.2 ± 26.7** | **79.4 ± 12.6** | **76.7 ± 17.1** | 6.5 ± 9.1 | 101k |
| Hand-written controller | 256.6 | 95.0 | 85.0 | 1.0 | – |

<p align="center">
  <img src="assets/outcomes.png" width="850" alt="How evaluation episodes end">
  <br><em>How the 100 evaluation episodes end, mean over 10 seeds (numbers in %; labels below 7% omitted).</em>
</p>

**Tabular Q-learning.** With uniform bins the agent learns to avoid the worst crashes but
plateaus at a training return of about 60, and its greedy policy crashes in 42% of the
evaluation episodes. Tuning the bin edges alone raises the return to 120.5 and cuts crashes to
15% (Welch: return $p = 10^{-6}$, crashes $p = 4 \cdot 10^{-7}$). The shaping term
$\Phi_{\text{far}}$ adds a further significant gain: pad landings 29% → 48% ($p = 10^{-4}$),
crashes 15% → 6% ($p = 3 \cdot 10^{-5}$) and return 121 → 148 ($p = 0.03$). The final tabular
agent closes 75% of the return gap between the random agent and the hand-written controller,
but still lands next to the pad in 27.5% of the episodes and hovers until the time limit in
15.7%.

**DQN.** The DQN baseline, with no state design at all, already beats the final tabular agent
(211.6 vs. 147.5, $p = 10^{-4}$) and almost never lands off the pad (1.7% vs. 27.5%). The final
DQN improves every metric of the baseline (success 67% → 79%, pad landings 66% → 77%, crashes
12.5% → 6.5%) and learns more reliably: 9 of 10 seeds reach a training average of 200, against
3 of 10 (Fisher's exact test, $p = 0.02$). With 10 seeds, however, the differences in the final
evaluation are within DQN's large seed-to-seed spread (return $p = 0.20$, success $p = 0.19$).

**Final DQN vs. final tabular agent.** DQN is clearly better on return ($p = 3 \cdot 10^{-6}$),
success ($p = 5 \cdot 10^{-7}$) and pad landings ($p = 6 \cdot 10^{-4}$), learns from about
20× less experience, while both crash about equally rarely (6.5% vs. 6.1%). Its remaining
failures: it hovers until the time limit in 9.6% of the episodes and lands off the pad in 7.1%.

---

## 7. Videos

The same start state (evaluation episode 2) at three stages of training, played greedily.
Early and middle are the checkpoints saved at 10% and 50% of training; final is the trained
agent. Training seed 8 for DQN and seed 2 for the tabular agent.

**DQN (final configuration, DQN-H1)**

<table>
  <tr>
    <th>Early (10%, episode 143)</th>
    <th>Middle (50%, episode 247)</th>
    <th>Final (episode 483)</th>
  </tr>
  <tr>
    <td><img src="assets/dqn_early.gif" width="280" alt="DQN early"></td>
    <td><img src="assets/dqn_middle.gif" width="280" alt="DQN middle"></td>
    <td><img src="assets/dqn_final.gif" width="280" alt="DQN final"></td>
  </tr>
  <tr>
    <td>Has not learned to stop yet: drifts sideways and leaves the screen (return −82).</td>
    <td>Lands softly, but next to the pad (return 216).</td>
    <td>Lands on the pad in 280 steps (return 271).</td>
  </tr>
</table>

**Tabular Q-learning (final configuration, A9)**

<table>
  <tr>
    <th>Early (10%, episode 2,000)</th>
    <th>Middle (50%, episode 10,000) · 3× speed</th>
    <th>Final (episode 20,000) · 2× speed</th>
  </tr>
  <tr>
    <td><img src="assets/q_early.gif" width="280" alt="Tabular early"></td>
    <td><img src="assets/q_middle.gif" width="280" alt="Tabular middle"></td>
    <td><img src="assets/q_final.gif" width="280" alt="Tabular final"></td>
  </tr>
  <tr>
    <td>Comes down too hard and crashes (return 49).</td>
    <td>Avoids the crash by hovering until the 1000-step time limit (return 48).</td>
    <td>Lands on the pad, slowly, after 608 steps (return 221).</td>
  </tr>
</table>

The middle tabular clip shows the "fewer crashes, more timeouts" effect from Section 5: hovering
is a safe way to avoid the −100 crash penalty. The tabular agent breaks ties at random, so its
episodes can differ slightly from run to run. The
[project website](https://demirbaydemir.github.io/CMP4501-LunarLander/) has videos of every
agent, and `scripts/watch.py` plays any agent live ([Section 8](#8-how-to-run)).

---

## 8. How to run

The repository contains every trained agent in this report (`results/<run>/seed_<k>/final_agent.npz`),
so all results can be checked **without training**.

### Install

Python 3.10 or newer.

```bash
git clone https://github.com/demirbaydemir/CMP4501-LunarLander.git
cd CMP4501-LunarLander
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `box2d` fails to build, install SWIG first (`brew install swig` on macOS,
`sudo apt install swig` on Ubuntu) and run `pip install` again.

### Evaluate the trained agents (no training)

Re-runs the trained agents on the same 100 evaluation episodes we used (fixed start states,
greedy policy, original reward) and prints the result next to the numbers in this report and on
the website:

```bash
python scripts/verify_models.py --headline     # main comparison (Section 6), ~1-2 min
python scripts/verify_models.py                # every model on the website, ~5-15 min
python scripts/verify_models.py DQN-H1 A9      # selected models, by their id
python scripts/verify_models.py --five-seed    # also the 5-seed ablation runs (Section 5)
```

The table is also saved to `results/verification.md`. Expect small differences: the Box2D
physics differ slightly between operating systems (our runs were made on macOS, Apple Silicon),
and the tabular agent breaks ties between equal Q-values at random in states it never visited.
For example, on Linux the final DQN gives 228.6 ± 27.2 against 229.2 ± 26.7 above.

Model ids (as on the website):

| id | model |
|---|---|
| `DQN-H1` | **final DQN** (our best agent) |
| `DQN-0` | DQN baseline |
| `A9` | **final tabular Q-learning** (tuned bins + reward shaping) |
| `A8` | tabular Q-learning, tuned bins |
| `Q0` | tabular Q-learning, uniform bins (baseline) |
| `R`, `H` | random agent, Gymnasium's hand-written controller |
| `A1`–`A10`, `DQN-D1`–`DQN-D6b`, `DQN-H2`–`DQN-H5` | design-choice experiments (Section 5) |

`python scripts/watch.py --list` prints all of them with a short description.

### Watch an agent land

Opens a window and plays the agent live:

```bash
python scripts/watch.py                    # our best agent (final DQN), 10 episodes
python scripts/watch.py A9                 # final tabular agent
python scripts/watch.py Q0 --episodes 5    # tabular baseline
python scripts/watch.py DQN-H1 --seed 3    # another training seed
python scripts/watch.py --random-starts    # new start states instead of the evaluation ones
```

By default it shows the training seed whose score is closest to the average over seeds, on the
evaluation start states, so what you see matches the reported numbers. To save videos instead:

```bash
python scripts/record_videos.py results/dqn_final_10s/seed_8 --episodes 10   # written to videos/
```

### Train from scratch (optional)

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

### Figures and website

```bash
python scripts/make_report_figures.py      # assets/*.png (the figures in this README) from the website data
python scripts/touchdown_analysis.py results/q_shaped_10s results/dqn_10s results/dqn_final_10s
cd website && npm install && npm run dev   # website on http://localhost:5173 (needs Node.js 22)
```

The website data (`website/public/data/leaderboard.json`) is built from `results/` and
`experiments.yaml` by `scripts/build_leaderboard.py`; that script also needs the training logs
(`train.csv`), which are not in the repository.

### Repository layout

```
assets/             figures and clips used in this README
configs/            experiment configurations (one YAML per experiment)
lunar_rl/           environment wrapper and reward shaping, discretizer, schedules, trainer
lunar_rl/agents/    random, heuristic, tabular Q-learning, DQN
scripts/            verify, watch, train, record videos, figures, website data
results/<run>/      per-seed configs, evaluations and trained agents (final_agent.npz)
website/            project website (React + Vite), published with GitHub Pages
experiments.yaml    every experiment shown on the website, with its results folder
EXPERIMENTS.md      lab notebook: every experiment, command and result
FINDINGS.md         the conclusions drawn from the experiments
```

---

## 9. Discussion, limitations and next steps

### Why DQN performs better

Both methods use the same Q-learning target, so the difference lies in the representation. The
tabular agent's value estimates are only as good as the bins: within a bin it cannot tell
whether it is above the pad edge or just outside, which explains its 27.5% off-pad landings,
and every bin is learned separately, which explains its sample cost (millions of steps to visit
enough states often enough). The network sees the exact state and shares what it learns between
similar states, so it aligns with the pad and learns from about 20× less experience. The price
is instability: without replay and a target network the same learning rule fails (D1, D2), and
even the final DQN has a large seed-to-seed spread (std 26.7, worst seed 178).

### Failure analysis: how the agents touch down

<p align="center">
  <img src="assets/touchdown.png" width="900" alt="State one step before the first ground contact">
  <br><em>State one step before the first ground contact, one point per evaluation episode (10 seeds × 100 start states;
  timeouts and out-of-bounds episodes not shown; values beyond the axes drawn on the edge). Large points: mean of crashes and of landings.
  Vertical speed is in the environment's normalised units.</em>
</p>

The two methods crash differently:

| Agent | Crashes: vertical speed / tilt | Landings: vertical speed / tilt |
|---|---|---|
| Tabular baseline (Q0) | −0.68 / 23° | – |
| Tabular final (A9) | −0.28 / 13° | −0.11 / 3° |
| DQN baseline | −0.54 / 9° | −0.21 / 4° |
| DQN final | −0.46 / – | – |

The final tabular agent's crashes are not especially fast but **tilted**, the signature of a
coarse angle representation; in its baseline, before the angle bins were refined, crashes came
down at −0.68 and 23°. DQN's crashes are nearly upright but **more than twice as fast** as its
landings, mostly over the pad: near-perfect approaches that touch down slightly too hard. This
observation is what $\Phi_{\text{fast}}$ was designed from, and the final DQN's crashes are
slower (−0.46) and half as frequent. The tabular agent drifts sideways and over-corrects, then
lands next to the pad or hovers until the time limit (15.7%); the final DQN also hovers sometimes
(9.6%), and one of its seeds crashes in 31% of the episodes.

### Limitations

- Five seeds were often too few to separate effects of 10–20 return points, and some 5-seed means
  are dominated by a single diverged seed (D1, D6, H4). For this reason the main comparison uses
  10 seeds and reports $p$-values; the difference between DQN baseline and final DQN in the final
  evaluation is not significant.
- The design choices were made sequentially from observations, on the same seeds 0–4 that the
  ablations report. The 10-seed results include five seeds (5–9) not used to make any choice.
- DQN hyperparameters were not searched systematically beyond five one-at-a-time variations, and
  each method was trained with one fixed budget.
- All results are for the default environment without wind. Box2D results differ slightly across
  platforms, so all reported runs were made on the same machine.

### What we would try next

- Prioritised replay or a soft target update to reduce DQN's seed sensitivity.
- Checkpoint selection by greedy evaluation instead of using the last network.
- Combining $\Phi_{\text{fast}}$ with a small incentive to finish the episode, to reduce hovering.
- For the tabular method, tile coding or adaptive (visit-driven) bin splitting.

### Conclusion

For the tabular agent the state representation was the bottleneck: placing the same number of
bins where decisions are made raised the greedy return from 29.1 to 120.5, and a potential-based
shaping term designed from the agent's behaviour raised it to 147.5 ± 25.1 with 48% pad landings.
DQN removes the representation problem: its baseline reaches 211.6 with almost no off-pad
landings, and after a failure analysis showed that its crashes are touchdowns that are too fast,
a slow-touchdown shaping term and a smaller learning rate gave 229.2 ± 26.7, 79% solved episodes
and 77% pad landings, from about 20× less experience than the tabular agent. The common lesson
of both methods is that the most effective changes came from looking at how the agent fails, and
that the same fix does not transfer between methods that fail for different reasons.

---

## References

1. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
2. S. Russell and P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2021.
3. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3–4):279–292, 1992.
4. A. Y. Ng, D. Harada and S. J. Russell. Policy invariance under reward transformations: theory and application to reward shaping. In *ICML*, pp. 278–287, 1999.
5. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 518(7540):529–533, 2015.
6. H. van Hasselt, A. Guez and D. Silver. Deep reinforcement learning with double Q-learning. In *AAAI*, vol. 30, pp. 2094–2100, 2016.
7. L.-J. Lin. Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8(3–4):293–321, 1992.
8. M. Towers et al. Gymnasium: a standard interface for reinforcement learning environments. In *NeurIPS 2025 Datasets and Benchmarks Track*, 2025. arXiv:2407.17032.
9. A. Raffin. RL Baselines3 Zoo: a training framework for Stable Baselines3 reinforcement learning agents. <https://github.com/DLR-RM/rl-baselines3-zoo>, 2020.
10. D. P. Kingma and J. Ba. Adam: a method for stochastic optimization. In *ICLR*, 2015.

## Team contributions

| Member | Contribution |
|---|---|
| Demir Baydemir | **Design:** chose the environment and the two methods with the team; planned the DQN experiments (components, shaping $\Phi_{\text{fast}}$, learning rate). **Implementation:** DQN agent, training and experiment runner, model export and verification scripts, project website and repository. **Analysis and interpretation:** analysis of the results of both methods, DQN ablations and the slow-touchdown idea from watching the agents. **Report:** Methods (DQN), Exploration, How to run. |
| Efe Can Samsa | **Design:** planned the tabular experiments (bin placement, shaping $\Phi_{\text{far}}$, $\gamma$, learning rate, exploration) and the evaluation protocol (fixed 100 start states, 5/10 seeds, metrics, outcome categories). **Implementation:** state discretization, tabular Q-learning agent, reward shaping wrapper, evaluation and statistics (Welch's t-test, Fisher's exact test), figures and videos; ran the tabular ablations and the 10-seed final comparison. **Interpretation:** tabular ablations, the touchdown (failure) analysis, the final comparison of the two methods, limitations and next steps. **Report:** Environment, Methods (tabular), Reward design, Experiments, Results, Discussion. |
| Mehmet Pektaş | **Design:** planned the tabular experiments (bin placement, shaping $\Phi_{\text{far}}$, $\gamma$, learning rate, exploration) and the evaluation protocol (fixed 100 start states, 5/10 seeds, metrics, outcome categories). **Implementation:** state discretization, tabular Q-learning agent, reward shaping wrapper, evaluation and statistics (Welch's t-test, Fisher's exact test), figures and videos; ran the tabular ablations and the 10-seed final comparison. **Interpretation:** tabular ablations, the touchdown (failure) analysis, the final comparison of the two methods, limitations and next steps. **Report:** Environment, Methods (tabular), Reward design, Experiments, Results, Discussion. |

## AI use declaration

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic) |
| **Purpose of use** | We received support from Claude in implementing the methods, building the project website and preparing the report. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Demir Baydemir, Efe Can Samsa, Mehmet Pektaş |
