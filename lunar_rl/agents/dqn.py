"""Deep Q-Network (DQN): Q-learning with a neural network instead of a table.

Q(s, a; theta) is a small fully connected network that takes the raw 8-dimensional
observation (no discretization) and outputs one value per action.

Loss on a minibatch of stored transitions (s, a, r, s', done) from the replay buffer:

    target  = r                                            if s' is terminal
            = r + gamma * max_a' Q(s', a'; theta_target)   otherwise (also when truncated)
    loss    = Huber(Q(s, a; theta) - target)

Double DQN (optional) picks a' with the online network and evaluates it with the target
network:  target = r + gamma * Q(s', argmax_a' Q(s', a'; theta); theta_target).

The two ingredients that make Q-learning work with a neural network (Mnih et al., 2015):
  * experience replay: learn from random minibatches of past transitions, which breaks the
    correlation between consecutive steps;
  * a target network theta_target, copied from theta every `target_update_interval` steps,
    which keeps the regression target from moving at every update.
Both can be switched off from the config for ablations.

Actions are epsilon-greedy; epsilon decays linearly per environment STEP (not per episode).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Agent

OBS_DIM = 8


def build_network(hidden: list[int], n_actions: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    size = OBS_DIM
    for h in hidden:
        layers += [nn.Linear(size, h), nn.ReLU()]
        size = h
    layers.append(nn.Linear(size, n_actions))
    return nn.Sequential(*layers)


class ReplayBuffer:
    """Fixed-size circular buffer of transitions, sampled uniformly."""

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = int(capacity)
        self.rng = rng
        self.obs = np.zeros((self.capacity, OBS_DIM), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, OBS_DIM), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.rewards[idx]), torch.from_numpy(self.next_obs[idx]),
                torch.from_numpy(self.dones[idx]))


class DQNAgent(Agent):
    def __init__(self, cfg: dict, n_actions: int, seed: int):
        super().__init__(cfg, n_actions, seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)  # several seeds run in parallel processes

        self.gamma = float(cfg.get("gamma", 0.99))
        self.batch_size = int(cfg.get("batch_size", 128))
        self.learning_starts = int(cfg.get("learning_starts", 1000))
        self.train_freq = int(cfg.get("train_freq", 4))
        self.gradient_steps = int(cfg.get("gradient_steps", 4))
        self.use_target = bool(cfg.get("target_network", True))
        self.target_update_interval = int(cfg.get("target_update_interval", 250))
        self.double = bool(cfg.get("double", False))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 10.0))
        hidden = list(cfg.get("hidden", [256, 256]))

        exp = cfg.get("exploration", {})
        self.eps_start = float(exp.get("eps_start", 1.0))
        self.eps_end = float(exp.get("eps_end", 0.1))
        self.eps_steps = int(exp.get("decay_steps", 12_000))  # linear decay over this many steps

        self.q = build_network(hidden, n_actions)
        self.q_target = build_network(hidden, n_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=float(cfg.get("lr", 6.3e-4)))
        self.buffer = ReplayBuffer(int(cfg.get("buffer_size", 50_000)), self.rng)

        self.steps = 0
        self.updates = 0
        self.episode = 0
        self.epsilon = self.eps_start
        self.last_loss = float("nan")

    # ----- acting -------------------------------------------------------------------------
    def _epsilon(self) -> float:
        frac = min(1.0, self.steps / max(1, self.eps_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    # ----- learning -----------------------------------------------------------------------
    def update(self, obs, action, reward, next_obs, terminated, truncated) -> None:
        # Truncation by the time limit is not a real end: keep bootstrapping (done = terminated).
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.steps += 1
        self.epsilon = self._epsilon()

        if self.steps >= self.learning_starts and self.steps % self.train_freq == 0:
            for _ in range(self.gradient_steps):
                self._train_step()

        if self.use_target and self.steps % self.target_update_interval == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def _train_step(self) -> None:
        if self.buffer.size < self.batch_size:
            return
        s, a, r, s2, done = self.buffer.sample(self.batch_size)
        target_net = self.q_target if self.use_target else self.q
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(dim=1, keepdim=True)
                next_q = target_net(s2).gather(1, a2).squeeze(1)
            else:
                next_q = target_net(s2).max(dim=1).values
            target = r + self.gamma * (1.0 - done) * next_q
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.updates += 1
        self.last_loss = float(loss.item())

    def end_episode(self) -> None:
        self.episode += 1

    def stats(self) -> dict:
        return {"epsilon": self.epsilon}

    # ----- saving (as .npz, like the tabular agent, so all scripts treat them the same) -----
    def save(self, path: Path) -> None:
        arrays = {f"q.{k}": v.cpu().numpy() for k, v in self.q.state_dict().items()}
        np.savez_compressed(path, **arrays, steps=self.steps, episode=self.episode,
                            epsilon=self.epsilon)

    def load(self, path: Path) -> None:
        data = np.load(path)
        state = {k[2:]: torch.from_numpy(data[k]) for k in data.files if k.startswith("q.")}
        self.q.load_state_dict(state)
        self.q_target.load_state_dict(state)
        self.steps, self.episode = int(data["steps"]), int(data["episode"])
        self.epsilon = float(data["epsilon"])
