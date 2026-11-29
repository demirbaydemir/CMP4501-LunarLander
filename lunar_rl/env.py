"""Environment creation, optional reward shaping, and episode outcome classification."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

# Episode outcomes used for failure analysis.
OUTCOMES = ["landed_on_pad", "landed_off_pad", "crash", "out_of_bounds", "timeout"]

# The landing pad spans roughly x in [-0.2, 0.2] in observation units.
PAD_HALF_WIDTH = 0.2


class RewardShaping(gym.Wrapper):
    """Adds optional extra reward terms on top of the environment reward.

    The original environment reward is always kept in ``info["env_reward"]`` so that
    every reported metric uses the unmodified reward, whatever shaping is used in training.

    Supported terms (all off by default):
      * ``step_penalty`` c:  r' = r - c every step (discourages hovering until timeout)
      * ``potential``: potential-based shaping F = gamma * Phi(s') - Phi(s) (Ng et al., 1999)
        with Phi(s) = -(w_dist * ||(x, y)|| + w_speed * ||(vx, vy)|| + w_angle * |angle|
                        + w_low_far * |x| * (1 - min(y, 1))
                        + w_low_fast * ||(vx, vy)|| * (1 - min(y, 1)))
        The low_far term is large when the lander is low AND far from the pad horizontally,
        so descending away from the pad is penalized and moving over the pad first is rewarded.
        The low_fast term is large when the lander is low AND moving fast, so arriving at the
        ground fast is penalized and slowing down before touchdown is rewarded.
        Phi of a terminal state is taken as 0.
    """

    def __init__(self, env: gym.Env, step_penalty: float = 0.0,
                 potential: dict | None = None, gamma: float = 0.99):
        super().__init__(env)
        self.step_penalty = float(step_penalty)
        self.weights = (potential or {}).get("weights") if potential else None
        self.gamma = gamma
        self._prev_phi = 0.0

    def _phi(self, obs: np.ndarray) -> float:
        w = self.weights
        return -(w.get("dist", 0.0) * float(np.hypot(obs[0], obs[1]))
                 + w.get("speed", 0.0) * float(np.hypot(obs[2], obs[3]))
                 + w.get("angle", 0.0) * abs(float(obs[4]))
                 + w.get("low_far", 0.0) * abs(float(obs[0])) * (1.0 - min(max(float(obs[1]), 0.0), 1.0))
                 + w.get("low_fast", 0.0) * float(np.hypot(obs[2], obs[3]))
                 * (1.0 - min(max(float(obs[1]), 0.0), 1.0)))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = self._phi(obs) if self.weights else 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["env_reward"] = float(reward)
        shaped = float(reward) - self.step_penalty
        if self.weights:
            phi = 0.0 if terminated else self._phi(obs)
            shaped += self.gamma * phi - self._prev_phi
            self._prev_phi = phi
        return obs, shaped, terminated, truncated, info


def make_env(cfg: dict, render_mode: str | None = None) -> gym.Env:
    """Create the environment described by the ``env`` and ``reward_shaping`` config sections."""
    env_cfg = cfg.get("env", {})
    env = gym.make(env_cfg.get("id", "LunarLander-v3"), render_mode=render_mode,
                   **(env_cfg.get("kwargs") or {}))
    shaping = cfg.get("reward_shaping") or {}
    gamma = cfg.get("agent", {}).get("gamma", 0.99)
    return RewardShaping(env, step_penalty=shaping.get("step_penalty", 0.0),
                         potential=shaping.get("potential"), gamma=gamma)


def classify_outcome(env: gym.Env, obs: np.ndarray, terminated: bool, truncated: bool) -> str:
    """Why did the episode end? Mirrors the termination logic of ``LunarLander.step``."""
    if not terminated:
        return "timeout"  # truncated by the TimeLimit wrapper
    lander = env.unwrapped
    # LunarLander.step gives +100 when the lander has come to rest, and this overrides the
    # -100 for game_over / out of bounds, so "at rest" is checked first.
    if not lander.lander.awake:
        return "landed_on_pad" if abs(float(obs[0])) <= PAD_HALF_WIDTH else "landed_off_pad"
    if abs(float(obs[0])) >= 1.0:
        return "out_of_bounds"
    return "crash"
