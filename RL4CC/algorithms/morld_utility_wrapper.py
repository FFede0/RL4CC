"""
Copyright 2026 Federica Filippini

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
from RL4CC.algorithms.morld_scalarization import scalarize

from gymnasium import spaces
import gymnasium as gym
import numpy as np


class AccruedReturnObservation(gym.Wrapper):
  """
  Appends to the observation of a multi-objective environment the
  discounted vector return accrued so far, `R_t = sum_{k<t} gamma^k r_k`,
  and the current discount `gamma^t` (the reward vector is unchanged)
  """
  def __init__(self, env: gym.Env, gamma: float):
    super().__init__(env)
    if not isinstance(env.observation_space, spaces.Box):
      raise ValueError(
        "The accrued return can be appended only to `Box` observations"
      )
    self.gamma = gamma
    self.reward_dim = env.unwrapped.reward_space.shape[0]
    low = np.asarray(env.observation_space.low, dtype = np.float32).flatten()
    high = np.asarray(env.observation_space.high, dtype = np.float32).flatten()
    self.observation_space = spaces.Box(
      low = np.concatenate([low, np.full(self.reward_dim, -np.inf), [0.0]]),
      high = np.concatenate([high, np.full(self.reward_dim, np.inf), [1.0]]),
      dtype = np.float32
    )
    self.accrued_return = np.zeros(self.reward_dim)
    self.discount = 1.0

  def _augment(self, obs) -> np.ndarray:
    return np.concatenate([
      np.asarray(obs, dtype = np.float32).flatten(),
      self.accrued_return.astype(np.float32),
      np.array([self.discount], dtype = np.float32)
    ])

  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    self.accrued_return = np.zeros(self.reward_dim)
    self.discount = 1.0
    return self._augment(obs), info

  def _accrue(self, reward: np.ndarray):
    """
    Adds the discounted reward to the accrued return and moves to the next
    discount; returns the accrued return before the update
    """
    previous = self.accrued_return
    self.accrued_return = previous + self.discount * np.asarray(
      reward, dtype = np.float64
    )
    self.discount *= self.gamma
    return previous

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    self._accrue(reward)
    return self._augment(obs), reward, terminated, truncated, info


class UtilityIncrementReward(AccruedReturnObservation):
  """
  Returns the scalar reward `(u(R_t + gamma^t r_t) - u(R_t)) / gamma^t`,
  where `u` is the scalarization (`ws` or `tch`) of the accrued discounted
  return: its discounted sum over an episode is `u(G) - u(0)`, so that a
  scalar learner with the same `gamma` maximizes the expected utility of
  the return (ESR). With `ws` the reward is `weights^T r_t`; the reward
  vector is stored in `info["vector_reward"]`
  """
  def __init__(
      self,
      env: gym.Env,
      weight: np.ndarray,
      scalarization_method: str = "tch",
      ref_point: np.ndarray = None,
      gamma: float = 0.99
    ):
    super().__init__(env, gamma)
    self.scalarization_method = scalarization_method
    self.set_weight(weight, ref_point)
    # validates the scalarization method and the reference point
    self._utility(self.accrued_return)

  def _utility(self, accrued_return: np.ndarray) -> float:
    return float(scalarize(
      self.scalarization_method, accrued_return, self.weight, self.ref_point
    ))

  def set_weight(self, weight: np.ndarray, ref_point: np.ndarray = None):
    """
    Updates the weights (and the reference point, if given) of the utility
    """
    self.weight = np.array(weight, dtype = np.float64)
    if ref_point is not None:
      self.ref_point = np.array(ref_point, dtype = np.float64)
    elif not hasattr(self, "ref_point"):
      self.ref_point = None

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    discount = self.discount
    previous = self._accrue(reward)
    if self.scalarization_method == "ws":
      # the increment is linear: it is computed without the difference
      # (and the division by a vanishing discount)
      increment = float(np.asarray(reward, dtype = np.float64) @ self.weight)
    elif discount > 0:
      increment = (
        self._utility(self.accrued_return) - self._utility(previous)
      ) / discount
    else:
      # the discount underflowed: the reward does not change the return
      increment = 0.0
    info["vector_reward"] = np.asarray(reward)
    return self._augment(obs), increment, terminated, truncated, info
