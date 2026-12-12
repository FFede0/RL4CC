"""
Copyright 2026 Nicola Chiarani, Federica Filippini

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
from RL4CC.algorithms.morld_scalarization import SCALARIZATIONS, scalarize

from morl_baselines.common.evaluation import (
  eval_mo, eval_mo_reward_conditioned
)
from morl_baselines.single_policy.esr.eupg import EUPG
from morl_baselines.single_policy.ser.mosac_continuous_action import MOSAC
from morl_baselines.single_policy.ser.mosac_discrete_action import (
  MOSACDiscrete
)
from dataclasses import dataclass
from types import SimpleNamespace
from copy import copy, deepcopy
from typing import Tuple
import numpy as np
import torch


@dataclass(frozen = True)
class LearnerCapabilities:
  """
  Features of a MORL/D learner that determine which components of the
  MORL/D loop can be applied to it
  """
  on_policy: bool
  vector_buffer: bool
  vector_critic: bool
  extra_updates: bool
  episodic_scalarization: bool


class MORLDLearner:
  """
  Population member of MORL/D: a single-objective learner optimizing the
  scalarization of the rewards with its own weights
  """
  capabilities: LearnerCapabilities = None

  def __init__(
      self,
      weights: np.ndarray,
      scalarization_method: str = "ws",
      ref_point: np.ndarray = None,
      gamma: float = 0.99
    ):
    if scalarization_method not in SCALARIZATIONS:
      raise ValueError(
        f"Unsupported scalarization method: {scalarization_method}"
      )
    self.scalarization_method = scalarization_method
    self.gamma = gamma
    self.weights = np.array(weights, dtype = np.float32)
    self.ref_point = None if ref_point is None else np.array(
      ref_point, dtype = np.float32
    )

  def scalarize(self, reward, weights: np.ndarray = None):
    """
    Scalarizes a reward vector (or a batch of reward vectors) with the
    learner weights, or with the given `weights`
    """
    weights = self.weights if weights is None else weights
    return scalarize(
      self.scalarization_method, reward, weights, self.ref_point
    )

  def train(self, steps: int, global_step: int = None):
    """
    Trains the learner for `steps` environment steps; `global_step` is the
    number of steps performed by MORL/D so far
    """
    raise NotImplementedError

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    """
    Returns the action of the learner for `obs` (the most probable one if
    `greedy`); episodic learners receive the accrued reward as `weights`
    """
    raise NotImplementedError

  def greedy_action(self, obs: np.ndarray, weights: np.ndarray = None):
    return self.act(obs, weights, greedy = True)

  def evaluate(
      self,
      env,
      weights: np.ndarray = None,
      num_episodes: int = 1,
      greedy: bool = True
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluates the learner over `num_episodes` episodes of `env`; returns
    the average scalarized return, scalarized discounted return, vector
    return and discounted vector return (as `eval_mo`)
    """
    weights = np.array(
      self.weights if weights is None else weights, dtype = np.float64
    )
    agent = SimpleNamespace(
      eval = lambda obs, w: self.act(obs, w, greedy = greedy),
      gamma = self.gamma
    )
    if self.capabilities.episodic_scalarization:
      # the agent is conditioned on the accrued (discounted) reward
      evals = [
        eval_mo_reward_conditioned(
          agent, env, scalarization = self.scalarize, w = weights
        ) for _ in range(num_episodes)
      ]
    else:
      # `eval_mo` passes the weights before the reward
      evals = [
        eval_mo(
          agent, env, w = weights,
          scalarization = lambda w, reward: self.scalarize(reward, w)
        ) for _ in range(num_episodes)
      ]
    return (
      float(np.mean([e[0] for e in evals])),
      float(np.mean([e[1] for e in evals])),
      np.mean([e[2] for e in evals], axis = 0),
      np.mean([e[3] for e in evals], axis = 0)
    )

  def get_params(self) -> dict:
    """
    Returns a copy of the parameters of all the learner networks
    """
    raise NotImplementedError

  def set_params(self, params: dict):
    raise NotImplementedError

  def set_weight(self, weights: np.ndarray, ref_point: np.ndarray = None):
    """
    Updates the learner weights (and the reference point, if given)
    """
    self.weights = np.array(weights, dtype = np.float32)
    if ref_point is not None:
      self.ref_point = np.array(ref_point, dtype = np.float32)

  def snapshot(self) -> "MORLDLearner":
    """
    Returns a copy of the learner that is not affected by further training
    (used by the Pareto archive)
    """
    raise NotImplementedError

  def get_buffer(self):
    raise NotImplementedError

  def set_buffer(self, buffer):
    raise NotImplementedError

  def extra_update(self, global_step: int = None):
    """
    Performs an additional gradient update on the learner buffer;
    `global_step` is the number of steps performed by MORL/D so far
    """
    raise NotImplementedError

  def save(self, save_buffer: bool = False) -> dict:
    raise NotImplementedError

  def load(self, state: dict, load_buffer: bool = False):
    raise NotImplementedError

  def stop(self):
    """
    Releases the resources of the learner
    """
    pass


class BaselinesLearner(MORLDLearner):
  """
  MORL/D learner based on the single-policy algorithms of MORL-Baselines
  """
  policies = {
    "MOSACDiscrete": MOSACDiscrete,
    "MOSAC": MOSAC,
    "EUPG": EUPG
  }
  # (on_policy, vector_buffer, vector_critic, extra_updates,
  #  episodic_scalarization)
  capabilities_table = {
    "MOSACDiscrete": LearnerCapabilities(False, True, True, True, False),
    "MOSAC": LearnerCapabilities(False, True, True, True, False),
    "EUPG": LearnerCapabilities(True, False, False, False, True)
  }
  # networks transferred among learners (optimizer states are not)
  networks = {
    "MOSACDiscrete": ("actor", "qf1", "qf2", "qf1_target", "qf2_target"),
    "MOSAC": ("actor", "qf1", "qf2", "qf1_target", "qf2_target"),
    "EUPG": ("net",)
  }

  def __init__(
      self,
      policy_name: str,
      env,
      weights: np.ndarray,
      scalarization_method: str = "ws",
      ref_point: np.ndarray = None,
      gamma: float = 0.99,
      seed: int = 42,
      id: int = None,
      log: bool = False,
      device = "auto",
      parent_rng: np.random.Generator = None,
      **policy_args
    ):
    super().__init__(weights, scalarization_method, ref_point, gamma)
    if policy_name not in self.policies:
      raise ValueError(f"Unsupported MORL-Baselines learner: {policy_name}")
    self.policy_name = policy_name
    self.capabilities = self.capabilities_table[policy_name]
    common_args = {
      "id": id,
      "gamma": gamma,
      "log": log,
      "device": device,
      "seed": seed,
      "parent_rng": parent_rng,
      **policy_args
    }
    if self.capabilities.episodic_scalarization:
      # rewards are scalarized by MORL/D (with batches of rewards)
      self.policy = self.policies[policy_name](
        env,
        scalarization = self._batch_scalarization,
        weights = self.weights.copy(),
        **common_args
      )
    else:
      # the vector critics are scalarized by a weighted sum
      if scalarization_method != "ws":
        raise ValueError(
          f"{policy_name} supports only `scalarization_method = ws`"
        )
      self.policy = self.policies[policy_name](
        env,
        self.weights.copy(),
        scalarization = torch.matmul,
        **common_args
      )

  def _batch_scalarization(self, reward, weights: np.ndarray = None):
    """
    Scalarization used by episodic learners, applied to single rewards
    (numpy) or to batches of rewards (torch)
    """
    return self.scalarize(reward, weights)

  def train(self, steps: int, global_step: int = None):
    if global_step is not None:
      self.policy.global_step = global_step
    self.policy.train(steps)

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    if not greedy:
      return self.policy.eval(obs, weights)
    policy = self.policy
    obs = torch.as_tensor(obs).float().to(policy.device)
    with torch.no_grad():
      if isinstance(policy, EUPG):
        # reward-conditioned policy: `weights` is the accrued reward
        weights = torch.as_tensor(weights).float().to(policy.device)
        return policy.net(obs, weights).argmax(dim = 1)[0].cpu().numpy()
      if isinstance(policy, MOSACDiscrete):
        logits = policy.actor(obs.unsqueeze(0))
        return logits.argmax(dim = 1)[0].cpu().numpy()
      mean, _ = policy.actor(obs.unsqueeze(0))
      mean = (
        torch.tanh(mean) * policy.actor.action_scale + policy.actor.action_bias
      )
      return mean[0].cpu().numpy()

  def get_params(self) -> dict:
    return {
      name: deepcopy(getattr(self.policy, name).state_dict())
      for name in self.networks[self.policy_name]
    }

  def set_params(self, params: dict):
    for name in self.networks[self.policy_name]:
      getattr(self.policy, name).load_state_dict(params[name])

  def set_weight(self, weights: np.ndarray, ref_point: np.ndarray = None):
    super().set_weight(weights, ref_point)
    self.policy.set_weights(self.weights.copy())

  def snapshot(self) -> "BaselinesLearner":
    # the buffer is not copied in the snapshot
    buffer = self.policy.buffer
    self.policy.buffer = None
    try:
      policy = deepcopy(self.policy)
    finally:
      self.policy.buffer = buffer
    # the copy constructor allocates a new (empty) buffer
    policy.buffer = None
    snapshot = copy(self)
    snapshot.policy = policy
    snapshot.weights = self.weights.copy()
    snapshot.ref_point = deepcopy(self.ref_point)
    # `EUPG.__deepcopy__` does not copy the policy network
    snapshot.set_params(self.get_params())
    if self.capabilities.episodic_scalarization:
      policy.scalarization = snapshot._batch_scalarization
    return snapshot

  def get_buffer(self):
    return self.policy.get_buffer()

  def set_buffer(self, buffer):
    if self.capabilities.on_policy:
      raise NotImplementedError(
        f"{self.policy_name} is on-policy and cannot share its buffer"
      )
    self.policy.set_buffer(buffer)

  def extra_update(self, global_step: int = None):
    if not self.capabilities.extra_updates:
      raise NotImplementedError(
        f"{self.policy_name} does not support extra updates"
      )
    if global_step is not None:
      self.policy.global_step = global_step
    self.policy.update()

  def save(self, save_buffer: bool = False) -> dict:
    # `get_save_dict` returns references to the live state dictionaries
    return {
      "policy": deepcopy(self.policy.get_save_dict(save_buffer)),
      "weights": self.weights.copy(),
      "ref_point": deepcopy(self.ref_point)
    }

  def load(self, state: dict, load_buffer: bool = False):
    policy_state = deepcopy(state["policy"])
    has_buffer = "buffer" in policy_state or "replay_buffer" in policy_state
    self.policy.load(
      save_dict = policy_state, load_replay_buffer = load_buffer and has_buffer
    )
    # `load` does not update the weights used by the critics
    self.set_weight(state["weights"], state["ref_point"])
