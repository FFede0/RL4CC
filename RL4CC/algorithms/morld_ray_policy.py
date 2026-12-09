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
from RL4CC.algorithms.generators.dqn_config_generator import DQNConfigGenerator
from RL4CC.algorithms.generators.ppo_config_generator import PPOConfigGenerator
from RL4CC.algorithms.generators.sac_config_generator import SACConfigGenerator
from RL4CC.algorithms.morld_learners import LearnerCapabilities, MORLDLearner

from morl_baselines.common.morl_algorithm import MOPolicy
from morl_baselines.multi_policy.morld import morld
from mo_gymnasium.wrappers import LinearReward
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED
from ray.tune.registry import register_env
from ray.tune.logger import NoopLogger
from contextlib import contextmanager
from functools import partial
from copy import copy, deepcopy
import mo_gymnasium as mo_gym
import numpy as np
import tempfile
import weakref
import torch


def make_scalarized_env(env_config: dict) -> LinearReward:
  """
  Builds the multi-objective environment `mo_env_name` returning the
  weighted sum of its rewards (the reward vector is stored in
  `info["vector_reward"]`)
  """
  env_config = dict(env_config)
  env_name = env_config.pop("mo_env_name")
  weights = np.array(env_config.pop("weights"), dtype = np.float32)
  return LinearReward(
    mo_gym.make(env_name, env_config = env_config), weight = weights
  )

register_env("MORLDScalarizedEnvironment", make_scalarized_env)


class RayMORLDPolicy(MOPolicy):
  """
  Population member of `MORL-Baselines::MORLD` whose policy is learned by
  a single-objective Ray RLlib algorithm on the scalarized rewards
  """
  generators = {
    "DQN": DQNConfigGenerator,
    "PPO": PPOConfigGenerator,
    "SAC": SACConfigGenerator
  }

  def __init__(
      self,
      id: int,
      env,
      weights: np.ndarray,
      scalarization = torch.matmul,
      gamma: float = 0.99,
      log: bool = True,
      seed: int = 42,
      parent_rng: np.random.Generator = None,
      algorithm: str = "DQN",
      learner_config: dict = None,
      env_config: dict = None,
      device = "auto"
    ):
    super().__init__(id, device)
    # the reward is scalarized inside the environment by a weighted sum
    if scalarization is not torch.matmul:
      raise NotImplementedError(
        "Ray learners support only `scalarization_method = ws`"
      )
    if algorithm not in self.generators:
      raise ValueError(f"Unsupported Ray learner: {algorithm}")
    self.env = env
    self.weights = np.array(weights, dtype = np.float32)
    self.gamma = gamma
    self.log = log
    self.algorithm = algorithm
    self.learner_config = deepcopy(learner_config or {})
    self.env_config = deepcopy(env_config or {})
    # population members get different seeds from the MORL/D generator
    self.seed = seed if parent_rng is None else int(
      parent_rng.integers(2**31 - 1)
    )
    self.algo = self.build_algorithm()

  def build_algorithm(self):
    """
    Builds the Ray RLlib algorithm through the corresponding RL4CC
    generator, on the environment scalarized with the member weights
    """
    learner_config = deepcopy(self.learner_config)
    training = learner_config.setdefault("training", {})
    training["gamma"] = self.gamma
    debugging = learner_config.setdefault("debugging", {})
    debugging["seed"] = self.seed
    # MORL/D collects experience with a single environment
    learner_config.setdefault("rollouts", {})["num_rollout_workers"] = 0
    # the gymnasium id is required only without an explicit `env_name`
    mo_env_name = self.env_config.get("env_name")
    if mo_env_name is None:
      mo_env_name = self.env.unwrapped.spec.id
    env_config = {
      "env_name": "MORLDScalarizedEnvironment",
      "mo_env_name": mo_env_name,
      **{k: v for k, v in self.env_config.items() if k != "env_name"},
      "weights": self.weights.tolist()
    }
    algo_config = self.generators[self.algorithm]().generate(
      env_config, learner_config
    )
    # learner results are reported by MORL/D (otherwise Ray would write
    # them in `~/ray_results` at every training step)
    return algo_config.build(
      logger_creator = lambda config: NoopLogger(config, tempfile.gettempdir())
    )

  @property
  def learning_rate(self) -> float:
    return self.algo.config["lr"]

  def sampled_steps(self) -> int:
    return self.algo._counters[NUM_ENV_STEPS_SAMPLED]

  def train(self, total_timesteps: int, **kwargs):
    """
    Trains the Ray algorithm until `total_timesteps` additional timesteps
    are sampled
    """
    target = self.sampled_steps() + total_timesteps
    while self.sampled_steps() < target:
      self.algo.train()

  def eval(self, obs: np.ndarray, w: np.ndarray = None):
    """
    Returns the deterministic action of the Ray policy (the weights are
    already encoded in the policy)
    """
    return self.algo.compute_single_action(obs, explore = False)

  def policy_eval(self, eval_env, num_episodes: int = 1, **kwargs):
    """
    Evaluates the member over `num_episodes` episodes (default: 1, since
    actions are deterministic and MORL/D already repeats the evaluation
    `num_eval_episodes_for_front` times)
    """
    return super().policy_eval(
      eval_env, num_episodes = num_episodes, **kwargs
    )

  def set_weights(self, weights: np.ndarray):
    """
    Updates the member weights and the scalarization of the training
    environment (transitions already stored in a replay buffer keep the
    reward scalarized with the previous weights)
    """
    self.weights = np.array(weights, dtype = np.float32)
    w = self.weights
    self.algo.workers.foreach_env(lambda env: env.set_weight(w))

  def get_buffer(self):
    # experience is not shared among Ray learners
    return []

  def update(self):
    pass

  def get_policy_net(self) -> torch.nn.Module:
    return self.algo.get_policy().model

  def get_config(self) -> dict:
    return {
      "learner_algorithm": self.algorithm,
      "learner_config": self.learner_config
    }

  def get_save_dict(self, save_replay_buffer: bool = False) -> dict:
    policy_state = self.__dict__.get("policy_state")
    if policy_state is None:
      # on CPU, Ray returns arrays sharing memory with the network
      policy_state = {
        k: np.array(v, copy = True)
        for k, v in self.algo.get_policy().get_weights().items()
      }
    return {"policy_state": policy_state, "weights": self.weights.copy()}

  def load(self, params: dict, load_replay_buffer: bool = False):
    # snapshots in the Pareto archive store only the network parameters
    if self.algo is None:
      self.policy_state = params["policy_state"]
      self.weights = np.array(params["weights"], dtype = np.float32)
      return
    self.algo.get_policy().set_weights(params["policy_state"])
    self.set_weights(params["weights"])

  def stop(self):
    if self.algo is not None:
      self.algo.stop()

  def __deepcopy__(self, memo):
    """
    Returns a snapshot storing the current network parameters without the
    Ray algorithm (used by the Pareto archive)
    """
    snapshot = RayMORLDPolicy.__new__(RayMORLDPolicy)
    snapshot.__dict__.update({
      k: v for k, v in self.__dict__.items() if k not in ("algo", "env")
    })
    snapshot.weights = self.weights.copy()
    snapshot.policy_state = self.get_save_dict()["policy_state"]
    snapshot.algo = None
    snapshot.env = None
    return snapshot


class _RayHost:
  """
  Ray policy shared by a learner and its snapshots, used to act with the
  parameters of the snapshots (which do not store a Ray algorithm); it is
  built at the first use and stopped when no snapshot refers to it
  """
  def __init__(self, policy_args: dict):
    self.policy_args = policy_args
    self.policy = None
    # snapshot whose parameters are currently loaded in the host
    self.loaded = None

  def get(self, snapshot: RayMORLDPolicy) -> RayMORLDPolicy:
    if self.policy is None:
      self.policy = RayMORLDPolicy(id = None, **self.policy_args)
      weakref.finalize(self, self.policy.stop)
    if self.loaded is not snapshot:
      self.policy.load(snapshot.get_save_dict())
      self.loaded = snapshot
    return self.policy


class RayLearner(MORLDLearner):
  """
  MORL/D learner based on a single-objective Ray RLlib algorithm trained
  on the scalarized rewards (see `RayMORLDPolicy`)
  """
  # (on_policy, vector_buffer, vector_critic, extra_updates,
  #  episodic_scalarization)
  capabilities_table = {
    "DQN": LearnerCapabilities(False, False, False, False, False),
    "SAC": LearnerCapabilities(False, False, False, False, False),
    "PPO": LearnerCapabilities(True, False, False, False, False)
  }

  def __init__(
      self,
      algorithm: str,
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
      learner_config: dict = None,
      env_config: dict = None
    ):
    super().__init__(weights, scalarization_method, ref_point, gamma)
    # the reward is scalarized inside the environment by a weighted sum
    if scalarization_method != "ws":
      raise ValueError("Ray learners support only `scalarization_method = ws`")
    if algorithm not in self.capabilities_table:
      raise ValueError(f"Unsupported Ray learner: {algorithm}")
    self.algorithm = algorithm
    self.capabilities = self.capabilities_table[algorithm]
    policy_args = {
      "env": env,
      "weights": self.weights.copy(),
      "gamma": gamma,
      "log": log,
      "seed": seed,
      "algorithm": algorithm,
      "learner_config": learner_config,
      "env_config": env_config,
      "device": device
    }
    self.policy = RayMORLDPolicy(
      id = id, parent_rng = parent_rng, **policy_args
    )
    self._host = _RayHost(policy_args)
    # the Ray algorithm is stopped by `stop`, when the learner is garbage
    # collected or when the interpreter exits (at most once)
    self._stop = weakref.finalize(self, self.policy.stop)

  @contextmanager
  def _acting(self):
    """
    Yields the Ray policy acting with the learner parameters (the shared
    host, for snapshots)
    """
    if self.policy.algo is not None:
      yield self.policy
    else:
      yield self._host.get(self.policy)

  def train(self, steps: int, global_step: int = None):
    self.policy.train(steps)

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    # the weights are already encoded in the policy
    with self._acting() as policy:
      return policy.algo.compute_single_action(obs, explore = not greedy)

  def get_params(self) -> dict:
    return {
      "policy_state": deepcopy(self.policy.get_save_dict()["policy_state"])
    }

  def set_params(self, params: dict):
    if self.policy.algo is None:
      self.policy.policy_state = deepcopy(params["policy_state"])
      self._host.loaded = None
      return
    ray_policy = self.policy.algo.get_policy()
    ray_policy.set_weights(params["policy_state"])
    # target networks are not part of the weights: they are synchronized
    # with the transferred networks
    if hasattr(ray_policy, "update_target"):
      ray_policy.update_target(tau = 1.0)

  def set_weight(self, weights: np.ndarray, ref_point: np.ndarray = None):
    super().set_weight(weights, ref_point)
    if self.policy.algo is None:
      self.policy.weights = self.weights.copy()
      self._host.loaded = None
    else:
      self.policy.set_weights(self.weights.copy())

  def snapshot(self) -> "RayLearner":
    snapshot = copy(self)
    # the copy stores the network parameters without the Ray algorithm
    snapshot.policy = deepcopy(self.policy)
    snapshot.weights = self.weights.copy()
    snapshot.ref_point = deepcopy(self.ref_point)
    snapshot._stop = None
    return snapshot

  def get_buffer(self):
    if self.policy.algo is None or self.capabilities.on_policy:
      return None
    return self.policy.algo.local_replay_buffer

  def set_buffer(self, buffer):
    raise NotImplementedError("Ray learners do not share their buffers")

  def extra_update(self, global_step: int = None):
    raise NotImplementedError("Ray learners do not support extra updates")

  def save(self, save_buffer: bool = False) -> dict:
    return {
      "policy": deepcopy(self.policy.get_save_dict()),
      "weights": self.weights.copy(),
      "ref_point": deepcopy(self.ref_point)
    }

  def load(self, state: dict, load_buffer: bool = False):
    self.policy.load(deepcopy(state["policy"]))
    self._host.loaded = None
    self.set_weight(state["weights"], state["ref_point"])

  def stop(self):
    # snapshots share the host, which is stopped when no longer referenced
    if self._stop is not None:
      self._stop()


# make the Ray learners available as MORL/D policies
for name in RayMORLDPolicy.generators:
  morld.POLICIES[name] = partial(RayMORLDPolicy, algorithm = name)
