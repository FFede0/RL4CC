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

from mo_gymnasium.wrappers import LinearReward
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED
from ray.tune.registry import register_env
from ray.tune.logger import NoopLogger
from contextlib import contextmanager
from copy import copy, deepcopy
import mo_gymnasium as mo_gym
import numpy as np
import tempfile
import weakref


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


class _RayHost:
  """
  Ray learner shared by a learner and its snapshots, used to act with the
  parameters of the snapshots (which do not store a Ray algorithm); it is
  built at the first use and stopped when no snapshot refers to it
  """
  def __init__(self, learner_args: dict):
    self.learner_args = learner_args
    self.learner = None
    # snapshot whose parameters are currently loaded in the host
    self.loaded = None

  def get(self, snapshot: "RayLearner") -> "RayLearner":
    if self.learner is None:
      self.learner = RayLearner(**self.learner_args)
      weakref.finalize(self, self.learner.stop)
    if self.loaded is not snapshot:
      self.learner._load_policy(snapshot.policy_state, snapshot.weights)
      self.loaded = snapshot
    return self.learner


class RayLearner(MORLDLearner):
  """
  MORL/D learner based on a single-objective Ray RLlib algorithm trained
  on the scalarized rewards
  """
  generators = {
    "DQN": DQNConfigGenerator,
    "PPO": PPOConfigGenerator,
    "SAC": SACConfigGenerator
  }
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
    self.env = env
    self.learner_config = deepcopy(learner_config or {})
    self.env_config = deepcopy(env_config or {})
    # population members get different seeds from the MORL/D generator
    self.seed = seed if parent_rng is None else int(
      parent_rng.integers(2**31 - 1)
    )
    self.algo = self._build_algorithm()
    # network parameters of the snapshots, which do not store an algorithm
    self.policy_state = None
    self._host = _RayHost({
      "algorithm": algorithm,
      "env": env,
      "weights": self.weights.copy(),
      "gamma": gamma,
      "seed": seed,
      "learner_config": learner_config,
      "env_config": env_config
    })
    # the Ray algorithm is stopped by `stop`, when the learner is garbage
    # collected or when the interpreter exits (at most once)
    self._stop = weakref.finalize(self, self.algo.stop)

  def _build_algorithm(self):
    """
    Builds the Ray RLlib algorithm through the corresponding RL4CC
    generator, on the environment scalarized with the learner weights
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

  def _policy_state(self) -> dict:
    """
    Returns the network parameters of the Ray policy (stored in the
    learner, for snapshots)
    """
    if self.algo is None:
      return self.policy_state
    # on CPU, Ray returns arrays sharing memory with the network
    return {
      k: np.array(v, copy = True)
      for k, v in self.algo.get_policy().get_weights().items()
    }

  def _load_policy(self, policy_state: dict, weights: np.ndarray):
    """
    Loads the network parameters and the weights in the Ray algorithm
    """
    self.algo.get_policy().set_weights(policy_state)
    self.set_weight(weights)

  @contextmanager
  def _acting(self):
    """
    Yields the learner acting with its parameters (the shared host, for
    snapshots)
    """
    if self.algo is not None:
      yield self
    else:
      yield self._host.get(self)

  def train(self, steps: int, global_step: int = None):
    """
    Trains the Ray algorithm until `steps` additional timesteps are sampled
    """
    target = self.algo._counters[NUM_ENV_STEPS_SAMPLED] + steps
    while self.algo._counters[NUM_ENV_STEPS_SAMPLED] < target:
      self.algo.train()

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    # the weights are already encoded in the policy
    with self._acting() as learner:
      return learner.algo.compute_single_action(obs, explore = not greedy)

  def get_params(self) -> dict:
    return {"policy_state": deepcopy(self._policy_state())}

  def set_params(self, params: dict):
    if self.algo is None:
      self.policy_state = deepcopy(params["policy_state"])
      self._host.loaded = None
      return
    ray_policy = self.algo.get_policy()
    ray_policy.set_weights(params["policy_state"])
    # target networks are not part of the weights: they are synchronized
    # with the transferred networks
    if hasattr(ray_policy, "update_target"):
      ray_policy.update_target(tau = 1.0)

  def set_weight(self, weights: np.ndarray, ref_point: np.ndarray = None):
    """
    Updates the learner weights and the scalarization of the training
    environment (transitions already stored in a replay buffer keep the
    reward scalarized with the previous weights)
    """
    super().set_weight(weights, ref_point)
    if self.algo is None:
      self._host.loaded = None
    else:
      w = self.weights.copy()
      self.algo.workers.foreach_env(lambda env: env.set_weight(w))

  def snapshot(self) -> "RayLearner":
    snapshot = copy(self)
    # the copy stores the network parameters without the Ray algorithm
    snapshot.policy_state = self._policy_state()
    snapshot.algo = None
    snapshot.env = None
    snapshot.weights = self.weights.copy()
    snapshot.ref_point = deepcopy(self.ref_point)
    snapshot._stop = None
    return snapshot

  def get_buffer(self):
    if self.algo is None or self.capabilities.on_policy:
      return None
    return self.algo.local_replay_buffer

  def set_buffer(self, buffer):
    raise NotImplementedError("Ray learners do not share their buffers")

  def extra_update(self, global_step: int = None):
    raise NotImplementedError("Ray learners do not support extra updates")

  def save(self, save_buffer: bool = False) -> dict:
    return {
      "policy": {
        "policy_state": deepcopy(self._policy_state()),
        "weights": self.weights.copy()
      },
      "weights": self.weights.copy(),
      "ref_point": deepcopy(self.ref_point)
    }

  def load(self, state: dict, load_buffer: bool = False):
    policy = deepcopy(state["policy"])
    if self.algo is None:
      self.policy_state = policy["policy_state"]
    else:
      self._load_policy(policy["policy_state"], policy["weights"])
    self._host.loaded = None
    self.set_weight(state["weights"], state["ref_point"])

  def stop(self):
    # snapshots share the host, which is stopped when no longer referenced
    if self._stop is not None:
      self._stop()
