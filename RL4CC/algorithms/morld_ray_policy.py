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
from RL4CC.algorithms.generators.dqn_config_generator import DQNConfigGenerator
from RL4CC.algorithms.generators.ppo_config_generator import PPOConfigGenerator
from RL4CC.algorithms.generators.sac_config_generator import SACConfigGenerator

from morl_baselines.common.morl_algorithm import MOPolicy
from morl_baselines.multi_policy.morld import morld
from mo_gymnasium.wrappers import LinearReward
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED
from ray.tune.registry import register_env
from ray.tune.logger import NoopLogger
from functools import partial
from copy import deepcopy
import mo_gymnasium as mo_gym
import numpy as np
import tempfile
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


# make the Ray learners available as MORL/D policies
for name in RayMORLDPolicy.generators:
  morld.POLICIES[name] = partial(RayMORLDPolicy, algorithm = name)
