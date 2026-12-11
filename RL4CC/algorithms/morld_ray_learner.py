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
from RL4CC.algorithms.morld_utility_wrapper import (
  AccruedReturnObservation, UtilityIncrementReward
)

from mo_gymnasium.wrappers import LinearReward
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.execution.train_ops import (
  multi_gpu_train_one_step, train_one_step
)
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.metrics import (
  LAST_TARGET_UPDATE_TS, NUM_AGENT_STEPS_SAMPLED, NUM_ENV_STEPS_SAMPLED,
  NUM_TARGET_UPDATES
)
from ray.rllib.utils.replay_buffers import (
  MultiAgentPrioritizedReplayBuffer, MultiAgentReplayBuffer
)
from ray.rllib.utils.replay_buffers.utils import (
  sample_min_n_steps_from_buffer, update_priorities_in_replay_buffer
)
from ray.tune.registry import register_env
from ray.tune.logger import NoopLogger
from contextlib import contextmanager
from copy import copy, deepcopy
import mo_gymnasium as mo_gym
import numpy as np
import tempfile
import weakref


def make_scalarized_env(env_config: dict):
  """
  Builds the multi-objective environment `mo_env_name` returning the
  weighted sum of its rewards or, with `utility_increment`, the increment
  of the utility of the accrued return (the reward vector is stored in
  `info["vector_reward"]`)
  """
  env_config = dict(env_config)
  env_name = env_config.pop("mo_env_name")
  weights = np.array(env_config.pop("weights"), dtype = np.float32)
  utility_increment = env_config.pop("utility_increment", False)
  scalarization_method = env_config.pop("scalarization_method", "ws")
  ref_point = env_config.pop("ref_point", None)
  gamma = env_config.pop("gamma", None)
  env = mo_gym.make(env_name, env_config = env_config)
  if utility_increment:
    return UtilityIncrementReward(
      env,
      weight = weights,
      scalarization_method = scalarization_method,
      ref_point = ref_point,
      gamma = gamma
    )
  return LinearReward(env, weight = weights)


register_env("MORLDScalarizedEnvironment", make_scalarized_env)


# batch column storing the (n-step) vector rewards
VECTOR_REWARDS = "vector_rewards"


class VectorRewardCallbacks(DefaultCallbacks):
  """
  Adds to the postprocessed batches the vector rewards (stored by
  `LinearReward` in `info["vector_reward"]`), summed over `n_step` steps as
  Ray does with the scalarized rewards
  """
  def on_postprocess_trajectory(
      self, *, episode, agent_id, policy_id, policies, postprocessed_batch,
      **kwargs
    ):
    # Ray stores in each row the info returned with its observation, i.e.,
    # by the previous step: the vector reward of a row is in the info of the
    # next row and, for the last row, in the last info of the episode
    infos = list(postprocessed_batch[SampleBatch.INFOS][1:])
    infos.append(episode.last_info_for(agent_id))
    rewards = np.array(
      [info["vector_reward"] for info in infos], dtype = np.float64
    )
    # as `ray.rllib.evaluation.postprocessing.adjust_nstep`, truncated at
    # the end of the trajectory
    config = policies[policy_id].config
    n_step_rewards = rewards.copy()
    for j in range(1, config.get("n_step", 1)):
      n_step_rewards[:-j] += config["gamma"] ** j * rewards[j:]
    postprocessed_batch[VECTOR_REWARDS] = n_step_rewards


class VectorRewardBuffer:
  """
  Replay buffer rewriting, when sampling, the rewards as the vector rewards
  scalarized with the current `weights`
  """
  weights = None

  def sample(self, num_items: int, policy_id = None, **kwargs):
    batch = super().sample(num_items, policy_id = policy_id, **kwargs)
    if batch is not None and self.weights is not None:
      for policy_batch in batch.policy_batches.values():
        if VECTOR_REWARDS in policy_batch:
          policy_batch[SampleBatch.REWARDS] = (
            policy_batch[VECTOR_REWARDS] @ self.weights
          ).astype(policy_batch[SampleBatch.REWARDS].dtype)
    return batch


class VectorRewardReplayBuffer(VectorRewardBuffer, MultiAgentReplayBuffer):
  pass


class VectorRewardPrioritizedReplayBuffer(
    VectorRewardBuffer, MultiAgentPrioritizedReplayBuffer
  ):
  pass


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
  on the scalarized rewards (with `utility_increment`, on the increments of
  the utility of the accrued return, which is appended to the observation)
  """
  generators = {
    "DQN": DQNConfigGenerator,
    "PPO": PPOConfigGenerator,
    "SAC": SACConfigGenerator
  }
  # (on_policy, vector_buffer, vector_critic, extra_updates,
  #  episodic_scalarization)
  capabilities_table = {
    "DQN": LearnerCapabilities(False, True, False, True, False),
    "SAC": LearnerCapabilities(False, True, False, True, False),
    "PPO": LearnerCapabilities(True, False, False, False, False)
  }
  # vector reward buffers replacing the Ray replay buffers
  vector_buffers = {
    "MultiAgentReplayBuffer": VectorRewardReplayBuffer,
    "MultiAgentPrioritizedReplayBuffer": VectorRewardPrioritizedReplayBuffer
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
      env_config: dict = None,
      vector_buffer: bool = False,
      utility_increment: bool = False
    ):
    super().__init__(weights, scalarization_method, ref_point, gamma)
    # the reward is scalarized inside the environment by a weighted sum,
    # unless it is the increment of the utility of the accrued return
    if scalarization_method != "ws" and not utility_increment:
      raise ValueError(
        "Ray learners support `scalarization_method = ws` only without "
        "`utility_increment`"
      )
    if algorithm not in self.capabilities_table:
      raise ValueError(f"Unsupported Ray learner: {algorithm}")
    self.algorithm = algorithm
    self.capabilities = self.capabilities_table[algorithm]
    if vector_buffer and self.capabilities.on_policy:
      raise ValueError(f"{algorithm} does not have a replay buffer")
    # the stored increments depend on the weights and on the reference
    # point, and cannot be rescalarized linearly
    if vector_buffer and utility_increment:
      raise ValueError("`utility_increment` does not support `vector_buffer`")
    self.vector_buffer = vector_buffer
    self.utility_increment = utility_increment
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
    # the host is a copy of the member, with the same seed
    self._host = _RayHost({
      "algorithm": algorithm,
      "env": env,
      "weights": self.weights.copy(),
      "scalarization_method": scalarization_method,
      "ref_point": deepcopy(self.ref_point),
      "gamma": gamma,
      "seed": self.seed,
      "learner_config": learner_config,
      "env_config": env_config,
      "utility_increment": utility_increment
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
    # the increments are discounted by the learner with the same `gamma`
    if self.utility_increment:
      env_config.update({
        "utility_increment": True,
        "scalarization_method": self.scalarization_method,
        "ref_point": (
          None if self.ref_point is None else self.ref_point.tolist()
        ),
        "gamma": self.gamma
      })
    algo_config = self.generators[self.algorithm]().generate(
      env_config, learner_config, self.env_config.get("exp_logdir")
    )
    # the replay buffer stores the vector rewards, scalarized when sampling
    if self.vector_buffer:
      buffer_config = dict(algo_config.replay_buffer_config)
      buffer_type = buffer_config["type"]
      if not isinstance(buffer_type, str):
        buffer_type = buffer_type.__name__
      if buffer_type not in self.vector_buffers:
        raise ValueError(f"Unsupported replay buffer: {buffer_type}")
      buffer_config["type"] = self.vector_buffers[buffer_type]
      algo_config.training(replay_buffer_config = buffer_config)
      algo_config.callbacks(VectorRewardCallbacks)
    # learner results are reported by MORL/D (otherwise Ray would write
    # them in `~/ray_results` at every training step)
    algo = algo_config.build(
      logger_creator = lambda config: NoopLogger(config, tempfile.gettempdir())
    )
    if self.vector_buffer:
      algo.local_replay_buffer.weights = self.weights.copy()
    return algo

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
    # a shared vector buffer is sampled with the weights of the learner
    # being trained
    if self.vector_buffer:
      self.algo.local_replay_buffer.weights = self.weights.copy()
    # `_counters` is a private Ray API (Ray is pinned to 2.20.0)
    target = self.algo._counters[NUM_ENV_STEPS_SAMPLED] + steps
    while self.algo._counters[NUM_ENV_STEPS_SAMPLED] < target:
      self.algo.train()

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    # the weights are already encoded in the policy
    with self._acting() as learner:
      return learner.algo.compute_single_action(obs, explore = not greedy)

  def evaluate(
      self,
      env,
      weights: np.ndarray = None,
      num_episodes: int = 1,
      greedy: bool = True
    ):
    """
    Evaluates the learner as `MORLDLearner.evaluate`; with
    `utility_increment`, the policy observes the accrued return
    """
    if self.utility_increment:
      env = AccruedReturnObservation(env, self.gamma)
    return super().evaluate(env, weights, num_episodes, greedy)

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
    environment and, with a vector buffer, of the stored transitions
    (otherwise, they keep the reward scalarized with the previous weights)
    """
    super().set_weight(weights, ref_point)
    if self.algo is None:
      self._host.loaded = None
    else:
      w = self.weights.copy()
      if self.utility_increment:
        z = deepcopy(self.ref_point)
        self.algo.workers.foreach_env(lambda env: env.set_weight(w, z))
      else:
        self.algo.workers.foreach_env(lambda env: env.set_weight(w))
      if self.vector_buffer:
        self.algo.local_replay_buffer.weights = w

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
    """
    Replaces the Ray replay buffer, where the algorithm stores and samples
    its experience (only vector buffers can be shared, since the stored
    rewards are scalarized with the weights of the sampling learner)
    """
    if not self.vector_buffer:
      raise ValueError(
        f"{self.algorithm} can share its buffer only with `vector_buffer`"
      )
    self.algo.local_replay_buffer = buffer

  def extra_update(self, global_step: int = None):
    """
    Performs a gradient update on a batch sampled from the replay buffer,
    without sampling new timesteps, as in the training step of the Ray
    DQN and SAC algorithms (the number of sampled timesteps, and thus the
    exploration schedule, is the one of the algorithm, not `global_step`)
    """
    if not self.capabilities.extra_updates:
      raise NotImplementedError(
        f"{self.algorithm} does not support extra updates"
      )
    algo = self.algo
    config = algo.config
    # a shared vector buffer is sampled with the weights of the learner
    # being updated
    if self.vector_buffer:
      algo.local_replay_buffer.weights = self.weights.copy()
    count_by_agent_steps = config.count_steps_by == "agent_steps"
    train_batch = sample_min_n_steps_from_buffer(
      algo.local_replay_buffer,
      config.train_batch_size,
      count_by_agent_steps = count_by_agent_steps
    )
    post_fn = config.get("before_learn_on_batch") or (lambda b, *a: b)
    train_batch = post_fn(train_batch, algo.workers, config)
    if config.get("simple_optimizer") is True:
      train_results = train_one_step(algo, train_batch)
    else:
      train_results = multi_gpu_train_one_step(algo, train_batch)
    update_priorities_in_replay_buffer(
      algo.local_replay_buffer, config, train_batch, train_results
    )
    # target networks are updated every `target_network_update_freq`
    # sampled timesteps (`_counters` is a private Ray API, Ray is pinned to
    # 2.20.0)
    cur_ts = algo._counters[
      NUM_AGENT_STEPS_SAMPLED if count_by_agent_steps else NUM_ENV_STEPS_SAMPLED
    ]
    if (
        cur_ts - algo._counters[LAST_TARGET_UPDATE_TS] >=
          config.target_network_update_freq
      ):
      worker = algo.workers.local_worker()
      to_update = worker.get_policies_to_train()
      worker.foreach_policy_to_train(
        lambda p, pid: pid in to_update and p.update_target()
      )
      algo._counters[NUM_TARGET_UPDATES] += 1
      algo._counters[LAST_TARGET_UPDATE_TS] = cur_ts

  def save(self, save_buffer: bool = False) -> dict:
    """
    Returns the state of the learner; with `save_buffer`, it includes the
    state of the Ray replay buffer (not available in snapshots and in
    on-policy learners)
    """
    policy = {
      "policy_state": deepcopy(self._policy_state()),
      "weights": self.weights.copy()
    }
    # the state of the Ray replay buffer refers to the live storage
    buffer = self.get_buffer()
    if save_buffer and buffer is not None:
      policy["buffer"] = deepcopy(buffer.get_state())
    return {
      "policy": policy,
      "weights": self.weights.copy(),
      "ref_point": deepcopy(self.ref_point)
    }

  def load(self, state: dict, load_buffer: bool = False):
    policy = deepcopy(state["policy"])
    if self.algo is None:
      self.policy_state = policy["policy_state"]
    else:
      self._load_policy(policy["policy_state"], policy["weights"])
      buffer = self.get_buffer()
      if load_buffer and "buffer" in policy and buffer is not None:
        buffer.set_state(policy["buffer"])
    self._host.loaded = None
    self.set_weight(state["weights"], state["ref_point"])

  def stop(self):
    # snapshots share the host, which is stopped when no longer referenced
    if self._stop is not None:
      self._stop()
