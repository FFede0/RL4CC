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
from RL4CC.utilities.generators import _compute_num_steps_per_episode
from RL4CC.algorithms.generators import MORLAlgorithmGenerator
from RL4CC.algorithms.morld import RL4CCMORLD, default_policy_name
from RL4CC.algorithms.morld_learners import (
  BaselinesLearner, LearnerCapabilities
)
from RL4CC.log_and_report.rl4cc_logger import Logger

from copy import deepcopy
import numpy as np
import os

# Ray learners are available only with the `ray220` dependencies
try:
  from RL4CC.algorithms.morld_ray_learner import RayLearner
  ray_capabilities_table = RayLearner.capabilities_table
except ImportError:
  ray_capabilities_table = {}


def learner_capabilities(policy_name: str) -> LearnerCapabilities:
  """
  Returns the capabilities declared by the adapter of the given learner
  """
  capabilities_table = {
    **BaselinesLearner.capabilities_table,
    **ray_capabilities_table
  }
  if policy_name not in capabilities_table:
    raise ValueError(f"Unsupported `policy_name`: {policy_name}")
  return capabilities_table[policy_name]


def validate_capabilities(
    policy_name: str, capabilities: LearnerCapabilities, morl_config: dict
  ):
  """
  Rejects the MORL/D components that cannot be applied to a learner with
  the given capabilities (the error names the missing capability)
  """
  shared_buffer = morl_config.get("shared_buffer", False)
  psa = morl_config.get("weight_adaptation_method") == "PSA"
  utility_increment = morl_config.get("policy_args", {}).get(
    "utility_increment", False
  )
  # the experience of on-policy learners is discarded after each update
  if shared_buffer and capabilities.on_policy:
    raise ValueError(
      f"`shared_buffer` requires a replay buffer, but {policy_name} is "
      "`on_policy`"
    )
  # the Tchebycheff scalarization is not linear, so it must be applied to
  # the (episodic) return rather than to each reward, or to the accrued
  # return through the utility increments
  if morl_config.get("scalarization_method", "ws") == "tch" and not (
      capabilities.episodic_scalarization or utility_increment
    ):
    raise ValueError(
      f"`scalarization_method = tch` requires `episodic_scalarization`, "
      f"which {policy_name} does not have, or `utility_increment`"
    )
  # the utility increments replace the scalar reward of the learner
  if utility_increment:
    for capability in ("vector_critic", "episodic_scalarization"):
      if getattr(capabilities, capability):
        raise ValueError(
          f"`utility_increment` requires a learner trained on scalar "
          f"rewards, but {policy_name} has `{capability}`"
        )
    # the stored increments depend on the weights and on the reference
    # point, and cannot be rescalarized from the vector rewards
    if (psa or shared_buffer) and not capabilities.on_policy:
      component = (
        "`weight_adaptation_method = PSA`" if psa else "`shared_buffer`"
      )
      raise ValueError(
        f"`utility_increment` does not support {component} with the "
        f"off-policy learner {policy_name}"
      )
  # off-policy buffers storing scalar rewards would keep the transitions
  # scalarized with the weights used when they were collected
  if (psa or shared_buffer) and not capabilities.on_policy and (
      not capabilities.vector_buffer
    ):
    component = (
      "`weight_adaptation_method = PSA`" if psa else "`shared_buffer`"
    )
    raise ValueError(
      f"{component} requires a `vector_buffer`, which {policy_name} does "
      "not have"
    )
  # ESR policies are conditioned on the accrued (episodic) reward
  if morl_config.get(
      "evaluation_mode", "ser"
    ) == "esr" and not capabilities.episodic_scalarization:
    raise ValueError(
      f"`evaluation_mode = esr` requires `episodic_scalarization`, which "
      f"{policy_name} does not have"
    )
  # the default value of `update_passes` (None) depends on the learner
  update_passes = morl_config.get("update_passes")
  if update_passes is not None and update_passes > 0 and (
      not capabilities.extra_updates
    ):
    raise ValueError(
      f"`update_passes > 0` requires `extra_updates`, which {policy_name} "
      "does not have"
    )


class MORLDGenerator(MORLAlgorithmGenerator):
  def __init__(
      self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")
    ) -> None:
    super().__init__(logger)
    self.algo = "MORLD"
    self._algo_init_keys = [
      "delta_adapt",
      "device",
      "evaluation_mode",
      "exchange_every",
      "gamma",
      "greedy_eval",
      "ideal_point",
      "neighborhood_size",
      "policy_args",
      "policy_name",
      "pop_size",
      "scalarization_method",
      "seed",
      "shared_buffer",
      "transfer",
      "update_passes",
      "weight_adaptation_method",
      "weight_init_method"
    ]
    # learner-specific names of the RL4CC training keys (`capacity` refers
    # to `replay_buffer_config`)
    sac_keys = {
      "lr": ["policy_lr", "q_lr"],
      "hiddens": ["net_arch"],
      "batch_size": ["batch_size"],
      "tau": ["tau"],
      "target_network_update_freq": ["target_net_freq"],
      "target_net_update_freq": ["target_net_freq"],
      "num_steps_sampled_before_learning_starts": ["learning_starts"],
      "capacity": ["buffer_size"]
    }
    self._policy_keys = {
      "MOSAC": sac_keys,
      "MOSACDiscrete": sac_keys,
      "EUPG": {
        "lr": ["learning_rate"],
        "hiddens": ["net_arch"],
        "capacity": ["buffer_size"]
      }
    }
    # single-objective Ray RLlib learners, configured by the corresponding
    # RL4CC generators on the scalarized rewards
    self._ray_learners = list(ray_capabilities_table)
    # generate default algorithm configuration
    self.generate_default_config()

  def convert_evaluation_parameters(
      self, all_params: dict, env_config: dict, eval_interval: int
    ):
    eval_config = {}
    if "evaluation" in all_params:
      eval_config = deepcopy(all_params["evaluation"])
    else:
      all_params["evaluation"] = {}
    # evaluation interval
    if eval_interval is not None and not np.isinf(eval_interval):
      all_params["evaluation"]["eval_freq"] = eval_interval * all_params[
        "total_timesteps"
      ]
    # env config for evaluation
    eval_env_config = deepcopy(env_config)
    if "evaluation_config" in eval_config:
      eval_env_config.update(eval_config["evaluation_config"])
    all_params["evaluation"]["evaluation_config"] = eval_env_config
    # number of workers
    if eval_config.pop("evaluation_num_workers", 1) != 1:
      raise ValueError(
        "MORL algorithms currently support only a single rollout worker"
      )
    # duration
    unit = eval_config.pop("evaluation_duration_unit", "episodes")
    if "evaluation_duration_per_worker" in eval_config:
      duration = eval_config.pop(
        "evaluation_duration_per_worker"
      )
      if unit == "timesteps":
        nspe = _compute_num_steps_per_episode(env_config)
        all_params["evaluation"]["num_eval_episodes_for_front"] = int(
          np.ceil(duration/nspe)
        )
      elif unit == "episodes":
        all_params["evaluation"]["num_eval_episodes_for_front"] = duration
      else:
        raise ValueError(f"ERROR: invalid `evaluation_duration_unit` {unit}")
    else:
      all_params["evaluation"]["num_eval_episodes_for_front"] = 5
    # all additional evaluation parameters
    for k, v in eval_config.items():
      all_params["evaluation"][k] = v
    # add default values
    if "num_eval_weights_for_front" not in all_params["evaluation"]:
      all_params["evaluation"]["num_eval_weights_for_front"] = 100
    if "num_eval_weights_for_eval" not in all_params["evaluation"]:
      all_params["evaluation"]["num_eval_weights_for_eval"] = 50

  def convert_exploration_parameters(self, all_params: dict):
    """
    Defines the appropriate parameters related to exploration behavior
    """
    # MORL/D relies on the exploration strategy of the underlying
    # single-objective policies (e.g., entropy regularization in MOSAC,
    # stochastic policy in EUPG); Ray learners receive the exploration
    # parameters unchanged
    exploration = all_params.pop("exploration", {})
    if self._policy_name(all_params) in self._ray_learners:
      self._ray_learner_config(all_params)["exploration"] = exploration

  def convert_rollout_parameters(self, all_params: dict, env_config: dict):
    """
    Defines the appropriate parameters related to the definition and
    behavior of rollout workers, according to the provided keys
    """
    rollout_params = all_params.pop("rollouts", {})
    if rollout_params.get("num_rollout_workers", 1) != 1:
      raise ValueError(
        "MORL algorithms currently support only a single rollout worker"
      )
    # -- counting timesteps
    duration_unit = rollout_params.get("duration_unit", "timesteps")
    if duration_unit == "timesteps":
      all_params["total_timesteps"] = rollout_params["duration_per_worker"]
    # -- couting whole episodes
    elif duration_unit == "episodes":
      all_params["total_episodes"] = rollout_params["duration_per_worker"]
      nspe = _compute_num_steps_per_episode(env_config)
      all_params["total_timesteps"] = nspe * all_params["total_episodes"]
    else:
      raise ValueError(f"Unsupported `duration_unit`: {duration_unit}")

  def convert_training_parameters(self, all_params: dict):
    """
    Defines the appropriate parameters related to the definition and
    behavior of the policy training algorithm, according to the provided keys
    """
    # the networks are transferred among learners with `transfer = true`
    if "sharing_mechanism" in all_params.get("training", {}):
      raise ValueError(
        "`sharing_mechanism` is not supported: use `transfer` instead"
      )
    policy_name = self._policy_name(all_params)
    if policy_name in self._ray_learners:
      self._convert_ray_training_parameters(all_params)
      return
    training_params = all_params.pop("training", {})
    # learner-specific keys (MOSAC and MOSACDiscrete share the same keys)
    if policy_name not in self._policy_keys:
      raise ValueError(f"Unsupported `policy_name`: {policy_name}")
    policy_keys = self._policy_keys[policy_name]
    all_rl4cc_keys = set().union(*self._policy_keys.values())
    for k, v in training_params.items():
      # policy arguments are merged with those derived from other keys
      if k == "policy_args":
        all_params.setdefault("policy_args", {}).update(v)
      elif k in self._algo_init_keys:
        all_params[k] = v
      else:
        # replay buffer
        if k == "replay_buffer_config":
          if "capacity" not in v:
            continue
          k, v = "capacity", int(v["capacity"])
        # learning rate, network architecture, target network, etc.
        if k in policy_keys:
          for name in policy_keys[k]:
            all_params.setdefault("policy_args", {})[name] = v
        elif k in all_rl4cc_keys:
          self.logger.warn(
            f"`{k}` is not supported by {policy_name} and will be ignored"
          )
        # reference points
        elif k == "ref_point":
          all_params["ref_point"] = np.array(v)
        else:
          self.logger.warn(
            f"`{k}` is not a MORL/D parameter and will be ignored"
          )

  def _convert_ray_training_parameters(self, all_params: dict):
    """
    Defines the MORL/D parameters and the configuration of the Ray learners,
    which receive all the training keys not related to MORL/D
    """
    training_params = all_params.pop("training", {})
    ray_training = {}
    for k, v in training_params.items():
      if k == "policy_args":
        learner_config = v.pop("learner_config", {})
        all_params.setdefault("policy_args", {}).update(v)
        for section, params in learner_config.items():
          self._ray_learner_config(all_params).setdefault(
            section, {}
          ).update(params)
      elif k in self._algo_init_keys:
        all_params[k] = v
      elif k == "ref_point":
        all_params["ref_point"] = np.array(v)
      else:
        ray_training[k] = v
    # keys explicitly defined in `policy_args` have priority
    learner_training = self._ray_learner_config(all_params).setdefault(
      "training", {}
    )
    for k, v in ray_training.items():
      learner_training.setdefault(k, v)

  def _policy_name(self, all_params: dict) -> str:
    return all_params.get("training", {}).get(
      "policy_name", all_params.get("policy_name", "MOSAC")
    )

  def _ray_learner_config(self, all_params: dict) -> dict:
    return all_params.setdefault("policy_args", {}).setdefault(
      "learner_config", {}
    )

  def generate(
      self,
      env_config: dict,
      learner_config: dict = None,
      exp_logdir: str = None,
      eval_interval: int = None,
      **kwargs
    ):
    """
    Generates the `RL4CCMORLD` algorithm considering the provided
    environment and configuration dictionaries
    """
    # process configuration parameters
    morl_config, all_params = self.process_config_parameters(
      learner_config, env_config, eval_interval
    )
    # make environment
    env, eval_env = self.make_env(
      env_config,
      all_params.get("evaluation", {}).get("evaluation_config"),
      exp_logdir
    )
    # default MORL/D learner (MOSAC, or its discrete version)
    policy_name = morl_config.setdefault(
      "policy_name", default_policy_name(env.action_space)
    )
    # the MORL/D components must be supported by the learner
    validate_capabilities(
      policy_name, learner_capabilities(policy_name), morl_config
    )
    # Ray learners build their own (scalarized) copy of the environment
    if morl_config.get("policy_name") in self._ray_learners:
      morl_config["policy_args"]["env_config"] = {
        **deepcopy(env_config), "exp_logdir": exp_logdir
      }
      # with PSA or a shared buffer, the off-policy learners store the
      # vector rewards and scalarize them with the current weights
      if not learner_capabilities(policy_name).on_policy and (
          morl_config.get("shared_buffer", False) or
          morl_config.get("weight_adaptation_method") == "PSA"
        ):
        morl_config["policy_args"]["vector_buffer"] = True
    # generate algorithm
    expname = self.algo if exp_logdir is None else os.path.basename(exp_logdir)
    algo = RL4CCMORLD(
      env,
      eval_env = eval_env,
      **morl_config,
      log = True if "debugging" not in all_params else all_params.pop(
        "debugging", {"logger_config": {"wandb_log": True}}
      ).get(
        "logger_config", {"wandb_log": True}
      ).get(
        "wandb_log", True
      ),
      project_name = self.algo,
      experiment_name = expname
    )
    algo.eval_params = deepcopy(all_params.get("evaluation", {}))
    # Ray learners sample whole batches of experience, so that each exchange
    # exceeds `exchange_every` if it is not a multiple of the batch size
    if policy_name in self._ray_learners:
      config = algo.population[0].algo.config
      batch = config.train_batch_size if policy_name == "PPO" else (
        config.get_rollout_fragment_length() * config.num_envs_per_worker
      )
      if algo.exchange_every % batch != 0:
        self.logger.warn(
          f"`exchange_every` ({algo.exchange_every}) is not a multiple of "
          f"the {policy_name} sampling batch ({batch}): each exchange "
          f"samples {int(np.ceil(algo.exchange_every / batch)) * batch} "
          "timesteps"
        )
    return algo, eval_env, all_params

  def generate_default_config(self):
    env = self.make_env(
      {
        "env_name": "BaseMultiObjectiveEnvironment",
        "min_time": 0,
        "max_time": 0,
        "time_step": 0
      },
      None,
      None
    )[0]
    algo = RL4CCMORLD(env, policy_name = "MOSACDiscrete", log = False)
    self.base_algo_config = (algo, env, {})
