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
from RL4CC.utilities.generators import _compute_num_steps_per_episode
from RL4CC.algorithms.generators import MORLAlgorithmGenerator
from RL4CC.log_and_report.rl4cc_logger import Logger

from morl_baselines.common.evaluation import seed_everything
from morl_baselines.multi_policy.morld.morld import MORLD
from morl_baselines.single_policy.esr.eupg import EUPG
from morl_baselines.single_policy.ser.mosac_continuous_action import MOSAC
from morl_baselines.single_policy.ser.mosac_discrete_action import (
  MOSACDiscrete
)
from gymnasium.spaces import Discrete
from contextlib import contextmanager
from functools import partial
from copy import deepcopy
import numpy as np
import weakref
import torch
import wandb
import os


def _stop_policies(policies: list):
  """
  Stops the Ray learners among the given (wrapped) policies
  """
  for policy in policies:
    stop = getattr(policy, "stop", None)
    if stop is not None:
      stop()


class RL4CCMORLD(MORLD):
  """
  Thin wrapper around `MORL-Baselines::MORLD` exposing the interface
  expected by `MORLAlgorithmBackend` (the same provided by `Envelope`)
  """
  def __init__(self, env, eval_env = None, greedy_eval: bool = True, **kwargs):
    # `get_config` is called by the parent constructor
    self.greedy_eval = greedy_eval
    # MORL-Baselines seeds only its own numpy generators: torch (network
    # initialization and action sampling) and the action space (random
    # actions before learning starts) must be seeded explicitly
    seed = kwargs.get("seed", 42)
    seed_everything(seed)
    env.action_space.seed(seed)
    super().__init__(env, **kwargs)
    self.eval_env = eval_env
    # the backend calls `close_wandb` only when logging is enabled: otherwise,
    # the Ray learners are stopped when the algorithm is garbage collected or
    # the interpreter exits (the finalizer runs at most once)
    self._stop_learners = weakref.finalize(
      self, _stop_policies, [p.wrapped for p in self.population]
    )
    # evaluation parameters used during training (set by the generator,
    # since the backend does not pass them to `train`)
    self.eval_params = {}
    # EUPG scalarizes batches of rewards with its own weights
    for p in self.population:
      if isinstance(p.wrapped, EUPG):
        p.wrapped.scalarization = self._batch_scalarization(p.wrapped)

  def _batch_scalarization(self, policy):
    """
    Returns the MORL/D scalarization function applied to (batches of)
    rewards, using the current weights of `policy` by default
    """
    scalarize = (
      np.dot if self.scalarization_method == "ws" else self.scalarization
    )
    def batch_scalarization(reward, weights = None):
      weights = policy.weights if weights is None else weights
      reward = torch.as_tensor(reward).float()
      values = [
        scalarize(r, weights) for r in reward.reshape(
          -1, reward.shape[-1]
        ).cpu().numpy()
      ]
      if reward.dim() == 1:
        return float(values[0])
      return torch.as_tensor(np.array(values)).float().to(reward.device)
    return batch_scalarization

  def _closest_policy(self, w):
    """
    Returns the population member whose weights are closest to `w`
    """
    if w is None:
      return self.population[0]
    w = np.asarray(w, dtype = np.float32)
    distances = [np.linalg.norm(p.weights - w) for p in self.population]
    return self.population[int(np.argmin(distances))]

  def _archive_policy(self, w):
    """
    Returns the policy of the Pareto archive (the output of MORL/D) with
    the highest utility for `w`, according to its archived evaluation;
    the closest population member is returned while the archive is empty
    """
    if w is None or len(self.archive.individuals) == 0:
      return self._closest_policy(w)
    w = np.asarray(w, dtype = np.float32)
    utilities = [self.scalarization(e, w) for e in self.archive.evaluations]
    return self.archive.individuals[int(np.argmax(utilities))]

  @contextmanager
  def _loaded(self, policy):
    """
    Yields the wrapped `policy` ready to act (snapshots of Ray learners
    store only the network parameters, which are temporarily loaded in the
    closest population member)

    Temporarily overwrites the closest population member; not re-entrant
    """
    if getattr(policy.wrapped, "algo", True) is not None:
      yield policy.wrapped
      return
    host = self._closest_policy(policy.weights).wrapped
    host_state = host.get_save_dict()
    host.load(policy.wrapped.get_save_dict())
    try:
      yield host
    finally:
      host.load(host_state)

  def _single_action_policy(self, w):
    """
    Returns the archive policy for `w` to compute single actions (ESR
    policies are conditioned on the accrued reward, which is not available)
    """
    if self.evaluation_mode == "esr":
      raise NotImplementedError(
        "Single actions are not supported with `evaluation_mode = esr`"
      )
    return self._loaded(self._archive_policy(w))

  @staticmethod
  def _greedy_action(policy):
    """
    Returns a function selecting the most probable action of `policy`
    (MORL/D policies sample their actions by default); policies without a
    known deterministic mode keep their own `eval` method
    """
    def greedy(obs, w = None, **kwargs):
      obs = torch.as_tensor(obs).float().to(policy.device)
      with torch.no_grad():
        # reward-conditioned policies receive the accrued reward as `w`
        if isinstance(policy, EUPG):
          w = torch.as_tensor(w).float().to(policy.device)
          probs = policy.net(obs, w)
        else:
          probs = policy.actor(obs.unsqueeze(0))
      return probs.argmax(dim = 1)[0].cpu().numpy()
    def mean_action(obs, w = None, **kwargs):
      obs = torch.as_tensor(obs).float().to(policy.device).unsqueeze(0)
      with torch.no_grad():
        mean, _ = policy.actor(obs)
        mean = torch.tanh(mean) * policy.actor.action_scale + \
          policy.actor.action_bias
      return mean[0].cpu().numpy()
    if isinstance(policy, (EUPG, MOSACDiscrete)):
      return greedy
    if isinstance(policy, MOSAC):
      return mean_action
    return policy.eval

  def _MORLD__eval_policy(self, policy, *args, **kwargs):
    """
    Evaluates a population member with the same action selection used by
    `policy_eval`, so that the Pareto archive stores the returns of the
    policies as they are executed; each `policy_eval` call of the learner
    runs `num_episodes_per_policy_eval` episodes, if specified
    """
    if self.greedy_eval:
      policy.wrapped.eval = self._greedy_action(policy.wrapped)
    if self._policy_eval_episodes is not None:
      policy.wrapped.policy_eval = partial(
        policy.wrapped.policy_eval, num_episodes = self._policy_eval_episodes
      )
    try:
      return super()._MORLD__eval_policy(policy, *args, **kwargs)
    finally:
      policy.wrapped.__dict__.pop("eval", None)
      policy.wrapped.__dict__.pop("policy_eval", None)

  def _MORLD__eval_all_policies(self, *args, **kwargs):
    """
    Evaluates all policies, skipping the evaluation at the beginning of
    `train` if the population has already been evaluated
    """
    if getattr(self, "_skip_next_eval", False):
      self._skip_next_eval = False
      return []
    return super()._MORLD__eval_all_policies(*args, **kwargs)

  def _MORLD__select_candidate(self):
    """
    Selects the policy to train, shortening the last exchange so that the
    timesteps performed by `train` do not exceed the given budget
    """
    self.exchange_every = min(
      self.exchange_every, self._target_step - self.global_step
    )
    return super()._MORLD__select_candidate()

  def train(
      self,
      eval_env = None,
      total_timesteps: int = 0,
      ref_point: np.ndarray = None,
      **kwargs
    ):
    """
    Trains the population for `total_timesteps` additional timesteps (the
    backend calls this method once per iteration)
    """
    eval_env = self.eval_env if eval_env is None else eval_env
    eval_params = kwargs.get("evaluation", self.eval_params)
    # episodes of each learner evaluation (the learner default if None)
    self._policy_eval_episodes = eval_params.get(
      "num_episodes_per_policy_eval"
    )
    # the population has already been evaluated at the end of the previous
    # iteration (MORL/D evaluates it at the beginning of every `train`)
    self._skip_next_eval = self.global_step > 0
    # environments and logger must stay open across iterations
    closing_methods = (
      (self.env, "close"), (eval_env, "close"), (self, "close_wandb")
    )
    original_methods = [getattr(o, m) for o, m in closing_methods]
    for o, m in closing_methods:
      setattr(o, m, lambda: None)
    # the last exchange may be shortened (see `_MORLD__select_candidate`)
    exchange_every = self.exchange_every
    self._target_step = self.global_step + total_timesteps
    try:
      super().train(
        total_timesteps = self._target_step,
        eval_env = eval_env,
        ref_point = ref_point,
        known_pareto_front = eval_params.get("known_pareto_front"),
        num_eval_episodes_for_front = eval_params.get(
          "num_eval_episodes_for_front", 5
        ),
        num_eval_weights_for_eval = eval_params.get(
          "num_eval_weights_for_eval", 50
        ),
        checkpoints = False
      )
    finally:
      self.exchange_every = exchange_every
      for (o, m), original in zip(closing_methods, original_methods):
        setattr(o, m, original)

  def save(
      self,
      save_dir: str = "weights/",
      filename: str = None,
      save_replay_buffer: bool = True
    ):
    """
    Saves the population and the Pareto archive, together with the number
    of timesteps performed so far
    """
    super().save(
      save_dir = save_dir,
      filename = filename,
      save_replay_buffer = save_replay_buffer
    )
    path = os.path.join(
      save_dir, ("morld_save" if filename is None else filename) + ".tar"
    )
    params = torch.load(path, weights_only = False)
    params["global_step"] = self.global_step
    torch.save(params, path)

  def load(self, path: str, load_replay_buffer: bool = True):
    """
    Loads the population and the Pareto archive, together with the number
    of timesteps performed so far
    """
    super().load(path, load_replay_buffer = load_replay_buffer)
    params = torch.load(path, map_location = self.device, weights_only = False)
    # checkpoints without `global_step` restart counting from 0
    self.global_step = params.get("global_step", 0)

  def close_wandb(self):
    """
    Stops the Ray learners of the population and closes the wandb run (the
    backend calls this method when the experiment ends)
    """
    self._stop_learners()
    if self.log:
      super().close_wandb()

  def register_additional_config(self, conf: dict = {}):
    """
    Registers additional config parameters to wandb (`total_timesteps`
    changes at every iteration)
    """
    wandb.config.update(conf, allow_val_change = True)

  def policy_eval(
      self,
      eval_env,
      num_episodes: int = 5,
      scalarization = np.dot,
      weights: np.ndarray = None,
      log: bool = False
    ):
    """
    Evaluates the archive policy with the highest utility for `weights`
    """
    with self._loaded(self._archive_policy(weights)) as policy:
      if self.greedy_eval:
        policy.eval = self._greedy_action(policy)
      try:
        # ESR policies are evaluated one episode at a time
        if self.evaluation_mode == "esr":
          res = [
            policy.policy_eval_esr(
              eval_env,
              scalarization = scalarization,
              weights = weights,
              log = log
            ) for _ in range(num_episodes)
          ]
          return tuple(np.mean(r, axis = 0) for r in zip(*res))
        return policy.policy_eval(
          eval_env,
          num_episodes = num_episodes,
          scalarization = scalarization,
          weights = weights,
          log = log
        )
      finally:
        policy.__dict__.pop("eval", None)

  def act(self, obs: torch.Tensor, w: torch.Tensor):
    """
    Returns the action selected by the archive policy for `w`
    """
    obs = obs.detach().cpu().numpy()
    w = w.detach().cpu().numpy()
    with self._single_action_policy(w) as policy:
      if self.greedy_eval:
        return self._greedy_action(policy)(obs, w)
      return policy.eval(obs, w)

  def max_action(self, obs: torch.Tensor, w: torch.Tensor):
    """
    Returns the most probable action of the archive policy for `w`
    """
    w = w.detach().cpu().numpy()
    with self._single_action_policy(w) as policy:
      return self._greedy_action(policy)(obs.detach().cpu().numpy(), w)

  def get_config(self) -> dict:
    """
    Returns the algorithm configuration (the environment may not be
    registered in gymnasium, and devices are not JSON serializable)
    """
    spec = self.env.unwrapped.spec
    config = {
      "env_id": spec.id if spec is not None else type(
        self.env.unwrapped
      ).__name__,
      "scalarization_method": self.scalarization_method,
      "evaluation_mode": self.evaluation_mode,
      "gamma": self.gamma,
      "pop_size": self.pop_size,
      "exchange_every": self.exchange_every,
      "neighborhood_size": self.neighborhood_size,
      "shared_buffer": self.shared_buffer,
      "update_passes": self.update_passes,
      "transfer": self.transfer,
      "weight_init_method": self.weight_init_method,
      "weight_adapt_method": self.weight_adaptation_method,
      "delta_adapt": self.delta,
      "project_name": self.project_name,
      "experiment_name": self.experiment_name,
      "seed": self.seed,
      "log": self.log,
      "device": self.device,
      "policy_name": self.policy_name,
      "greedy_eval": self.greedy_eval,
      **self.population[0].wrapped.get_config(),
      **self.policy_args
    }
    config["device"] = str(config["device"])
    return config

class MORLDGenerator(MORLAlgorithmGenerator):
  def __init__(
      self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")
    ) -> None:
    super().__init__(logger)
    self.algo = "MORLD"
    self._algo_init_keys = [
      "device",
      "evaluation_mode",
      "exchange_every",
      "gamma",
      "greedy_eval",
      "neighborhood_size",
      "policy_args",
      "policy_name",
      "pop_size",
      "scalarization_method",
      "seed",
      "shared_buffer",
      "sharing_mechanism",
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
    self._ray_learners = ["DQN", "PPO", "SAC"]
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
    policy_name = self._policy_name(all_params)
    if policy_name in self._ray_learners:
      self._convert_ray_training_parameters(all_params)
      return
    training_params = all_params.pop("training", {})
    # learner-specific keys (MOSAC is the default MORL/D learner)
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
          all_params[k] = v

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
    # the reward vector is scalarized inside the learner environment, and
    # experience cannot be shared among Ray learners
    if all_params.get("scalarization_method", "ws") != "ws":
      raise ValueError("Ray learners support only `scalarization_method = ws`")
    if all_params.get("shared_buffer", False):
      raise ValueError("Ray learners do not support `shared_buffer`")
    if all_params.get("evaluation_mode", "ser") != "ser":
      raise ValueError("Ray learners support only `evaluation_mode = ser`")
    # policy networks cannot be copied among Ray learners
    if "transfer" in all_params.get("sharing_mechanism", []):
      raise ValueError("Ray learners do not support `transfer`")
    # the replay buffers are not accessible, so that the members are not
    # improved with the experience of the others (`update_passes`)
    if all_params.get("update_passes", 0) > 0:
      self.logger.warn("`update_passes` has no effect with Ray learners")
    # off-policy replay buffers store the rewards scalarized with the
    # weights used when they were collected
    if all_params.get("weight_adaptation_method") == "PSA" and all_params.get(
        "policy_name"
      ) in ["DQN", "SAC"]:
      raise ValueError(
        "Off-policy Ray learners do not support "
        "`weight_adaptation_method = PSA`"
      )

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
    Generates the `MORL-Baselines::MORLD` algorith considering the provided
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
    # discrete action spaces require the discrete version of the default
    # MORL/D learner (MOSAC)
    if "policy_name" not in morl_config and isinstance(
        env.action_space, Discrete
      ):
      morl_config["policy_name"] = "MOSACDiscrete"
    # Ray learners build their own (scalarized) copy of the environment
    if morl_config.get("policy_name") in self._ray_learners:
      morl_config["policy_args"]["env_config"] = deepcopy(env_config)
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
    policy_name = morl_config.get("policy_name")
    if policy_name in self._ray_learners:
      config = algo.population[0].wrapped.algo.config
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
