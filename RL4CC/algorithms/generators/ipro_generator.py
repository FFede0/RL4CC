"""Configuration and environment boundary for native IPRO."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from importlib import metadata
from inspect import signature
import random

import gymnasium as gym
import mo_gymnasium as mo
import morl_baselines
import numpy as np
import torch
from morl_baselines.multi_policy.ipro.ipro import IPRO
from morl_baselines.multi_policy.ipro.ipro_2d import IPRO2D

from RL4CC.algorithms.generators.morl_algorithm_generatory import MORLAlgorithmGenerator


def _check_native_version():
  required = "1.3.0+ipro.1"
  imported = getattr(morl_baselines, "__version__", None)
  try:
    installed = metadata.version("morl-baselines")
  except metadata.PackageNotFoundError:
    installed = "unavailable"
    if imported == required:
      return  # Source checkouts can lack distribution metadata.
  if imported != required or installed != required:
    raise RuntimeError(
      f"IPRO requires morl-baselines=={required}, imported version {imported!r}, "
      f"distribution version {installed!r}. Install the pinned native revision "
      "from docs/ipro_integration/architecture_a.md."
    )


class _PolicySnapshots:
  """Only copy the subsolution. Native PPO continues updating its live network."""

  def _snapshot(self, solution):
    value, policy = solution
    saved = deepcopy(policy).cpu()
    saved.ipro_preference = self.agent.pref.detach().cpu().clone()
    return value, saved

  def linear_train(self, *args, **kwargs):
    return self._snapshot(super().linear_train(*args, **kwargs))

  def oracle_train(self, *args, **kwargs):
    return self._snapshot(super().oracle_train(*args, **kwargs))


class _IPRO2D(_PolicySnapshots, IPRO2D):
  pass


class _IPRO(_PolicySnapshots, IPRO):
  pass


class CountSteps(gym.Wrapper):
  """Count actual transitions, excluding vector autoresets."""
  steps = 0

  def step(self, action):
    transition = self.env.step(action)
    self.steps += 1
    if np.shape(transition[1]) != self.unwrapped.reward_space.shape:
      raise ValueError("Reward vector does not match reward_space")
    return transition


class IPROGenerator(MORLAlgorithmGenerator):
  outer = {"direction", "offset", "tolerance", "max_iterations", "update_freq",
           "reset_agent", "aug", "scale", "seed", "device"}
  oracle = {"learning_rate", "num_steps", "anneal_lr", "gamma", "gae_lambda",
            "num_minibatches", "update_epochs", "norm_adv", "clip_coef",
            "clip_vloss", "ent_coef", "vf_coef", "max_grad_norm", "target_kl",
            "mc_k"}

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.algo = "IPRO"
    self._algo_init_keys = self.outer | self.oracle | {"iter_total_timesteps"}
    # Describe native defaults without creating a second agent or seeding RNGs.
    self.base_algo_config = {
      "morl_init_config": {k: v.default for k, v in signature(IPRO2D).parameters.items()
                           if k in self._algo_init_keys},
      "morl_train_config": {"deterministic": False, "ref_point": None}
    }

  def to_dict(self, generator_output):
    if generator_output is self.base_algo_config:
      return self.base_algo_config
    result = super().to_dict(generator_output)
    algo = generator_output[0]
    result["morl_init_config"].update({
      key: getattr(algo, key) for key in self.outer if hasattr(algo, key)
    })
    result["morl_init_config"]["device"] = str(algo.device)
    result["morl_init_config"]["max_iterations"] = (
      None if np.isinf(algo.max_iterations) else algo.max_iterations
    )
    result["morl_init_config"].update({
      key: getattr(algo.agent, key) for key in self.oracle if hasattr(algo.agent, key)
    })
    result["morl_init_config"]["mc_k"] = len(algo.agent.init_obs)
    result["morl_init_config"]["iter_total_timesteps"] = algo.agent.total_timesteps
    return result

  def convert_exploration_parameters(self, params):
    if params.pop("exploration", {}):
      raise ValueError("Configure NLMOPPO exploration via training.oracle.ent_coef")

  def convert_rollout_parameters(self, params, env_config):
    rollout = params.pop("rollouts", {})
    if (rollout.pop("num_rollout_workers", 1) != 1 or
        rollout.pop("duration_unit", "timesteps") != "timesteps"):
      raise ValueError("IPRO requires one worker and timestep budgets")
    params["iter_total_timesteps"] = rollout.pop("duration_per_worker", None)
    if rollout:
      raise ValueError(f"Unknown IPRO rollouts keys: {list(rollout)}")

  def convert_training_parameters(self, params):
    training = params.pop("training", {})
    oracle = training.pop("oracle", {})
    unknown = (training.keys() - self.outer - {"ref_point"}) | (oracle.keys() - self.oracle)
    if unknown:
      raise ValueError(f"Unknown or misplaced IPRO training keys: {sorted(unknown)}")
    params.update(training, **oracle)
    for key in ("reset_agent", "anneal_lr", "norm_adv", "clip_vloss"):
      if key in params and type(params[key]) is not bool:
        raise ValueError(f"{key} must be boolean")
    numeric = {"gamma", "gae_lambda", "tolerance", "offset", "learning_rate",
               "scale", "aug", "clip_coef", "ent_coef", "vf_coef", "max_grad_norm"}
    if params.get("target_kl") is not None:
      numeric.add("target_kl")
    for key in numeric & params.keys():
      if type(params[key]) not in (int, float) or not np.isfinite(params[key]):
        raise ValueError(f"{key} must be a finite number")
    for key in ("gamma", "gae_lambda", "tolerance"):
      if key in params and not 0 <= params[key] <= 1:
        raise ValueError(f"{key} must be between zero and one")
    for key in ("offset", "learning_rate", "scale"):
      if key in params and not 0 < params[key] < np.inf:
        raise ValueError(f"{key} must be finite and positive")
    if params.get("direction", "maximize") not in ("maximize", "minimize"):
      raise ValueError("direction must be maximize or minimize")
    if type(params.get("seed", 1)) is not int or not 0 <= params.get("seed", 1) < 2**32:
      raise ValueError("seed must be an unsigned 32-bit integer")
    for key, default in (("iter_total_timesteps", None), ("num_steps", 128),
                         ("num_minibatches", 4), ("mc_k", 32), ("update_epochs", 4),
                         ("update_freq", 1), ("max_iterations", 1)):
      value = params.get(key, default)
      if type(value) is not int or value <= 0:
        name = "rollouts.duration_per_worker" if key == "iter_total_timesteps" else key
        raise ValueError(f"{name} must be a positive integer")
    steps, batches = params.get("num_steps", 128), params.get("num_minibatches", 4)
    if params["iter_total_timesteps"] % steps or steps % batches:
      raise ValueError("duration_per_worker must divide into full num_steps rollouts and minibatches")
    if params.get("norm_adv", True) and steps // batches < 2:
      raise ValueError("norm_adv requires at least two samples per minibatch")

  def convert_evaluation_parameters(self, params, env_config, eval_interval):
    evaluation = params.pop("evaluation", {})
    params["deterministic"] = evaluation.pop("deterministic", False)
    params["evaluation"] = evaluation.pop("evaluation_config", {})
    if not isinstance(params["evaluation"], dict):
      raise ValueError("evaluation_config must be an object")
    if evaluation or type(params["deterministic"]) is not bool:
      raise ValueError("IPRO evaluation supports boolean deterministic and evaluation_config only")

  @contextmanager
  def random_state(self, state, seed=None):
    """Continue the construction RNG stream during training, isolated from callers."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
      devices = state["devices"]
      with torch.random.fork_rng(devices=devices):
        if seed is not None:
          random.seed(seed)
          np.random.seed(seed)
          torch.random.default_generator.manual_seed(seed)
          for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        else:
          py, numpy, cpu, cuda = state["rng"]
          random.setstate(py)
          np.random.set_state(numpy)
          torch.set_rng_state(cpu)
          for index in devices:
            torch.cuda.set_rng_state(cuda[index], index)
        yield
        if seed is not None:
          state["rng"] = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                          {i: torch.cuda.get_rng_state(i) for i in devices})
    finally:
      random.setstate(python_state)
      np.random.set_state(numpy_state)

  def generate(self, env_config, learner_config=None, exp_logdir=None,
               eval_interval=None, **kwargs):
    _check_native_version()
    if not env_config.get("env_name"):
      raise ValueError("IPRO requires env_name")
    if not learner_config or kwargs.get("multiagent") or "agents" in env_config:
      raise ValueError("IPRO requires single-agent learner configuration with rollouts")
    for section, value in learner_config.items():
      if not isinstance(value, dict):
        raise ValueError(f"{section} must be an object")
    if not isinstance(learner_config.get("training", {}).get("oracle", {}), dict):
      raise ValueError("training.oracle must be an object")
    unknown = learner_config.keys() - {"training", "rollouts", "evaluation", "exploration", "debugging"}
    if unknown:
      raise ValueError(f"Unknown IPRO sections: {sorted(unknown)}")
    settings, args = self.process_config_parameters(learner_config, env_config, eval_interval)
    if args.pop("debugging", {}) not in ({}, {"logger_config": {"wandb_log": False}}):
      raise ValueError("IPRO supports local logging only. Set wandb_log to false")
    device = settings.get("device", "auto")
    if device == "auto":
      device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    state = {"devices": []}
    if device.type == "cuda":
      state["devices"] = [torch.cuda.current_device() if device.index is None else device.index]
    with self.random_state(state, settings.get("seed", 1)), ExitStack() as cleanup:
      eval_config = {**env_config, **args["evaluation"]}
      if eval_config["env_name"] != env_config["env_name"]:
        raise ValueError("IPRO requires the same environment for training and evaluation")
      if env_config["env_name"] == "BaseMultiObjectiveEnvironment":
        for config in (env_config, eval_config):
          if config.get("time_step", 0) <= 0:
            raise ValueError("BaseMultiObjectiveEnvironment requires a positive time_step")
      if "gym_kwargs" in env_config:
        def make(config):
          if config.keys() - {"env_name", "gym_kwargs"}:
            raise ValueError("Put benchmark environment options inside gym_kwargs")
          env = mo.make(config["env_name"], **config["gym_kwargs"])
          cleanup.callback(env.close)
          return env
        train, evaluation = make(env_config), make(eval_config)
      else:
        train, evaluation = self.make_env(env_config, eval_config, exp_logdir)
        cleanup.callback(train.close)
        cleanup.callback(evaluation.close)
      train, evaluation = CountSteps(train), CountSteps(evaluation)
      for env in (train, evaluation):
        reward = getattr(env.unwrapped, "reward_space", None)
        if (not isinstance(env.observation_space, gym.spaces.Box) or
            len(env.observation_space.shape) != 1 or
            not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.start or
            not isinstance(reward, gym.spaces.Box) or len(reward.shape) != 1 or reward.shape[0] < 2):
          raise ValueError("NLMOPPO requires flat Box observations, zero-based Discrete actions and vector rewards")
      dim = train.unwrapped.reward_space.shape[0]
      if (evaluation.unwrapped.reward_space.shape != (dim,) or
          evaluation.observation_space.shape != train.observation_space.shape or
          evaluation.action_space != train.action_space):
        raise ValueError("Incompatible IPRO training and evaluation spaces")
      ref = args.setdefault("ref_point", None)
      if ref is not None and (np.shape(ref) != (dim,) or not np.isfinite(np.asarray(ref, float)).all()):
        raise ValueError(f"ref_point requires {dim} finite values in environment order")
      if ref is not None:
        args["ref_point"] = np.asarray(ref, float).tolist()
      if dim == 2 and "update_freq" in settings:
        raise ValueError("update_freq is only available for general IPRO")
      vector = mo.wrappers.vector.MOSyncVectorEnv([lambda: train])
      vector.spec = train.spec
      cls = _IPRO2D if dim == 2 else _IPRO
      algo = cls(vector, log=False, **settings)
      algo.rl4cc_rng = state
      cleanup.pop_all()
      return algo, evaluation, args
