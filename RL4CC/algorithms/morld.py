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
from RL4CC.algorithms.morld_learners import BaselinesLearner, MORLDLearner
from RL4CC.algorithms.morld_ray_policy import RayLearner
from RL4CC.algorithms.morld_scalarization import scalarize

from morl_baselines.common.evaluation import (
  log_all_multi_policy_metrics, seed_everything
)
from morl_baselines.common.pareto import get_non_pareto_dominated_inds
from morl_baselines.common.utils import nearest_neighbors
from morl_baselines.common.weights import (
  equally_spaced_weights, random_weights
)
from typing import Callable, List
import numpy as np
import inspect
import weakref
import torch
import wandb
import time
import os


def _stop_learners(learners: List[MORLDLearner]):
  """
  Releases the resources of the given learners
  """
  for learner in learners:
    learner.stop()


class RL4CCMORLD:
  """
  MORL/D (Felten, Talbi and Danoy, 2024, Algorithm 3): a population of
  single-objective learners, each one optimizing the scalarization of the
  rewards with its own weights, whose non-dominated policies are collected
  in a Pareto archive

  Rewards are not normalized
  """
  def __init__(
      self,
      env,
      eval_env = None,
      policy_name: str = "MOSACDiscrete",
      policy_args: dict = {},
      pop_size: int = 6,
      exchange_every: int = 500,
      neighborhood_size: int = 1,
      shared_buffer: bool = False,
      update_passes: int = None,
      transfer: bool = False,
      weight_init_method: str = "uniform",
      weight_adaptation_method: str = None,
      delta_adapt: float = 0.1,
      scalarization_method: str = "ws",
      evaluation_mode: str = "ser",
      ideal_point: np.ndarray = None,
      gamma: float = 0.995,
      seed: int = 42,
      greedy_eval: bool = True,
      log: bool = True,
      project_name: str = "MORL-Baselines",
      experiment_name: str = "MORL-D",
      wandb_entity: str = None,
      device = "auto",
      learner_factory: Callable[..., MORLDLearner] = None
    ):
    if weight_init_method not in ("uniform", "random"):
      raise ValueError(f"Unsupported weight init method: {weight_init_method}")
    if weight_adaptation_method not in (None, "PSA"):
      raise ValueError(
        f"Unsupported weight adaptation method: {weight_adaptation_method}"
      )
    if delta_adapt <= 0:
      raise ValueError("`delta_adapt` must be positive")
    if evaluation_mode not in ("ser", "esr"):
      raise ValueError(f"Unsupported evaluation mode: {evaluation_mode}")
    if not 0 <= neighborhood_size < pop_size:
      raise ValueError("`neighborhood_size` must be in [0, pop_size)")
    self.env = env
    self.eval_env = eval_env
    self.policy_name = policy_name
    self.policy_args = policy_args
    # learners trained on the utility increments observe the accrued return
    self.utility_increment = policy_args.get("utility_increment", False)
    self.pop_size = pop_size
    self.exchange_every = exchange_every
    self.neighborhood_size = neighborhood_size
    self.shared_buffer = shared_buffer
    self.transfer = transfer
    self.weight_init_method = weight_init_method
    self.weight_adaptation_method = weight_adaptation_method
    self.delta_adapt = delta_adapt
    self.scalarization_method = scalarization_method
    self.evaluation_mode = evaluation_mode
    self.gamma = gamma
    self.seed = seed
    self.greedy_eval = greedy_eval
    self.log = log
    self.project_name = project_name
    self.experiment_name = f"{experiment_name}({policy_name})"
    self.device = torch.device(
      ("cuda" if torch.cuda.is_available() else "cpu")
      if device == "auto" else device
    )
    self.learner_factory = learner_factory
    self.reward_dim = env.unwrapped.reward_space.shape[0]
    # torch (network initialization and action sampling) and the action
    # space (random actions before learning starts) are seeded explicitly
    seed_everything(seed)
    env.action_space.seed(seed)
    self.np_random = np.random.default_rng(seed)
    # evaluation parameters used during training (set by the generator,
    # since the backend does not pass them to `train`)
    self.eval_params = {}
    # counters
    self.global_step = 0
    self.num_exchanges = 0
    self.current_member = 0
    # Algorithm 3, line 1
    self.weights = self._init_weights()
    self.ref_points = self._init_ref_points(ideal_point)
    self.population = self._init_population()
    # by default, the other members are updated only if they support it
    if update_passes is None:
      update_passes = (
        10 if self.population[0].capabilities.extra_updates else 0
      )
    self.update_passes = update_passes
    # Algorithm 3, line 5
    self._init_buffers()
    # Algorithm 3, line 4
    self._update_neighborhoods()
    # Pareto archive (copies of the members and their evaluations)
    self.archive_members = []
    self.archive_evaluations = []
    # the learners are stopped by `close_wandb`, when the algorithm is
    # garbage collected or when the interpreter exits (at most once)
    self._stop = weakref.finalize(self, _stop_learners, self.population)
    if self.log:
      self._setup_wandb(wandb_entity)

  # --------------------------------------------------------------------------
  # Algorithm 3, line 1
  # --------------------------------------------------------------------------
  def _init_weights(self) -> np.ndarray:
    """
    Returns `pop_size` weight vectors on the simplex, equally spaced
    (`uniform`) or sampled from a Dirichlet distribution (`random`)
    """
    if self.weight_init_method == "uniform":
      weights = equally_spaced_weights(
        self.reward_dim, self.pop_size, self.seed
      )
    else:
      weights = random_weights(
        self.reward_dim,
        n = self.pop_size,
        dist = "dirichlet",
        rng = self.np_random
      )
    return np.atleast_2d(np.array(weights, dtype = np.float32))

  def _init_ref_points(self, ideal_point: np.ndarray = None) -> np.ndarray:
    """
    Returns one reference point per member (used only by `tch`): the given
    ideal point, or the origin
    """
    if self.scalarization_method != "tch":
      return None
    if ideal_point is None:
      ideal_point = np.zeros(self.reward_dim)
    return np.tile(
      np.array(ideal_point, dtype = np.float32), (self.pop_size, 1)
    )

  def _init_population(self) -> List[MORLDLearner]:
    """
    Creates one learner for each weight vector
    """
    population = []
    for i, w in enumerate(self.weights):
      args = {
        "env": self.env,
        "weights": w.copy(),
        "scalarization_method": self.scalarization_method,
        "ref_point": (
          None if self.ref_points is None else self.ref_points[i].copy()
        ),
        "gamma": self.gamma,
        "seed": self.seed,
        "id": i,
        "log": self.log,
        "device": self.device,
        "parent_rng": self.np_random
      }
      if self.learner_factory is not None:
        population.append(self.learner_factory(**args))
      elif self.policy_name in BaselinesLearner.policies:
        population.append(
          BaselinesLearner(self.policy_name, **args, **self.policy_args)
        )
      else:
        population.append(
          RayLearner(self.policy_name, **args, **self.policy_args)
        )
    return population

  # --------------------------------------------------------------------------
  # Algorithm 3, line 5
  # --------------------------------------------------------------------------
  def _init_buffers(self):
    """
    With `shared_buffer`, all the members use the buffer of the first one
    (otherwise, each learner keeps its own buffer)
    """
    if self.shared_buffer:
      buffer = self.population[0].get_buffer()
      for learner in self.population:
        learner.set_buffer(buffer)

  # --------------------------------------------------------------------------
  # Algorithm 3, lines 2-3 and 11-12
  # --------------------------------------------------------------------------
  def _eval_episodes(self, learner: MORLDLearner) -> int:
    """
    Returns the number of episodes of each evaluation of `learner`: the
    archive point averages `num_eval_episodes_for_front` evaluations of
    `num_episodes_per_policy_eval` episodes (one with `esr`; the learner
    default if not given)
    """
    per_policy = self.eval_params.get("num_episodes_per_policy_eval")
    if self.evaluation_mode == "esr":
      per_policy = 1
    elif per_policy is None:
      policy = getattr(learner, "policy", None)
      policy_eval = getattr(policy, "policy_eval", None)
      per_policy = 1 if policy_eval is None else inspect.signature(
        policy_eval
      ).parameters["num_episodes"].default
    return self.eval_params.get("num_eval_episodes_for_front", 5) * per_policy

  def _evaluate_all(self, eval_env) -> List[np.ndarray]:
    """
    Returns the discounted vector return of every member
    """
    return [
      np.array(learner.evaluate(
        eval_env,
        learner.weights,
        num_episodes = self._eval_episodes(learner),
        greedy = self.greedy_eval
      )[3]) for learner in self.population
    ]

  @staticmethod
  def _non_dominated(evaluations: List[np.ndarray]) -> np.ndarray:
    """
    Returns a mask of the non-dominated evaluations (only the first copy
    of duplicated evaluations is kept)
    """
    if len(evaluations) < 2:
      return np.ones(len(evaluations), dtype = bool)
    return get_non_pareto_dominated_inds(
      np.array(evaluations), remove_duplicates = True
    )

  def _update_archive(self, evals: List[np.ndarray]):
    """
    Adds to the Pareto archive a copy of the members that are not
    dominated, removing the dominated copies
    """
    n = len(self.archive_evaluations)
    keep = self._non_dominated(self.archive_evaluations + list(evals))
    members = [m for m, k in zip(self.archive_members, keep[:n]) if k]
    evaluations = [e for e, k in zip(self.archive_evaluations, keep[:n]) if k]
    for learner, e, k in zip(self.population, evals, keep[n:]):
      if k:
        members.append(learner.snapshot())
        evaluations.append(np.array(e))
    self.archive_members = members
    self.archive_evaluations = evaluations

  def _evaluate_and_archive(
      self, eval_env, ref_point: np.ndarray
    ) -> List[np.ndarray]:
    """
    Evaluates the population, updates the Pareto archive and logs its
    metrics; returns the evaluations of the population
    """
    evals = self._evaluate_all(eval_env)
    self._update_archive(evals)
    if self.log:
      log_all_multi_policy_metrics(
        self.archive_evaluations,
        ref_point,
        self.reward_dim,
        self.global_step,
        n_sample_weights = self.eval_params.get(
          "num_eval_weights_for_eval", 50
        ),
        ref_front = self.eval_params.get("known_pareto_front")
      )
    return evals

  # --------------------------------------------------------------------------
  # Algorithm 3, lines 4, 7 and 14
  # --------------------------------------------------------------------------
  @staticmethod
  def _squared_distance(a: np.ndarray, b: np.ndarray) -> float:
    return np.sum(np.square(a - b))

  def _update_neighborhoods(self):
    """
    Computes the `neighborhood_size` closest members of each member
    """
    self.neighborhoods = [
      nearest_neighbors(
        n = self.neighborhood_size,
        current_weight = w,
        all_weights = self.weights,
        dist_metric = self._squared_distance
      ) for w in self.weights
    ]

  def _select(self) -> int:
    """
    Returns the index of the next member to train (turn by turn)
    """
    i = self.current_member
    self.current_member = (i + 1) % self.pop_size
    return i

  # --------------------------------------------------------------------------
  # Algorithm 3, line 10
  # --------------------------------------------------------------------------
  def _extra_updates(self, selected: int):
    """
    Performs `update_passes` updates of every other member whose buffer is
    not empty, without collecting new experience
    """
    for _ in range(self.update_passes):
      for i, learner in enumerate(self.population):
        if i != selected and len(learner.get_buffer()) > 0:
          learner.extra_update(self.global_step)

  # --------------------------------------------------------------------------
  # Algorithm 3, lines 13-14
  # --------------------------------------------------------------------------
  def _closest_non_dominated(self, evaluation: np.ndarray) -> np.ndarray:
    """
    Returns the archived evaluation closest to `evaluation`, ignoring the
    evaluations whose squared distance is at most 0.01 (the same policy,
    as in MORL-Baselines); None if there is no such evaluation
    """
    closest = None
    closest_distance = np.inf
    for e in self.archive_evaluations:
      distance = self._squared_distance(evaluation, e)
      if closest_distance > distance > 0.01:
        closest = e
        closest_distance = distance
    return closest

  def _adapt_weights_psa(self, evals: List[np.ndarray]):
    """
    Pareto simulated annealing (Czyzzak and Jaszkiewicz, 1998): the
    weights of each member are multiplied by `1 + delta_adapt` on the
    objectives where its evaluation is not worse than the closest
    non-dominated one, divided by `1 + delta_adapt` on the others, and
    normalized to sum to 1
    """
    weights = self.weights.astype(np.float64)
    for i, e in enumerate(evals):
      closest = self._closest_non_dominated(e)
      if closest is not None:
        weights[i] *= np.where(
          e >= closest, 1 + self.delta_adapt, 1 / (1 + self.delta_adapt)
        )
    self.weights = (weights / weights.sum(axis = 1, keepdims = True)).astype(
      np.float32
    )

  def _adapt_ref_points(self):
    """
    Moves the reference point of every member to the componentwise maximum
    of its current value and of the archived evaluations
    """
    best = np.max(np.array(self.archive_evaluations), axis = 0)
    self.ref_points = np.maximum(self.ref_points, best).astype(np.float32)

  def _adapt(self, evals: List[np.ndarray]):
    """
    Adapts the weights (with PSA) and the reference points (with `tch`,
    unless the learners are trained on the utility increments, whose
    stored values depend on the reference point), passes them to the
    members and updates the neighborhoods
    """
    adapt_ref_points = (
      self.ref_points is not None and not self.utility_increment
    )
    if self.weight_adaptation_method is None and not adapt_ref_points:
      return
    if self.weight_adaptation_method == "PSA":
      self._adapt_weights_psa(evals)
      self._update_neighborhoods()
    if adapt_ref_points:
      self._adapt_ref_points()
    for i, learner in enumerate(self.population):
      learner.set_weight(
        self.weights[i].copy(),
        None if self.ref_points is None else self.ref_points[i].copy()
      )

  # --------------------------------------------------------------------------
  # Algorithm 3, line 15
  # --------------------------------------------------------------------------
  def _cooperate(self, selected: int):
    """
    Cooperation between the selected member and its neighbors (the shared
    buffer, if any, is set up once by `_init_buffers`)
    """
    if self.transfer:
      self._transfer(selected)

  def _transfer(self, selected: int):
    """
    During the first round, copies the networks of the selected member
    (actor, critics and target networks) to its neighbors that have not
    been trained yet; each member keeps its own optimizer and weights
    """
    # the number of exchanges is saved in the checkpoints, so the transfer
    # is not activated again after a resume
    if self.num_exchanges > self.pop_size:
      return
    params = self.population[selected].get_params()
    for n in self.neighborhoods[selected]:
      # with turn by turn selection, the members after the selected one
      # have not been trained yet
      if n > selected:
        self.population[n].set_params(params)

  # --------------------------------------------------------------------------
  # Algorithm 3, lines 2-16
  # --------------------------------------------------------------------------
  def train(
      self,
      eval_env = None,
      total_timesteps: int = 0,
      ref_point: np.ndarray = None,
      **kwargs
    ):
    """
    Trains the population for `total_timesteps` additional timesteps (the
    last exchange is shortened to respect the budget)
    """
    eval_env = self.eval_env if eval_env is None else eval_env
    self.eval_params = kwargs.get("evaluation", self.eval_params)
    target_step = self.global_step + total_timesteps
    if self.log:
      self.register_additional_config({
        "total_timesteps": target_step,
        "ref_point": None if ref_point is None else list(ref_point),
        "known_front": self.eval_params.get("known_pareto_front"),
        "num_eval_weights_for_eval": self.eval_params.get(
          "num_eval_weights_for_eval", 50
        ),
        "num_eval_episodes_for_front": self.eval_params.get(
          "num_eval_episodes_for_front", 5
        )
      })
    # the population is evaluated at the end of every exchange
    if self.global_step == 0:
      self._evaluate_and_archive(eval_env, ref_point)
    while self.global_step < target_step:
      i = self._select()
      steps = min(self.exchange_every, target_step - self.global_step)
      self.population[i].train(steps, self.global_step)
      self.global_step += steps
      self.num_exchanges += 1
      self._extra_updates(i)
      self._adapt(self._evaluate_and_archive(eval_env, ref_point))
      self._cooperate(i)

  # --------------------------------------------------------------------------
  # Algorithm 3, line 17
  # --------------------------------------------------------------------------
  def _closest_member(self, w: np.ndarray = None) -> MORLDLearner:
    """
    Returns the population member whose weights are closest to `w`
    """
    if w is None:
      return self.population[0]
    w = np.asarray(w, dtype = np.float32)
    distances = [np.linalg.norm(m.weights - w) for m in self.population]
    return self.population[int(np.argmin(distances))]

  def _archive_policy(self, w: np.ndarray = None) -> MORLDLearner:
    """
    Returns the copy in the Pareto archive with the highest utility for
    `w`, according to its archived evaluation; the closest population
    member is returned while the archive is empty
    """
    if w is None or len(self.archive_members) == 0:
      return self._closest_member(w)
    ref_point = None if self.ref_points is None else np.max(
      self.ref_points, axis = 0
    )
    utilities = [
      scalarize(self.scalarization_method, e, w, ref_point)
      for e in self.archive_evaluations
    ]
    return self.archive_members[int(np.argmax(utilities))]

  def _single_action_policy(self, w: np.ndarray) -> MORLDLearner:
    """
    Returns the archive policy for `w` to compute single actions (ESR
    policies and the policies trained on the utility increments are
    conditioned on the accrued reward, which is not available)
    """
    if self.evaluation_mode == "esr":
      raise NotImplementedError(
        "Single actions are not supported with `evaluation_mode = esr`"
      )
    if self.utility_increment:
      raise NotImplementedError(
        "Single actions are not supported with `utility_increment`"
      )
    return self._archive_policy(w)

  def policy_eval(
      self,
      eval_env,
      num_episodes: int = 5,
      scalarization = np.dot,
      weights: np.ndarray = None,
      log: bool = False
    ):
    """
    Evaluates the archive policy with the highest utility for `weights`;
    returns the average scalarized return, scalarized discounted return,
    vector return and discounted vector return (the returns are
    scalarized by the archive policy)
    """
    return self._archive_policy(weights).evaluate(
      eval_env,
      weights,
      num_episodes = num_episodes,
      greedy = self.greedy_eval
    )

  def act(self, obs: torch.Tensor, w: torch.Tensor):
    """
    Returns the action selected by the archive policy for `w`
    """
    w = w.detach().cpu().numpy()
    return self._single_action_policy(w).act(
      obs.detach().cpu().numpy(), w, greedy = self.greedy_eval
    )

  def max_action(self, obs: torch.Tensor, w: torch.Tensor):
    """
    Returns the most probable action of the archive policy for `w`
    """
    w = w.detach().cpu().numpy()
    return self._single_action_policy(w).act(
      obs.detach().cpu().numpy(), w, greedy = True
    )

  # --------------------------------------------------------------------------
  # checkpoints
  # --------------------------------------------------------------------------
  def save(
      self,
      save_dir: str = "weights/",
      filename: str = None,
      save_replay_buffer: bool = True
    ):
    """
    Saves the population, the Pareto archive and the state of the loop (a
    shared buffer is saved only once, with the first member)
    """
    os.makedirs(save_dir, exist_ok = True)
    state = {
      "population": [
        m.save(save_replay_buffer and (i == 0 or not self.shared_buffer))
        for i, m in enumerate(self.population)
      ],
      "archive": [m.save() for m in self.archive_members],
      "archive_evaluations": [e.copy() for e in self.archive_evaluations],
      "weights": self.weights.copy(),
      "ref_points": (
        None if self.ref_points is None else self.ref_points.copy()
      ),
      "neighborhoods": [list(n) for n in self.neighborhoods],
      "global_step": self.global_step,
      "num_exchanges": self.num_exchanges,
      "current_member": self.current_member
    }
    torch.save(
      state,
      os.path.join(
        save_dir, ("morld_save" if filename is None else filename) + ".tar"
      )
    )

  def load(self, path: str, load_replay_buffer: bool = True):
    """
    Loads the population, the Pareto archive and the state of the loop
    """
    state = torch.load(path, map_location = self.device, weights_only = False)
    for member, member_state in zip(self.population, state["population"]):
      member.load(member_state, load_buffer = load_replay_buffer)
    # loaded buffers are shared again
    self._init_buffers()
    # archive copies are restored from a copy of the first member
    self.archive_members = []
    for member_state in state["archive"]:
      member = self.population[0].snapshot()
      member.load(member_state)
      self.archive_members.append(member)
    self.archive_evaluations = [
      np.array(e) for e in state["archive_evaluations"]
    ]
    self.weights = np.array(state["weights"], dtype = np.float32)
    self.ref_points = state["ref_points"]
    self.neighborhoods = [list(n) for n in state["neighborhoods"]]
    self.global_step = state["global_step"]
    self.num_exchanges = state["num_exchanges"]
    self.current_member = state["current_member"]

  # --------------------------------------------------------------------------
  # logging
  # --------------------------------------------------------------------------
  def get_config(self) -> dict:
    """
    Returns the algorithm configuration (the environment may not be
    registered in gymnasium, and devices are not JSON serializable)
    """
    spec = self.env.unwrapped.spec
    policy = getattr(self.population[0], "policy", None)
    return {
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
      "weight_adaptation_method": self.weight_adaptation_method,
      "delta_adapt": self.delta_adapt,
      "project_name": self.project_name,
      "experiment_name": self.experiment_name,
      "seed": self.seed,
      "log": self.log,
      "device": str(self.device),
      "policy_name": self.policy_name,
      "greedy_eval": self.greedy_eval,
      **(policy.get_config() if hasattr(policy, "get_config") else {}),
      **self.policy_args
    }

  def _setup_wandb(self, entity: str = None):
    """
    Initializes the wandb run (as MORL-Baselines)
    """
    config = self.get_config()
    config["algo"] = self.experiment_name
    wandb.init(
      project = self.project_name,
      entity = entity,
      config = config,
      name = (
        f"{config['env_id']}__{self.experiment_name}__{self.seed}__"
        f"{int(time.time())}"
      ),
      monitor_gym = os.environ.get("MONITOR_GYM", "True").lower() in (
        "y", "yes", "t", "true", "on", "1"
      ),
      save_code = True
    )
    # the default wandb step is not the number of environment steps
    wandb.define_metric("*", step_metric = "global_step")

  def register_additional_config(self, conf: dict = {}):
    """
    Registers additional config parameters to wandb (`total_timesteps`
    changes at every iteration)
    """
    wandb.config.update(conf, allow_val_change = True)

  def close_wandb(self):
    """
    Stops the learners of the population and closes the wandb run (the
    backend calls this method when the experiment ends)
    """
    self._stop()
    if self.log:
      wandb.finish()
