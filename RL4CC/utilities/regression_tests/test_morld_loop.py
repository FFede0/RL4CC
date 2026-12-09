from RL4CC.algorithms.morld_learners import LearnerCapabilities, MORLDLearner
from RL4CC.algorithms.morld import RL4CCMORLD
from RL4CC.log_and_report.rl4cc_logger import Logger

from morl_baselines.common.utils import nearest_neighbors
from morl_baselines.common.weights import equally_spaced_weights
from copy import copy
from typing import Tuple
import mo_gymnasium as mo_gym
import numpy as np
import tempfile


class FakeLearner(MORLDLearner):
  """
  Deterministic learner: its discounted vector return is
  `weights * (1 + trained steps)`; all the calls are recorded in `calls`
  """
  capabilities = LearnerCapabilities(False, False, False, False, False)

  def __init__(
      self,
      env,
      weights: np.ndarray,
      scalarization_method: str = "ws",
      ref_point: np.ndarray = None,
      gamma: float = 0.99,
      id: int = None,
      calls: list = None,
      **kwargs
    ):
    super().__init__(weights, scalarization_method, ref_point, gamma)
    self.id = id
    self.calls = calls
    self.steps = 0

  def train(self, steps: int, global_step: int = None):
    self.calls.append(("train", self.id, steps, global_step))
    self.steps += steps

  def evaluate(
      self,
      env,
      weights: np.ndarray = None,
      num_episodes: int = 1,
      greedy: bool = True
    ):
    self.calls.append(("evaluate", self.id, num_episodes))
    vec = self.weights.astype(np.float64) * (1 + self.steps)
    return float(self.scalarize(vec)), float(self.scalarize(vec)), vec, vec

  def act(self, obs: np.ndarray, weights: np.ndarray, greedy: bool = True):
    return self.steps

  def get_params(self) -> dict:
    return {"steps": self.steps}

  def set_params(self, params: dict):
    self.steps = params["steps"]

  def snapshot(self) -> "FakeLearner":
    snapshot = copy(self)
    snapshot.weights = self.weights.copy()
    return snapshot

  def save(self, save_buffer: bool = False) -> dict:
    return {"steps": self.steps, "weights": self.weights.copy()}

  def load(self, state: dict, load_buffer: bool = False):
    self.steps = state["steps"]
    self.set_weight(state["weights"])


def make_algo(calls: list = None, **kwargs) -> RL4CCMORLD:
  """
  Returns a MORL/D loop on deep-sea-treasure with fake learners
  """
  calls = [] if calls is None else calls
  env = mo_gym.make("deep-sea-treasure-v0")
  args = {
    "pop_size": 3,
    "exchange_every": 10,
    "neighborhood_size": 1,
    "log": False,
    "learner_factory": lambda **a: FakeLearner(calls = calls, **a),
    **kwargs
  }
  return RL4CCMORLD(env, eval_env = env, **args)


def on_simplex(weights: np.ndarray, pop_size: int) -> bool:
  return (
    weights.shape == (pop_size, 2) and
    bool(np.all(weights >= 0)) and
    np.allclose(weights.sum(axis = 1), 1.0)
  )


def test_weights(logger: Logger) -> bool:
  """
  Uniform and random weights lie on the simplex (uniform weights are the
  equally spaced ones)
  """
  uniform = make_algo(pop_size = 5, weight_init_method = "uniform")
  random = make_algo(pop_size = 5, weight_init_method = "random")
  passed = (
    on_simplex(uniform.weights, 5) and
    on_simplex(random.weights, 5) and
    np.allclose(uniform.weights, equally_spaced_weights(2, 5, 42)) and
    not np.allclose(uniform.weights, random.weights) and
    all(
      np.allclose(m.weights, w)
      for m, w in zip(random.population, random.weights)
    )
  )
  if not passed:
    logger.err("failed test_weights()")
  return passed


def test_neighborhoods(logger: Logger) -> bool:
  """
  Neighborhoods coincide with `nearest_neighbors` on the weights
  """
  algo = make_algo(
    pop_size = 6, neighborhood_size = 2, weight_init_method = "random"
  )
  expected = [
    nearest_neighbors(
      n = 2,
      current_weight = w,
      all_weights = algo.weights,
      dist_metric = lambda a, b: np.sum(np.square(a - b))
    ) for w in algo.weights
  ]
  passed = algo.neighborhoods == expected
  if not passed:
    logger.err("failed test_neighborhoods()")
  return passed


def test_round_robin(logger: Logger) -> bool:
  """
  Members are trained turn by turn, also across calls to `train`
  """
  calls = []
  algo = make_algo(calls)
  algo.train(total_timesteps = 70)
  algo.train(total_timesteps = 20)
  trained = [c[1] for c in calls if c[0] == "train"]
  passed = trained == [0, 1, 2, 0, 1, 2, 0, 1, 2]
  if not passed:
    logger.err("failed test_round_robin()")
  return passed


def test_budget(logger: Logger) -> bool:
  """
  The budget is respected and the last exchange is truncated; learners
  receive the global step
  """
  calls = []
  algo = make_algo(calls, exchange_every = 30)
  algo.train(total_timesteps = 70)
  first_step = algo.global_step
  algo.train(total_timesteps = 50)
  trained = [(c[2], c[3]) for c in calls if c[0] == "train"]
  passed = (
    first_step == 70 and
    algo.global_step == 120 and
    algo.num_exchanges == 5 and
    trained == [(30, 0), (30, 30), (10, 60), (30, 70), (20, 100)]
  )
  if not passed:
    logger.err("failed test_budget()")
  return passed


def test_archive(logger: Logger) -> bool:
  """
  The archive keeps only non-dominated copies (the first one among equal
  evaluations), which are independent of the members
  """
  algo = make_algo()
  algo._update_archive([np.array([1., 0.]), np.array([0., 1.]),
                        np.array([.4, .4])])
  first = list(algo.archive_members)
  algo._update_archive([np.array([2., 0.]), np.array([0., 1.]),
                        np.array([.3, .3])])
  evaluations = [tuple(e) for e in algo.archive_evaluations]
  steps = [m.steps for m in algo.archive_members]
  algo.population[0].train(10)
  passed = (
    evaluations == [(0., 1.), (.4, .4), (2., 0.)] and
    algo.archive_members[0] is first[1] and
    algo.archive_members[1] is first[2] and
    all(
      m is not p for m in algo.archive_members for p in algo.population
    ) and
    [m.steps for m in algo.archive_members] == steps
  )
  # after training, dominated copies of the same member are removed
  algo = make_algo()
  algo.train(total_timesteps = 60)
  evals = np.array(algo.archive_evaluations)
  passed = passed and len(algo.archive_members) == 3 and not any(
    np.all(a >= b) and np.any(a > b) for a in evals for b in evals
  )
  if not passed:
    logger.err("failed test_archive()")
  return passed


def test_initial_evaluation(logger: Logger) -> bool:
  """
  The population is evaluated before training only at `global_step == 0`
  (and after every exchange)
  """
  calls = []
  algo = make_algo(calls)
  algo.train(total_timesteps = 20)
  first = [c for c in calls if c[0] == "evaluate"]
  del calls[:]
  algo.train(total_timesteps = 20)
  second = [c for c in calls if c[0] == "evaluate"]
  passed = (
    len(first) == 3 * 3 and
    len(second) == 3 * 2 and
    calls[0][0] == "train" and
    all(c[2] == 5 for c in first + second)
  )
  if not passed:
    logger.err("failed test_initial_evaluation()")
  return passed


def test_save_load(logger: Logger) -> bool:
  """
  `save`/`load` preserve the global step, the number of exchanges, the
  members, the archive and the loop state
  """
  algo = make_algo(exchange_every = 15)
  algo.train(total_timesteps = 70)
  calls = []
  other = make_algo(calls, exchange_every = 15)
  with tempfile.TemporaryDirectory() as save_dir:
    algo.save(save_dir = save_dir, filename = "morld")
    other.load(f"{save_dir}/morld.tar")
  passed = (
    other.global_step == 70 and
    other.num_exchanges == 5 and
    other.current_member == algo.current_member and
    [m.steps for m in other.population] ==
    [m.steps for m in algo.population] and
    [m.steps for m in other.archive_members] ==
    [m.steps for m in algo.archive_members] and
    np.allclose(other.archive_evaluations, algo.archive_evaluations) and
    other.neighborhoods == algo.neighborhoods
  )
  # training restarts from the next member, without initial evaluation
  other.train(total_timesteps = 15)
  passed = passed and calls[0] == ("train", 2, 15, 70)
  if not passed:
    logger.err("failed test_save_load()")
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDLoop")
  tests = [
    test_weights,
    test_neighborhoods,
    test_round_robin,
    test_budget,
    test_archive,
    test_initial_evaluation,
    test_save_load
  ]
  num_passed_tests = 0
  for test in tests:
    logger.log(test.__name__)
    num_passed_tests += int(test(logger))
  logger.breakline()
  if num_passed_tests < len(tests):
    logger.warn(f"ONLY {num_passed_tests}/{len(tests)} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{len(tests)} TEST PASSED")
  return num_passed_tests, len(tests)
