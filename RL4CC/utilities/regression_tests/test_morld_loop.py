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
import torch


class FakeLearner(MORLDLearner):
  """
  Deterministic learner: its discounted vector return is
  `weights * (1 + trained steps)`; all the calls are recorded in `calls`
  (`set_params` with the number of weight updates received so far), and
  the weights and reference points it receives in `weight_updates`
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
    self.weight_updates = []

  def set_weight(self, weights: np.ndarray, ref_point: np.ndarray = None):
    super().set_weight(weights, ref_point)
    self.weight_updates.append((self.weights.copy(), copy(self.ref_point)))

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
    self.calls.append(
      ("set_params", self.id, params["steps"], len(self.weight_updates))
    )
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


class FakeBufferLearner(FakeLearner):
  """
  Fake off-policy learner: training appends the trained steps to its
  buffer (a list), and extra updates are recorded in `calls`
  """
  capabilities = LearnerCapabilities(False, True, True, True, False)

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.buffer = []

  def train(self, steps: int, global_step: int = None):
    super().train(steps, global_step)
    self.buffer.append(steps)

  def get_buffer(self) -> list:
    return self.buffer

  def set_buffer(self, buffer: list):
    self.buffer = buffer

  def extra_update(self, global_step: int = None):
    self.calls.append(("extra_update", self.id, global_step))

  def save(self, save_buffer: bool = False) -> dict:
    state = super().save(save_buffer)
    if save_buffer:
      state["buffer"] = list(self.buffer)
    return state

  def load(self, state: dict, load_buffer: bool = False):
    super().load(state, load_buffer)
    if load_buffer and "buffer" in state:
      self.buffer = list(state["buffer"])


def make_algo(
    calls: list = None, learner = FakeLearner, **kwargs
  ) -> RL4CCMORLD:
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
    "learner_factory": lambda **a: learner(calls = calls, **a),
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


def test_shared_buffer(logger: Logger) -> bool:
  """
  With `shared_buffer` all the members use the same buffer object, also
  after `load` (the buffer is saved once); otherwise buffers are distinct
  """
  shared = make_algo(learner = FakeBufferLearner, shared_buffer = True)
  own = make_algo(learner = FakeBufferLearner)
  buffer = shared.population[0].get_buffer()
  passed = (
    all(m.get_buffer() is buffer for m in shared.population) and
    len({id(m.get_buffer()) for m in own.population}) == 3
  )
  shared.train(total_timesteps = 30)
  other = make_algo(learner = FakeBufferLearner, shared_buffer = True)
  with tempfile.TemporaryDirectory() as save_dir:
    shared.save(save_dir = save_dir, filename = "morld")
    other.load(f"{save_dir}/morld.tar")
  buffer = other.population[0].get_buffer()
  passed = passed and buffer == [10, 10, 10] and all(
    m.get_buffer() is buffer for m in other.population
  )
  if not passed:
    logger.err("failed test_shared_buffer()")
  return passed


def test_update_passes(logger: Logger) -> bool:
  """
  After every exchange, each other member with a non-empty buffer is
  updated `update_passes` times with the global step (never when its
  buffer is empty); the default depends on the learner capabilities
  """
  # own buffers: members are updated only after their first training
  calls = []
  algo = make_algo(calls, learner = FakeBufferLearner, update_passes = 2)
  algo.train(total_timesteps = 30)
  updates = [c[1:] for c in calls if c[0] == "extra_update"]
  passed = updates == [
    (0, 20), (0, 20),
    (0, 30), (1, 30), (0, 30), (1, 30)
  ]
  # shared buffer: all the other members are updated after every exchange
  calls = []
  algo = make_algo(
    calls, learner = FakeBufferLearner, shared_buffer = True,
    update_passes = 2
  )
  algo.train(total_timesteps = 30)
  updates = [c[1:] for c in calls if c[0] == "extra_update"]
  passed = passed and updates == [
    (1, 10), (2, 10), (1, 10), (2, 10),
    (0, 20), (2, 20), (0, 20), (2, 20),
    (0, 30), (1, 30), (0, 30), (1, 30)
  ]
  # extra updates follow training and precede the evaluation (the first
  # three calls are the initial evaluation)
  passed = passed and [c[0] for c in calls[3:9]] == [
    "train", "extra_update", "extra_update", "extra_update",
    "extra_update", "evaluate"
  ]
  # defaults
  passed = (
    passed and
    make_algo(learner = FakeBufferLearner).update_passes == 10 and
    make_algo().update_passes == 0
  )
  if not passed:
    logger.err("failed test_update_passes()")
  return passed


def test_mosac_discrete_shared_buffer(logger: Logger) -> bool:
  """
  With MOSACDiscrete, the members share one replay buffer and the member
  that did not collect experience is improved by the extra updates, with
  the global step of the loop
  """
  env = mo_gym.make("deep-sea-treasure-v0")
  algo = RL4CCMORLD(
    env,
    eval_env = env,
    policy_name = "MOSACDiscrete",
    policy_args = {
      "buffer_size": 1000,
      "batch_size": 16,
      "learning_starts": 5,
      "net_arch": [16, 16]
    },
    pop_size = 2,
    exchange_every = 20,
    shared_buffer = True,
    update_passes = 2,
    log = False
  )
  before = algo.population[1].get_params()
  algo.train(
    total_timesteps = 20,
    evaluation = {
      "num_eval_episodes_for_front": 1,
      "num_episodes_per_policy_eval": 1
    }
  )
  after =algo.population[1].get_params()
  buffer = algo.population[0].get_buffer()
  passed = (
    algo.population[1].get_buffer() is buffer and
    len(buffer) == 20 and
    algo.population[1].policy.global_step == 20 and
    any(
      not torch.equal(before["qf1"][k], after["qf1"][k])
      for k in before["qf1"]
    )
  )
  algo.close_wandb()
  if not passed:
    logger.err("failed test_mosac_discrete_shared_buffer()")
  return passed


def test_psa_step(logger: Logger) -> bool:
  """
  PSA multiplies each weight by `1 + delta_adapt` where the member is not
  worse than the closest non-dominated evaluation (ignoring its own) and
  divides it otherwise, keeping the weights on the simplex
  """
  algo = make_algo(weight_adaptation_method = "PSA", delta_adapt = 0.2)
  algo.weights = np.array(
    [[.5, .5], [.3, .7], [.8, .2]], dtype = np.float32
  )
  algo.archive_evaluations = [np.array([1., 2.]), np.array([3., 0.])]
  algo._adapt_weights_psa(
    [np.array([1.5, 1.5]), np.array([1., 2.]), np.array([3., 0.])]
  )
  expected = np.array([
    [.5 * 1.2, .5 / 1.2],
    [.3 / 1.2, .7 * 1.2],
    [.8 * 1.2, .2 / 1.2]
  ])
  expected /= expected.sum(axis = 1, keepdims = True)
  passed = (
    on_simplex(algo.weights, 3) and
    np.allclose(algo.weights, expected)
  )
  if not passed:
    logger.err("failed test_psa_step()")
  return passed


def test_psa_loop(logger: Logger) -> bool:
  """
  With PSA, after every exchange the weights move on the simplex, every
  member receives its new weights and the neighborhoods coincide with
  `nearest_neighbors` on the new weights; without adaptation the weights
  are never changed
  """
  algo = make_algo(
    pop_size = 5,
    neighborhood_size = 2,
    weight_init_method = "random",
    weight_adaptation_method = "PSA",
    delta_adapt = 0.3
  )
  initial_weights = algo.weights.copy()
  initial_neighborhoods = algo.neighborhoods
  algo.train(total_timesteps = 40)
  expected = [
    nearest_neighbors(
      n = 2,
      current_weight = w,
      all_weights = algo.weights,
      dist_metric = lambda a, b: np.sum(np.square(a - b))
    ) for w in algo.weights
  ]
  passed = (
    on_simplex(algo.weights, 5) and
    not np.allclose(algo.weights, initial_weights) and
    algo.neighborhoods == expected and
    algo.neighborhoods != initial_neighborhoods and
    all(
      len(m.weight_updates) == 4 and
      np.allclose(m.weight_updates[-1][0], w) and
      np.allclose(m.weights, w)
      for m, w in zip(algo.population, algo.weights)
    )
  )
  algo = make_algo()
  initial_weights = algo.weights.copy()
  algo.train(total_timesteps = 40)
  passed = (
    passed and
    np.array_equal(algo.weights, initial_weights) and
    all(len(m.weight_updates) == 0 for m in algo.population)
  )
  if not passed:
    logger.err("failed test_psa_loop()")
  return passed


def test_tch_ref_points(logger: Logger) -> bool:
  """
  With `tch`, after every exchange the reference points move to the
  componentwise maximum of their value and of the archived evaluations,
  and every member receives its reference point
  """
  algo = make_algo(scalarization_method = "tch")
  initial = algo.ref_points.copy()
  algo.train(total_timesteps = 30)
  best = np.max(np.array(algo.archive_evaluations), axis = 0)
  passed = (
    np.allclose(initial, 0.) and
    np.allclose(algo.ref_points, np.tile(best, (3, 1))) and
    all(
      len(m.weight_updates) == 3 and
      np.allclose(m.ref_point, z) and
      np.allclose(m.weights, w)
      for m, z, w in zip(algo.population, algo.ref_points, algo.weights)
    )
  )
  # an ideal point better than the observed returns is kept
  ideal = np.array([100., 100.])
  algo = make_algo(scalarization_method = "tch", ideal_point = ideal)
  algo.train(total_timesteps = 30)
  passed = passed and np.allclose(algo.ref_points, np.tile(ideal, (3, 1)))
  if not passed:
    logger.err("failed test_tch_ref_points()")
  return passed


def transfers(calls: list) -> list:
  return [c[1:3] for c in calls if c[0] == "set_params"]


def transfer_exchanges(
    algo: RL4CCMORLD, calls: list, num: int
  ) -> Tuple[bool, bool]:
  """
  Trains `algo` one exchange at a time; returns whether, after every
  exchange of the first round, exactly the neighbors of the trained member
  that come after it received its parameters (with the neighborhoods at
  the end of the exchange, after their weight updates of that exchange)
  and no parameters are copied afterwards, and whether the recipients
  differ from those of the neighborhoods at the start of some exchange
  """
  passed = True
  changed = False
  for _ in range(num):
    del calls[:]
    i = algo.current_member
    first_round = algo.num_exchanges < algo.pop_size
    before = [n for n in algo.neighborhoods[i] if n > i]
    algo.train(total_timesteps = algo.exchange_every)
    recipients = [n for n in algo.neighborhoods[i] if n > i]
    expected = [
      ("set_params", n, algo.population[i].steps,
       len(algo.population[n].weight_updates))
      for n in recipients
    ] if first_round else []
    passed = passed and (
      [c for c in calls if c[0] == "set_params"] == expected and
      all(
        algo.population[c[1]].steps == algo.population[i].steps
        for c in expected
      )
    )
    changed = changed or (first_round and recipients != before)
  return passed, changed


def test_transfer(logger: Logger) -> bool:
  """
  During the first round, the neighbors of the trained member that have
  not been trained yet receive its parameters after the evaluation, and
  continue training from them; without `transfer` nothing is copied
  """
  calls = []
  algo = make_algo(
    calls, pop_size = 4, neighborhood_size = 2, transfer = True
  )
  passed = (
    transfer_exchanges(algo, calls, 1)[0] and
    [c[0] for c in calls[-6:]] == ["evaluate"] * 4 + ["set_params"] * 2 and
    transfer_exchanges(algo, calls, 7)[0]
  )
  calls = []
  algo = make_algo(calls, pop_size = 4, neighborhood_size = 2)
  algo.train(total_timesteps = 40)
  passed = passed and not any(c[0] == "set_params" for c in calls)
  if not passed:
    logger.err("failed test_transfer()")
  return passed


def test_transfer_first_round(logger: Logger) -> bool:
  """
  The transfer happens only during the first round, also across calls to
  `train` and after `save`/`load`
  """
  calls = []
  algo = make_algo(calls, transfer = True)
  algo.train(total_timesteps = 20)
  algo.train(total_timesteps = 70)
  passed = transfers(calls) == [(1, 10), (2, 20)]
  # resume after the first round: the transfer is not activated again
  calls = []
  other = make_algo(calls, transfer = True)
  with tempfile.TemporaryDirectory() as save_dir:
    algo.save(save_dir = save_dir, filename = "morld")
    other.load(f"{save_dir}/morld.tar")
  other.train(total_timesteps = 60)
  passed = passed and transfers(calls) == []
  # resume during the first round: it goes on until the round ends
  calls = []
  algo = make_algo(calls, transfer = True)
  algo.train(total_timesteps = 10)
  other = make_algo(calls, transfer = True)
  with tempfile.TemporaryDirectory() as save_dir:
    algo.save(save_dir = save_dir, filename = "morld")
    other.load(f"{save_dir}/morld.tar")
  other.train(total_timesteps = 60)
  passed = passed and transfers(calls) == [(1, 10), (2, 20)]
  if not passed:
    logger.err("failed test_transfer_first_round()")
  return passed


def test_transfer_after_adaptation(logger: Logger) -> bool:
  """
  The order is Adapt -> UpdateNeighborhood -> Cooperate: with PSA, the
  neighbors receive the parameters after their new weights, and they are
  chosen with the neighborhoods computed on the adapted weights (which
  differ from the initial ones)
  """
  calls = []
  algo = make_algo(
    calls,
    pop_size = 6,
    neighborhood_size = 1,
    weight_init_method = "random",
    weight_adaptation_method = "PSA",
    delta_adapt = 0.5,
    transfer = True
  )
  passed, changed = transfer_exchanges(algo, calls, 6)
  passed = passed and changed
  if not passed:
    logger.err("failed test_transfer_after_adaptation()")
  return passed


def test_mosac_discrete_transfer(logger: Logger) -> bool:
  """
  With MOSACDiscrete, the transfer copies all the networks (actor, critics
  and target networks) of the trained member, while the other member keeps
  its weights and its own optimizers on its own parameters
  """
  env = mo_gym.make("deep-sea-treasure-v0")
  algo = RL4CCMORLD(
    env,
    eval_env = env,
    policy_name = "MOSACDiscrete",
    policy_args = {
      "buffer_size": 1000,
      "batch_size": 16,
      "learning_starts": 5,
      "net_arch": [16, 16]
    },
    pop_size = 2,
    exchange_every = 20,
    transfer = True,
    log = False
  )
  weights = algo.population[1].weights.copy()
  algo.train(
    total_timesteps = 20,
    evaluation = {
      "num_eval_episodes_for_front": 1,
      "num_episodes_per_policy_eval": 1
    }
  )
  source = algo.population[0].get_params()
  target = algo.population[1].get_params()
  policy = algo.population[1].policy
  optimized = {
    id(p) for group in policy.q_optimizer.param_groups for p in group["params"]
  }
  passed = (
    set(source) == {"actor", "qf1", "qf2", "qf1_target", "qf2_target"} and
    all(
      torch.equal(source[name][k], target[name][k])
      for name in source for k in source[name]
    ) and
    np.allclose(algo.population[1].weights, weights) and
    optimized == {
      id(p) for p in list(policy.qf1.parameters()) +
      list(policy.qf2.parameters())
    } and
    policy.q_optimizer is not algo.population[0].policy.q_optimizer
  )
  algo.close_wandb()
  if not passed:
    logger.err("failed test_mosac_discrete_transfer()")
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
    test_save_load,
    test_shared_buffer,
    test_update_passes,
    test_mosac_discrete_shared_buffer,
    test_psa_step,
    test_psa_loop,
    test_tch_ref_points,
    test_transfer,
    test_transfer_first_round,
    test_transfer_after_adaptation,
    test_mosac_discrete_transfer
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
