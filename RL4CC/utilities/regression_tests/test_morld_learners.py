from RL4CC.algorithms.morld_learners import BaselinesLearner
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
import mo_gymnasium as mo_gym
import numpy as np
import torch


# small networks and buffers, with updates starting after a few steps
BASELINES_ARGS = {
  "MOSACDiscrete": {
    "buffer_size": 1000,
    "batch_size": 16,
    "learning_starts": 50,
    "net_arch": [16, 16]
  },
  "MOSAC": {
    "buffer_size": 1000,
    "batch_size": 16,
    "learning_starts": 50,
    "net_arch": [16, 16]
  },
  "EUPG": {
    "buffer_size": 1000,
    "net_arch": [16]
  }
}


def make_env(policy_name: str):
  """
  Returns a two-objective environment suitable for `policy_name` (MOSAC
  requires continuous actions; policy gradients vanish with one action)
  """
  if policy_name == "MOSAC":
    return mo_gym.make("mo-mountaincarcontinuous-v0")
  return mo_gym.make("deep-sea-treasure-v0")


def make_learner(policy_name: str, seed: int = 42) -> BaselinesLearner:
  return BaselinesLearner(
    policy_name,
    make_env(policy_name),
    np.array([0.5, 0.5]),
    seed = seed,
    **BASELINES_ARGS[policy_name]
  )


def same_params(params1: dict, params2: dict) -> bool:
  """
  Checks whether two sets of network parameters coincide
  """
  return all(
    torch.equal(params1[net][k], params2[net][k])
    for net in params1 for k in params1[net]
  )


def test_train(logger: Logger, policy_name: str) -> bool:
  """
  Test that the learner trains for 200 steps, changing its parameters, and
  that its evaluation returns the `eval_mo` tuple
  """
  learner = make_learner(policy_name)
  params = learner.get_params()
  learner.train(200, global_step = 0)
  evaluation = learner.evaluate(make_env(policy_name), num_episodes = 2)
  passed = (
    not same_params(params, learner.get_params()) and
    len(evaluation) == 4 and
    np.shape(evaluation[2]) == (2,)
  )
  if not passed:
    logger.err(f"failed test_train({policy_name})")
  return passed


def test_params_round_trip(logger: Logger, policy_name: str) -> bool:
  """
  Test that the parameters copied from a learner can be loaded in another
  one, and that `get_params` returns a copy
  """
  learner = make_learner(policy_name)
  learner.train(200)
  params = learner.get_params()
  other = make_learner(policy_name, seed = 0)
  other.set_params(params)
  # modifying the returned copy does not affect the learner
  for state in params.values():
    for v in state.values():
      v.add_(1.0)
  passed = (
    same_params(learner.get_params(), other.get_params()) and
    not same_params(learner.get_params(), params)
  )
  if not passed:
    logger.err(f"failed test_params_round_trip({policy_name})")
  return passed


def test_snapshot(logger: Logger, policy_name: str) -> bool:
  """
  Test that a snapshot is not affected by further training of the learner
  """
  learner = make_learner(policy_name)
  learner.train(200)
  snapshot = learner.snapshot()
  params = snapshot.get_params()
  same_at_creation = same_params(params, learner.get_params())
  learner.train(200)
  passed = (
    same_at_creation and
    same_params(params, snapshot.get_params()) and
    not same_params(params, learner.get_params())
  )
  if not passed:
    logger.err(f"failed test_snapshot({policy_name})")
  return passed


def test_save_load(logger: Logger, policy_name: str) -> bool:
  """
  Test that a saved learner is restored with the same parameters and
  weights
  """
  learner = make_learner(policy_name)
  learner.train(200)
  learner.set_weight(np.array([0.2, 0.8]))
  state = learner.save()
  other = make_learner(policy_name, seed = 0)
  other.load(state)
  passed = (
    same_params(learner.get_params(), other.get_params()) and
    np.allclose(other.weights, [0.2, 0.8]) and
    np.allclose(np.asarray(other.policy.weights), [0.2, 0.8])
  )
  if not passed:
    logger.err(f"failed test_save_load({policy_name})")
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDLearners")
  tests = [test_train, test_params_round_trip, test_snapshot, test_save_load]
  num_passed_tests = 0
  total_num_tests = 0
  for policy_name in BaselinesLearner.policies:
    for test in tests:
      logger.log(f"{test.__name__}({policy_name})")
      num_passed_tests += int(test(logger, policy_name))
      total_num_tests += 1
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
