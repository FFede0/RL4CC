from RL4CC.algorithms.morld_scalarization import scalarize
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
import numpy as np
import torch


def test_batch_ws(logger: Logger) -> bool:
  """
  Test that the weighted sum of a batch (numpy and torch) coincides with
  `np.dot` applied row by row
  """
  rng = np.random.default_rng(0)
  rewards = rng.normal(size = (16, 3))
  weights = rng.dirichlet(np.ones(3))
  expected = np.array([np.dot(r, weights) for r in rewards])
  values = scalarize("ws", rewards, weights)
  tensor_values = scalarize("ws", torch.as_tensor(rewards), weights)
  single = scalarize("ws", rewards[0], weights)
  passed = (
    np.allclose(values, expected) and
    np.allclose(tensor_values.numpy(), expected) and
    np.isclose(single, expected[0])
  )
  if not passed:
    logger.err("failed test_batch_ws()")
  return passed


def test_batch_tch(logger: Logger) -> bool:
  """
  Test that the Tchebycheff scalarization of a batch (numpy and torch)
  coincides with the formula applied row by row
  """
  rng = np.random.default_rng(1)
  rewards = rng.normal(size = (16, 3))
  weights = rng.dirichlet(np.ones(3))
  ref_point = rewards.max(axis = 0) + 1.0
  expected = np.array([
    -max(weights[i] * abs(r[i] - ref_point[i]) for i in range(3))
    for r in rewards
  ])
  values = scalarize("tch", rewards, weights, ref_point)
  tensor_values = scalarize(
    "tch", torch.as_tensor(rewards), weights, ref_point
  )
  single = scalarize("tch", rewards[0], weights, ref_point)
  passed = (
    np.allclose(values, expected) and
    np.allclose(tensor_values.numpy(), expected) and
    np.isclose(single, expected[0])
  )
  if not passed:
    logger.err("failed test_batch_tch()")
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDScalarization")
  tests = [test_batch_ws, test_batch_tch]
  num_passed_tests = 0
  for test in tests:
    logger.log(f"{test.__name__}")
    num_passed_tests += int(test(logger))
  total_num_tests = len(tests)
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
