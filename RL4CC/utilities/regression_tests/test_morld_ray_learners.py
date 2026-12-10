from RL4CC.algorithms.morld_ray_policy import RayLearner
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
import mo_gymnasium as mo_gym
import numpy as np
import tempfile


ENV_CONFIG = {
  "env_name": "BaseMultiObjectiveEnvironment",
  "min_time": 0,
  "max_time": 100,
  "time_step": 10,
  "exp_logdir": tempfile.gettempdir()
}

# small batches, with updates starting after a few steps
LEARNER_CONFIGS = {
  "DQN": {
    "training": {
      "train_batch_size": 16,
      "num_steps_sampled_before_learning_starts": 20
    }
  },
  "PPO": {
    "training": {
      "train_batch_size": 50,
      "sgd_minibatch_size": 25,
      "num_sgd_iter": 1
    },
    "rollouts": {"rollout_fragment_length": 50}
  }
}


def make_learner(algorithm: str) -> RayLearner:
  env_config = {k: v for k, v in ENV_CONFIG.items() if k != "env_name"}
  return RayLearner(
    algorithm,
    mo_gym.make(ENV_CONFIG["env_name"], env_config = env_config),
    np.array([0.5, 0.5]),
    learner_config = LEARNER_CONFIGS[algorithm],
    env_config = ENV_CONFIG
  )


def same_params(params1: dict, params2: dict) -> bool:
  """
  Checks whether two sets of Ray policy parameters coincide
  """
  state1 = params1["policy_state"]
  state2 = params2["policy_state"]
  return all(np.array_equal(state1[k], state2[k]) for k in state1)


def test_snapshot(logger: Logger, algorithm: str) -> bool:
  """
  Test that a snapshot is not affected by further training of the learner
  and acts through the shared host
  """
  learner = make_learner(algorithm)
  learner.train(100)
  snapshot = learner.snapshot()
  params = snapshot.get_params()
  same_at_creation = same_params(params, learner.get_params())
  learner.train(100)
  # the environment has a single action
  passed = (
    same_at_creation and
    same_params(params, snapshot.get_params()) and
    not same_params(params, learner.get_params()) and
    snapshot.greedy_action(np.array([0.0])) == 0 and
    same_params(params, snapshot._host.learner.get_params())
  )
  learner.stop()
  if not passed:
    logger.err(f"failed test_snapshot({algorithm})")
  return passed


def test_greedy_action(logger: Logger, algorithm: str) -> bool:
  """
  Test that the greedy action is deterministic and that the evaluation
  returns the `eval_mo` tuple
  """
  learner = make_learner(algorithm)
  learner.train(100)
  obs = np.array([50.0])
  actions = [learner.greedy_action(obs) for _ in range(5)]
  evaluation = learner.evaluate(
    mo_gym.make(
      ENV_CONFIG["env_name"],
      env_config = {k: v for k, v in ENV_CONFIG.items() if k != "env_name"}
    )
  )
  passed = (
    len(set(int(a) for a in actions)) == 1 and
    len(evaluation) == 4 and
    np.allclose(evaluation[2], [1.0, 1.0])
  )
  learner.stop()
  if not passed:
    logger.err(f"failed test_greedy_action({algorithm})")
  return passed


def test_stop(logger: Logger, algorithm: str) -> bool:
  """
  Test that stopping a snapshot leaves the learner running and that the
  learner is stopped at most once
  """
  learner = make_learner(algorithm)
  snapshot = learner.snapshot()
  snapshot.stop()
  learner.train(10)
  learner.stop()
  learner.stop()
  passed = not learner._stop.alive
  if not passed:
    logger.err(f"failed test_stop({algorithm})")
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDRayLearners")
  tests = [test_snapshot, test_greedy_action, test_stop]
  num_passed_tests = 0
  total_num_tests = 0
  for algorithm in LEARNER_CONFIGS:
    for test in tests:
      logger.log(f"{test.__name__}({algorithm})")
      num_passed_tests += int(test(logger, algorithm))
      total_num_tests += 1
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
