from RL4CC.algorithms.morld_ray_policy import RayLearner, VECTOR_REWARDS
from RL4CC.environment.base_multiobjective_environment import (
  BaseMultiObjectiveEnvironment
)
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
from ray.rllib.policy.sample_batch import SampleBatch
import gymnasium as gym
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




class VectorRewardEnvironment(BaseMultiObjectiveEnvironment):
  """
  Environment whose reward components differ and change at every step
  """
  def compute_reward(self):
    x = self.current_time / self.max_time
    return np.array([x, 1.0 - x ** 2])

gym.register(
  id = "MORLDVectorRewardEnvironment", entry_point = VectorRewardEnvironment
)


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


def make_vector_learner(algorithm: str, n_step: int) -> RayLearner:
  env_config = {**ENV_CONFIG, "env_name": "MORLDVectorRewardEnvironment"}
  return RayLearner(
    algorithm,
    mo_gym.make(
      env_config["env_name"],
      env_config = {k: v for k, v in env_config.items() if k != "env_name"}
    ),
    np.array([0.3, 0.7]),
    learner_config = {
      "training": {
        "train_batch_size": 16,
        "num_steps_sampled_before_learning_starts": 20,
        "n_step": n_step
      },
      # several steps per fragment, to check the alignment of the rewards
      "rollouts": {"rollout_fragment_length": 8}
    },
    env_config = env_config,
    vector_buffer = True
  )


def test_vector_rewards(logger: Logger, algorithm: str, n_step: int) -> bool:
  """
  Test that the replay buffer stores the n-step vector rewards, whose
  scalarization coincides with the Ray rewards with the training weights
  and with the new weights after `set_weight`
  """
  learner = make_vector_learner(algorithm, n_step)
  learner.train(100)
  buffer = learner.get_buffer()
  storage = buffer.replay_buffers["default_policy"]._storage
  rewards = np.concatenate([b[SampleBatch.REWARDS] for b in storage])
  vector_rewards = np.concatenate([b[VECTOR_REWARDS] for b in storage])
  # Ray rewards, scalarized in the environment and summed over n steps
  same_rewards = np.allclose(
    vector_rewards @ learner.weights, rewards, rtol = 0, atol = 1e-6
  )
  sample = buffer.sample(32).policy_batches["default_policy"]
  same_sampled = np.allclose(
    sample[VECTOR_REWARDS] @ learner.weights, sample[SampleBatch.REWARDS],
    rtol = 0, atol = 1e-6
  )
  new_weights = np.array([0.9, 0.1])
  learner.set_weight(new_weights)
  sample = buffer.sample(32).policy_batches["default_policy"]
  rescalarized = np.allclose(
    sample[VECTOR_REWARDS] @ new_weights, sample[SampleBatch.REWARDS],
    rtol = 0, atol = 1e-6
  )
  # the rewards depend on the weights
  changed = not np.allclose(
    sample[VECTOR_REWARDS] @ np.array([0.3, 0.7]), sample[SampleBatch.REWARDS]
  )
  # training goes on with the new weights
  learner.train(20)
  passed = (
    learner.algo.config["n_step"] == n_step and
    same_rewards and same_sampled and rescalarized and changed
  )
  learner.stop()
  if not passed:
    logger.err(f"failed test_vector_rewards({algorithm}, n_step = {n_step})")
  return passed


def test_no_vector_buffer(logger: Logger) -> bool:
  """
  Test that the Ray buffers are unchanged without a vector buffer and that
  on-policy learners refuse it
  """
  learner = make_learner("DQN")
  learner.train(30)
  storage = learner.get_buffer().replay_buffers["default_policy"]._storage
  passed = all(VECTOR_REWARDS not in b for b in storage)
  learner.stop()
  try:
    make_vector_learner("PPO", 1)
    passed = False
  except ValueError:
    pass
  if not passed:
    logger.err("failed test_no_vector_buffer")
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
  for algorithm in ["DQN", "SAC"]:
    for n_step in [1, 3]:
      logger.log(f"test_vector_rewards({algorithm}, n_step = {n_step})")
      num_passed_tests += int(test_vector_rewards(logger, algorithm, n_step))
      total_num_tests += 1
  logger.log("test_no_vector_buffer")
  num_passed_tests += int(test_no_vector_buffer(logger))
  total_num_tests += 1
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
