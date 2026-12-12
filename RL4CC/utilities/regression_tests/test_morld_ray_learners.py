from RL4CC.algorithms.generators.morld_generator import MORLDGenerator
from RL4CC.algorithms.morld_ray_learner import RayLearner, VECTOR_REWARDS
from RL4CC.environment.base_multiobjective_environment import (
  BaseMultiObjectiveEnvironment
)
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.metrics import (
  NUM_AGENT_STEPS_TRAINED, NUM_ENV_STEPS_SAMPLED, NUM_TARGET_UPDATES
)
import gymnasium as gym
import mo_gymnasium as mo_gym
import numpy as np
import tempfile
import torch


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


def test_host_seed(logger: Logger) -> bool:
  """
  Test that the host used by the snapshots has the seed of the learner,
  also when the seed is drawn from the MORL/D generator
  """
  env_config = {k: v for k, v in ENV_CONFIG.items() if k != "env_name"}
  learner = RayLearner(
    "DQN",
    mo_gym.make(ENV_CONFIG["env_name"], env_config = env_config),
    np.array([0.5, 0.5]),
    parent_rng = np.random.default_rng(0),
    learner_config = LEARNER_CONFIGS["DQN"],
    env_config = ENV_CONFIG
  )
  passed = learner._host.learner_args["seed"] == learner.seed
  learner.stop()
  if not passed:
    logger.err("failed test_host_seed()")
  return passed


def test_save_buffer(logger: Logger) -> bool:
  """
  Test that the replay buffer is saved only with `save_buffer` and is
  restored by `load` with `load_buffer`, and that the target networks
  follow the loaded networks
  """
  learner = make_learner("DQN")
  learner.train(30)
  state = learner.save(save_buffer = True)
  passed = "buffer" not in learner.save()["policy"]
  other = make_learner("DQN")
  other.load(state, load_buffer = True)
  policy = other.algo.get_policy()
  target = policy.target_models[policy.model].state_dict()
  passed = passed and (
    len(other.get_buffer()) == len(learner.get_buffer()) > 0
  ) and all(
    torch.equal(v, target[k]) for k, v in policy.model.state_dict().items()
  )
  learner.stop()
  other.stop()
  if not passed:
    logger.err("failed test_save_buffer()")
  return passed


def make_vector_learner(
    algorithm: str, n_step: int, weights: list = [0.3, 0.7]
  ) -> RayLearner:
  env_config = {**ENV_CONFIG, "env_name": "MORLDVectorRewardEnvironment"}
  return RayLearner(
    algorithm,
    mo_gym.make(
      env_config["env_name"],
      env_config = {k: v for k, v in env_config.items() if k != "env_name"}
    ),
    np.array(weights),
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


def test_shared_buffer(logger: Logger, algorithm: str) -> bool:
  """
  Test that a shared buffer collects the experience of all the learners
  and that each learner samples it with its own weights, also after the
  weights of all the learners are updated
  """
  learners = [
    make_vector_learner(algorithm, 1, [0.3, 0.7]),
    make_vector_learner(algorithm, 1, [0.8, 0.2])
  ]
  buffer = learners[0].get_buffer()
  for learner in learners:
    learner.set_buffer(buffer)
  # weights used by every sample of the buffer (as Ray samples it, through
  # the attribute of the instance)
  sampled_weights = []
  buffer_sample = buffer.sample
  def sample(*args, **kwargs):
    batch = buffer_sample(*args, **kwargs)
    policy_batch = batch.policy_batches["default_policy"]
    sampled_weights.append(np.array(buffer.weights))
    if not np.allclose(
        policy_batch[VECTOR_REWARDS] @ buffer.weights,
        policy_batch[SampleBatch.REWARDS], rtol = 0, atol = 1e-6
      ):
      sampled_weights[-1] = None
    return batch
  buffer.sample = sample
  passed = True
  # the last learner updating its weights is not the next one to train
  for new_weights in [None, [[0.6, 0.4], [0.1, 0.9]]]:
    if new_weights is not None:
      for learner, w in zip(learners, new_weights):
        learner.set_weight(np.array(w))
    for learner in learners:
      sampled_weights.clear()
      learner.train(60)
      passed = passed and len(sampled_weights) > 0 and all(
        w is not None and np.array_equal(w, learner.weights)
        for w in sampled_weights
      )
  # all the transitions are stored in the same buffer
  storage = buffer.replay_buffers["default_policy"]._storage
  passed = passed and all(
    learner.get_buffer() is buffer for learner in learners
  ) and sum(b.count for b in storage) == sum(
    learner.algo._counters[NUM_ENV_STEPS_SAMPLED] for learner in learners
  )
  for learner in learners:
    learner.stop()
  if not passed:
    logger.err(f"failed test_shared_buffer({algorithm})")
  return passed


def test_extra_update(logger: Logger, algorithm: str) -> bool:
  """
  Test that each extra update trains the networks on a batch sampled from
  the buffer with the weights of the learner, without sampling new
  timesteps, and updates the target networks as Ray does
  """
  learner = make_vector_learner(algorithm, 1)
  learner.train(60)
  counters = learner.algo._counters
  sampled = counters[NUM_ENV_STEPS_SAMPLED]
  trained = counters[NUM_AGENT_STEPS_TRAINED]
  target_updates = counters[NUM_TARGET_UPDATES]
  params = learner.get_params()
  # weights left by another learner sharing the buffer
  learner.get_buffer().weights = np.array([1.0, 0.0])
  num_updates = 3
  for _ in range(num_updates):
    learner.extra_update(global_step = 1000)
  batch_size = learner.algo.config.train_batch_size
  # SAC updates its target networks at every update, DQN every
  # `target_network_update_freq` sampled timesteps
  expected_target_updates = target_updates + (
    num_updates if algorithm == "SAC" else 0
  )
  passed = (
    counters[NUM_ENV_STEPS_SAMPLED] == sampled and
    counters[NUM_AGENT_STEPS_TRAINED] == trained + num_updates * batch_size and
    counters[NUM_TARGET_UPDATES] == expected_target_updates and
    not same_params(params, learner.get_params()) and
    np.array_equal(learner.get_buffer().weights, learner.weights)
  )
  learner.stop()
  if not passed:
    logger.err(f"failed test_extra_update({algorithm})")
  return passed


def run_morld(update_passes: int):
  """
  Runs a short MORL/D experiment with DQN, PSA and a shared buffer
  """
  env_config = {
    "env_name": "MORLDVectorRewardEnvironment",
    "min_time": 0,
    "max_time": 100,
    "time_step": 10
  }
  learner_config = {
    "training": {
      "policy_name": "DQN",
      "pop_size": 2,
      "exchange_every": 40,
      "weight_adaptation_method": "PSA",
      "shared_buffer": True,
      "update_passes": update_passes,
      "train_batch_size": 16,
      "num_steps_sampled_before_learning_starts": 20,
      "seed": 4850
    },
    "rollouts": {"duration_per_worker": 10},
    "debugging": {"logger_config": {"wandb_log": False}}
  }
  algo, eval_env, _ = MORLDGenerator().generate(
    env_config, learner_config, exp_logdir = tempfile.gettempdir()
  )
  algo.train(eval_env, total_timesteps = 160)
  return algo


def test_morld_run(logger: Logger) -> bool:
  """
  Test that a short MORL/D run with DQN, PSA and a shared buffer finishes
  without errors, with all the members storing their vector rewards in the
  same buffer, and that `update_passes` increases the gradient updates of
  the members but not their sampled timesteps
  """
  num_passes = 3
  try:
    algo = run_morld(update_passes = num_passes)
    baseline = run_morld(update_passes = 0)
  except ValueError as e:
    logger.err(f"failed test_morld_run: {e}")
    return False
  buffer = algo.population[0].get_buffer()
  # after each of the 4 exchanges, the member not trained (whose buffer is
  # shared, hence not empty) performs `update_passes` extra updates
  num_extra_updates = 4 // len(algo.population) * num_passes
  batch_size = algo.population[0].algo.config.train_batch_size
  same_sampled = all(
    m.algo._counters[NUM_ENV_STEPS_SAMPLED] ==
      b.algo._counters[NUM_ENV_STEPS_SAMPLED]
    for m, b in zip(algo.population, baseline.population)
  )
  more_trained = all(
    m.algo._counters[NUM_AGENT_STEPS_TRAINED] ==
      b.algo._counters[NUM_AGENT_STEPS_TRAINED] +
      num_extra_updates * batch_size
    for m, b in zip(algo.population, baseline.population)
  )
  passed = (
    algo.update_passes == num_passes and
    baseline.update_passes == 0 and
    same_sampled and more_trained and
    algo.global_step == 160 and
    all(m.vector_buffer for m in algo.population) and
    all(m.get_buffer() is buffer for m in algo.population) and
    all(
      VECTOR_REWARDS in b
      for b in buffer.replay_buffers["default_policy"]._storage
    ) and
    len(algo.archive_members) > 0
  )
  for member in algo.population + baseline.population:
    member.stop()
  if not passed:
    logger.err("failed test_morld_run")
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
  for algorithm in ["DQN", "SAC"]:
    for test in [test_shared_buffer, test_extra_update]:
      logger.log(f"{test.__name__}({algorithm})")
      num_passed_tests += int(test(logger, algorithm))
      total_num_tests += 1
  for test in [
      test_no_vector_buffer, test_host_seed, test_save_buffer, test_morld_run
    ]:
    logger.log(test.__name__)
    num_passed_tests += int(test(logger))
    total_num_tests += 1
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
