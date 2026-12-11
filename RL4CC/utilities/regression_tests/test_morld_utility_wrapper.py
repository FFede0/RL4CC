from RL4CC.algorithms.generators.morld_generator import MORLDGenerator
from RL4CC.algorithms.morld_scalarization import scalarize
from RL4CC.algorithms.morld_utility_wrapper import (
  AccruedReturnObservation, UtilityIncrementReward
)
from RL4CC.log_and_report.rl4cc_logger import Logger

from mo_gymnasium.envs.deep_sea_treasure.deep_sea_treasure import (
  DeepSeaTreasure
)
from typing import Tuple
import gymnasium as gym
import mo_gymnasium as mo_gym
import numpy as np
import tempfile


WEIGHTS = np.array([0.3, 0.7])
# better than all the DST returns (treasure, time)
REF_POINT = np.array([24.0, 0.0])


class MORLDDeepSeaTreasure(DeepSeaTreasure):
  """
  Deep Sea Treasure built from an RL4CC environment configuration, with
  episodes truncated after 100 steps
  """
  def __init__(self, env_config: dict = None):
    super().__init__()
    self.num_steps = 0

  def reset(self, **kwargs):
    self.num_steps = 0
    return super().reset(**kwargs)

  def step(self, action):
    obs, reward, terminated, truncated, info = super().step(action)
    self.num_steps += 1
    return obs, reward, terminated, truncated or self.num_steps >= 100, info

gym.register(id = "MORLDDeepSeaTreasure", entry_point = MORLDDeepSeaTreasure)


def run_episode(env: UtilityIncrementReward, gamma: float, seed: int):
  """
  Runs an episode with random actions; returns the scalar rewards, the
  reward vectors and the observations
  """
  env.action_space.seed(seed)
  obs, _ = env.reset(seed = seed)
  rewards, vector_rewards, observations = [], [], [obs]
  done = False
  while not done:
    obs, reward, terminated, truncated, info = env.step(
      env.action_space.sample()
    )
    rewards.append(reward)
    vector_rewards.append(info["vector_reward"])
    observations.append(obs)
    done = terminated or truncated
  return np.array(rewards), np.array(vector_rewards), observations


def test_ws_reward(logger: Logger) -> bool:
  """
  Test that, with `ws`, the reward is the weighted sum of the reward vector
  and that the observation stores the accrued discounted return and the
  current discount
  """
  gamma = 0.9
  env = UtilityIncrementReward(
    mo_gym.make("deep-sea-treasure-v0"), WEIGHTS, "ws", gamma = gamma
  )
  rewards, vector_rewards, observations = run_episode(env, gamma, 3)
  discounts = gamma ** np.arange(len(rewards) + 1)
  accrued = np.vstack([
    np.zeros(2), np.cumsum(discounts[:-1, None] * vector_rewards, axis = 0)
  ])
  passed = (
    len(rewards) > 1 and
    env.observation_space.shape == (5,) and
    np.allclose(rewards, vector_rewards @ WEIGHTS) and
    np.allclose([o[2:4] for o in observations], accrued, atol = 1e-4) and
    np.allclose([o[4] for o in observations], discounts)
  )
  if not passed:
    logger.err("failed test_ws_reward")
  return passed


def test_episode_sum(logger: Logger, method: str, gamma: float) -> bool:
  """
  Test that the discounted sum of the rewards over an episode is
  `u(G) - u(0)`, with `G` the discounted vector return, also after a reset
  """
  env = UtilityIncrementReward(
    mo_gym.make("deep-sea-treasure-v0"), WEIGHTS, method, REF_POINT, gamma
  )
  passed = True
  for seed in [0, 2, 3]:
    rewards, vector_rewards, _ = run_episode(env, gamma, seed)
    discounts = gamma ** np.arange(len(rewards))
    discounted_return = discounts @ vector_rewards
    expected = (
      scalarize(method, discounted_return, WEIGHTS, REF_POINT) -
        scalarize(method, np.zeros(2), WEIGHTS, REF_POINT)
    )
    passed = passed and len(rewards) > 1 and np.isclose(
      discounts @ rewards, expected
    )
  if not passed:
    logger.err(f"failed test_episode_sum({method}, gamma = {gamma})")
  return passed


def test_vanishing_discount(logger: Logger) -> bool:
  """
  Test that, with `tch`, the rewards stay finite when the discount
  underflows (the following rewards do not change the return)
  """
  env = UtilityIncrementReward(
    mo_gym.make("deep-sea-treasure-v0"), WEIGHTS, "tch", REF_POINT, 1e-200
  )
  rewards, _, observations = run_episode(env, 1e-200, 0)
  passed = (
    len(rewards) > 2 and
    observations[-1][4] == 0 and
    np.all(np.isfinite(rewards)) and
    np.all(rewards[2:] == 0)
  )
  if not passed:
    logger.err("failed test_vanishing_discount")
  return passed


def test_set_weight(logger: Logger) -> bool:
  """
  Test that the reward follows the weights and the reference point given
  to `set_weight`, and that the evaluation wrapper keeps the reward vector
  """
  env = UtilityIncrementReward(
    mo_gym.make("deep-sea-treasure-v0"), WEIGHTS, "ws", gamma = 0.9
  )
  env.set_weight(np.array([1.0, 0.0]))
  rewards, vector_rewards, _ = run_episode(env, 0.9, 4)
  eval_env = AccruedReturnObservation(mo_gym.make("deep-sea-treasure-v0"), 0.9)
  eval_env.reset(seed = 0)
  _, reward, _, _, _ = eval_env.step(0)
  passed = (
    np.allclose(rewards, vector_rewards[:, 0]) and
    np.shape(reward) == (2,)
  )
  if not passed:
    logger.err("failed test_set_weight")
  return passed


def test_tch_run(logger: Logger) -> bool:
  """
  Test that a short MORL/D run on Deep Sea Treasure with DQN and `tch`,
  trained on the utility increments, finishes with a non-empty archive and
  a fixed reference point
  """
  env_config = {"env_name": "MORLDDeepSeaTreasure"}
  learner_config = {
    "training": {
      "policy_name": "DQN",
      "pop_size": 2,
      "exchange_every": 100,
      "scalarization_method": "tch",
      "ideal_point": REF_POINT.tolist(),
      "gamma": 0.9,
      "train_batch_size": 16,
      "num_steps_sampled_before_learning_starts": 20,
      "seed": 4850,
      "policy_args": {"utility_increment": True}
    },
    "rollouts": {"duration_per_worker": 10},
    "debugging": {"logger_config": {"wandb_log": False}}
  }
  try:
    algo, eval_env, _ = MORLDGenerator().generate(
      env_config, learner_config, exp_logdir = tempfile.gettempdir()
    )
    algo.train(eval_env, total_timesteps = 400)
  except ValueError as e:
    logger.err(f"failed test_tch_run: {e}")
    return False
  learner = algo.population[0]
  train_env = learner.algo.workers.local_worker().env
  evaluation = learner.evaluate(eval_env)
  passed = (
    algo.global_step >= 400 and
    len(algo.archive_members) > 0 and
    np.allclose(algo.ref_points, REF_POINT) and
    isinstance(train_env, UtilityIncrementReward) and
    train_env.scalarization_method == "tch" and
    train_env.gamma == learner.gamma and
    np.allclose(train_env.ref_point, REF_POINT) and
    np.all(np.isfinite(evaluation[3]))
  )
  for member in algo.population:
    member.stop()
  if not passed:
    logger.err("failed test_tch_run")
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDUtilityWrapper")
  num_passed_tests = 0
  total_num_tests = 0
  for test in [test_ws_reward, test_set_weight, test_vanishing_discount]:
    logger.log(test.__name__)
    num_passed_tests += int(test(logger))
    total_num_tests += 1
  for method in ["ws", "tch"]:
    for gamma in [0.9, 1.0]:
      logger.log(f"test_episode_sum({method}, gamma = {gamma})")
      num_passed_tests += int(test_episode_sum(logger, method, gamma))
      total_num_tests += 1
  logger.log("test_tch_run")
  num_passed_tests += int(test_tch_run(logger))
  total_num_tests += 1
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
