from RL4CC.algorithms.generators.morld_generator import (
  MORLDGenerator, learner_capabilities, validate_capabilities
)
from RL4CC.algorithms.morld import RL4CCMORLD, default_policy_name
from RL4CC.algorithms.morld_learners import LearnerCapabilities
from RL4CC.log_and_report.rl4cc_logger import Logger

from gymnasium.spaces import Box, Discrete
from typing import Tuple
import mo_gymnasium as mo_gym
import numpy as np
import tempfile


LEARNERS = ["MOSACDiscrete", "MOSAC", "EUPG", "DQN", "SAC", "PPO"]

# (configuration, capability named by the expected error for each learner,
# None if the configuration is accepted)
RULES = {
  "shared_buffer": (
    {"shared_buffer": True},
    {
      "MOSACDiscrete": None,
      "MOSAC": None,
      "EUPG": "on_policy",
      "DQN": None,
      "SAC": None,
      "PPO": "on_policy"
    }
  ),
  "tch": (
    {"scalarization_method": "tch"},
    {
      "MOSACDiscrete": "episodic_scalarization",
      "MOSAC": "episodic_scalarization",
      "EUPG": None,
      "DQN": "episodic_scalarization",
      "SAC": "episodic_scalarization",
      "PPO": "episodic_scalarization"
    }
  ),
  "tch_utility_increment": (
    {
      "scalarization_method": "tch",
      "policy_args": {"utility_increment": True}
    },
    {
      "MOSACDiscrete": "vector_critic",
      "MOSAC": "vector_critic",
      "EUPG": "episodic_scalarization",
      "DQN": None,
      "SAC": None,
      "PPO": None
    }
  ),
  "psa_utility_increment": (
    {
      "weight_adaptation_method": "PSA",
      "policy_args": {"utility_increment": True}
    },
    {
      "MOSACDiscrete": "vector_critic",
      "MOSAC": "vector_critic",
      "EUPG": "episodic_scalarization",
      "DQN": "off-policy",
      "SAC": "off-policy",
      "PPO": None
    }
  ),
  "shared_buffer_utility_increment": (
    {"shared_buffer": True, "policy_args": {"utility_increment": True}},
    {
      "MOSACDiscrete": "vector_critic",
      "MOSAC": "vector_critic",
      "EUPG": "on_policy",
      "DQN": "off-policy",
      "SAC": "off-policy",
      "PPO": "on_policy"
    }
  ),
  "psa": (
    {"weight_adaptation_method": "PSA"},
    {
      "MOSACDiscrete": None,
      "MOSAC": None,
      "EUPG": None,
      "DQN": None,
      "SAC": None,
      "PPO": None
    }
  ),
  "esr": (
    {"evaluation_mode": "esr"},
    {
      "MOSACDiscrete": "episodic_scalarization",
      "MOSAC": "episodic_scalarization",
      "EUPG": None,
      "DQN": "episodic_scalarization",
      "SAC": "episodic_scalarization",
      "PPO": "episodic_scalarization"
    }
  ),
  "update_passes": (
    {"update_passes": 5},
    {
      "MOSACDiscrete": None,
      "MOSAC": None,
      "EUPG": "extra_updates",
      "DQN": None,
      "SAC": None,
      "PPO": "extra_updates"
    }
  )
}

# components supported by all the learners
ALLOWED_CONFIG = {
  "scalarization_method": "ws",
  "evaluation_mode": "ser",
  "update_passes": 0,
  "transfer": True
}


def check_rule(
    logger: Logger, policy_name: str, config: dict, expected: str
  ) -> bool:
  """
  Checks that `config` is rejected with an error naming the `expected`
  capability, or accepted if `expected` is None
  """
  try:
    validate_capabilities(
      policy_name, learner_capabilities(policy_name), config
    )
  except ValueError as e:
    if expected is not None and expected in str(e):
      return True
    logger.err(f"unexpected error for {policy_name} with {config}: {e}")
    return False
  if expected is not None:
    logger.err(
      f"{policy_name} accepted {config} without `{expected}`"
    )
    return False
  return True


def test_rule(logger: Logger, rule: str, policy_name: str) -> bool:
  config, expected = RULES[rule]
  return check_rule(logger, policy_name, config, expected[policy_name])


def test_allowed(logger: Logger, policy_name: str) -> bool:
  return check_rule(logger, policy_name, {}, None) and check_rule(
    logger, policy_name, ALLOWED_CONFIG, None
  )


def test_scalar_buffer(logger: Logger) -> bool:
  """
  Test that PSA and shared buffers are still rejected for off-policy
  learners storing scalar rewards
  """
  capabilities = LearnerCapabilities(False, False, False, False, False)
  configs = [{"weight_adaptation_method": "PSA"}, {"shared_buffer": True}]
  passed = True
  for config in configs:
    try:
      validate_capabilities("OffPolicy", capabilities, config)
      logger.err(f"accepted {config} without `vector_buffer`")
      passed = False
    except ValueError as e:
      if "vector_buffer" not in str(e):
        logger.err(f"unexpected error for {config}: {e}")
        passed = False
  return passed


def test_unknown_learner(logger: Logger) -> bool:
  try:
    learner_capabilities("MOPPO")
  except ValueError:
    return True
  logger.err("unknown learner accepted")
  return False


def test_generator(logger: Logger) -> bool:
  """
  Checks that the generator validates the configuration before building
  the learners, and rejects the legacy `sharing_mechanism` key
  """
  generator = MORLDGenerator()
  env_config = {
    "env_name": "BaseMultiObjectiveEnvironment",
    "min_time": 0,
    "max_time": 100,
    "time_step": 10
  }
  configs = {
    "on_policy": {"policy_name": "PPO", "shared_buffer": True},
    "episodic_scalarization": {
      "policy_name": "MOSACDiscrete", "scalarization_method": "tch"
    },
    "transfer": {"policy_name": "EUPG", "sharing_mechanism": ["transfer"]}
  }
  passed = True
  for expected, training in configs.items():
    learner_config = {
      "rollouts": {"duration_per_worker": 10},
      "training": training,
      "debugging": {"logger_config": {"wandb_log": False}}
    }
    try:
      generator.generate(
        env_config, learner_config, exp_logdir = tempfile.gettempdir()
      )
    except ValueError as e:
      if expected in str(e):
        continue
      logger.err(f"unexpected error for {training}: {e}")
      passed = False
      continue
    logger.err(f"the generator accepted {training}")
    passed = False
  return passed


def test_default_learner(logger: Logger) -> bool:
  """
  Checks that the default learner is `MOSACDiscrete` for discrete action
  spaces and `MOSAC` otherwise, also when `RL4CCMORLD` is built directly
  """
  passed = True
  spaces = {
    "MOSACDiscrete": Discrete(3),
    "MOSAC": Box(-1, 1, shape = (1,), dtype = np.float32)
  }
  for expected, space in spaces.items():
    if default_policy_name(space) != expected:
      logger.err(f"wrong default learner for {space}")
      passed = False
  env = mo_gym.make("mo-mountaincarcontinuous-v0")
  algo = RL4CCMORLD(
    env, eval_env = env, pop_size = 2, neighborhood_size = 1, log = False
  )
  if algo.policy_name != "MOSAC":
    logger.err(f"wrong default learner for {env}: {algo.policy_name}")
    passed = False
  algo.close_wandb()
  return passed


def main() -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-MORLDCapabilities")
  num_passed_tests = 0
  total_num_tests = 0
  for policy_name in LEARNERS:
    for rule in RULES:
      logger.log(f"test_rule({rule}, {policy_name})")
      num_passed_tests += int(test_rule(logger, rule, policy_name))
      total_num_tests += 1
    logger.log(f"test_allowed({policy_name})")
    num_passed_tests += int(test_allowed(logger, policy_name))
    total_num_tests += 1
  for test in [
      test_scalar_buffer,
      test_unknown_learner,
      test_generator,
      test_default_learner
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
