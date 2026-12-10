from RL4CC.utilities import regression_tests
from RL4CC.log_and_report.rl4cc_logger import Logger


def main():
  logger = Logger(name="RL4CC-RegressionTests")
  num_passed_tests = 0
  total_num_tests = 0
  # generators
  passed, total = regression_tests.test_generators.main()
  num_passed_tests += passed
  total_num_tests += total
  # MORL/D components
  passed, total = regression_tests.test_morld_scalarization.main()
  num_passed_tests += passed
  total_num_tests += total
  passed, total = regression_tests.test_morld_learners.main()
  num_passed_tests += passed
  total_num_tests += total
  passed, total = regression_tests.test_morld_ray_learners.main()
  num_passed_tests += passed
  total_num_tests += total
  passed, total = regression_tests.test_morld_loop.main()
  num_passed_tests += passed
  total_num_tests += total
  passed, total = regression_tests.test_morld_capabilities.main()
  num_passed_tests += passed
  total_num_tests += total
  passed, total = regression_tests.test_morld_utility_wrapper.main()
  num_passed_tests += passed
  total_num_tests += total
  # training experiment
  passed, total = regression_tests.test_training_experiment.main()
  num_passed_tests += passed
  total_num_tests += total
  # print recap
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")


if __name__ == "__main__":
  main()
