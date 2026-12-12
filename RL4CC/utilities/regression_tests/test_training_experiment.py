from RL4CC.utilities.common import load_config_file, write_config_file
from RL4CC.algorithms.generators_factory import AGfactory
from RL4CC.experiments.train import TrainingExperiment
from RL4CC.utilities.common import compute_deviation
from RL4CC.log_and_report.rl4cc_logger import Logger

from typing import Tuple
import pandas as pd
import json
import os

try:
  from ray import __version__ as rayver
except ImportError:
  rayver = "2.20.0"   # "default" version to look for expected outputs


def get_progress_columns_by_backend(backend: str, algo: str = None) -> list:
  if backend == "ray":
    return [
      "episode_reward_max",
      "episode_reward_min",
      "episode_reward_mean",
      "episode_len_mean",
      "episodes_this_iter",
      "num_agent_steps_sampled",
      "num_agent_steps_trained",
      "num_env_steps_sampled_this_iter",
      "num_env_steps_trained_this_iter"
    ]
  elif backend == "morl" and algo == "MORLD":
    # the population members log different losses according to the learner
    return [
      "global_step",
      "eval/hypervolume",
      "eval/eum",
      "eval/cardinality",
      "training_iteration",
      "timesteps_total"
    ]
  elif backend == "morl":
    return [
      "global_step",
      "losses/grad_norm",
      "losses/critic_loss",
      "metrics/epsilon",
      "metrics/homotopy_lambda",
      "metrics/mean_priority",
      "training_iteration",
      "timesteps_total",
    ]
  else:
    raise ValueError(f"Unsupported backend: {backend}")


def test_training_loop(
    logger: Logger, 
    exp_config_file: str, 
    expected_out: str, 
    criterion: str, 
    tol: float
  ) -> Tuple[bool, str]:
  # run
  exp = TrainingExperiment(logger = logger, exp_config_file = exp_config_file)
  exp.run()
  # compare with expected output
  progress = pd.read_csv(
    os.path.join(exp.logdir, "progress.csv"), on_bad_lines='skip'
  )
  expected_progress = pd.read_csv(expected_out)
  passed = False
  if len(progress) == len(expected_progress):
    algo = exp.exp_config["algorithm"]
    columns = get_progress_columns_by_backend(
      AGfactory.get_backend(algo), algo
    )
    if algo == "MORLD":
      # losses of the population members (only for learners that log them)
      columns += [
        c for c in expected_progress.columns if c.startswith("losses_")
      ]
    passed = True
    for col in columns:
      # NaN deviations are never above the tolerance
      if algo == "MORLD" and not expected_progress[col].isna().equals(
          progress[col].isna()
        ):
        logger.err(f"test_training_loop() failed with missing values in {col}")
        passed = False
      _, m, M, avg = compute_deviation(expected_progress[col], progress[col])
      if criterion == "min":
        if m > tol:
          logger.err(
            f"test_training_loop() failed with mininum deviation: {m}"
          )
          passed = False
      elif criterion == "max":
        if M > tol:
          logger.err(
            f"test_training_loop() failed with maxinum deviation: {M}"
          )
          passed = False
      elif criterion == "avg":
        if avg > tol:
          logger.err(
            f"test_training_loop() failed with average deviation: {avg}"
          )
          passed = False
      else:
        logger.err(f"undefined criterion: {criterion}")
        passed = False
  return passed, exp.logdir


def update_experiment_config(exp_config: dict, exp_logdir: str) -> bool:
  updated = False
  # load experiment progress
  exp_progress = load_config_file(
    os.path.join(exp_logdir, "exp_progress.json")
  )
  if exp_progress is not None:
    # add the checkpoint to the experiment configuration
    last_checkpoint_dir = exp_progress.get("last_checkpoint_dir")
    if last_checkpoint_dir is not None:
      if AGfactory.get_backend(exp_config["algorithm"]) == "ray":
        _ = exp_config.pop("env_config_file")
        _ = exp_config.pop("learner_config_file")
      exp_config["from_checkpoint"] = last_checkpoint_dir
      updated = True
  return updated


def test_training_experiment(
    logger: Logger, 
    name: str, 
    base_config_folder: str, 
    base_output_folder: str,
    criterion: str,
    tol: float
  ) -> Tuple[int, int]:
  num_passed_tests = 0
  total_num_tests = 0
  # run training experiment
  exp_config_file = os.path.join(
    base_config_folder, f"{name}/exp_config.json"
  )
  exp_config = load_config_file(exp_config_file)
  logger.log(f"test experiment from {exp_config_file}")
  if (
      exp_config is not None and 
        AGfactory.is_registered(exp_config["algorithm"])
    ):
    expected_output_file = os.path.join(
      base_output_folder, f"{name}.csv"
    )
    if os.path.exists(expected_output_file):
      passed, exp_logdir = test_training_loop(
        logger = logger,
        exp_config_file = exp_config_file,
        expected_out = expected_output_file,
        criterion = criterion,
        tol = tol
      )
      num_passed_tests += int(passed)
    else:
      logger.err(
        f"expected output file {expected_output_file} not found"
      )
    total_num_tests += 1
    # resume training experiment from last checkpoint
    if update_experiment_config(exp_config, exp_logdir):
      exp_config_file = write_config_file(
        json.dumps(exp_config, indent=2), 
        "utilities/regression_tests/LOGDIR/",
        f"{name}_fromCheckpoint.json"
      )
      expected_output_file = os.path.join(
        base_output_folder, f"{name}_fromCheckpoint.csv"
      )
      if os.path.exists(expected_output_file):
        passed, _ = test_training_loop(
          logger = logger,
          exp_config_file = exp_config_file,
          expected_out = expected_output_file,
          criterion = criterion,
          tol = tol
        )
        num_passed_tests += int(passed)
      else:
        logger.err(
          f"expected output file {expected_output_file} not found"
        )
    total_num_tests += 1
  else:
    logger.err(
      f"configuration file {exp_config_file} not found or unregistered method"
    )
  return num_passed_tests, total_num_tests


def main(criterion: str = "avg", tol: float = 1e-5) -> Tuple[int, int]:
  logger = Logger(name="RL4CC-RegressionTests-TrainingExperiment")
  base_config_folder = "config_files/regression_tests/"
  base_output_folder = f"utilities/regression_tests/expected_output/v{rayver}"
  # test the training experiment for each provided algorithm configuration
  num_passed_tests = 0
  total_num_tests = 0
  for name in os.listdir(base_config_folder):
    if name.endswith("training"):
      logger.breakline()
      passed, total = test_training_experiment(
        logger = logger,
        name = name,
        base_config_folder = base_config_folder,
        base_output_folder = base_output_folder,
        criterion = criterion,
        tol = tol
      )
      num_passed_tests += passed
      total_num_tests += total
  logger.breakline()
  if num_passed_tests < total_num_tests:
    logger.warn(f"ONLY {num_passed_tests}/{total_num_tests} TEST PASSED")
  else:
    logger.log(f"{num_passed_tests}/{total_num_tests} TEST PASSED")
  return num_passed_tests, total_num_tests
