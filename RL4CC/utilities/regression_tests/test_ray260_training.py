import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from ray.tune import logger as tune_logger

from ray.rllib.algorithms.ppo import PPOConfig

from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.log_and_report.standalone_logger import make_result_logger
from RL4CC.log_and_report.gzip_loggers import CsvGzipLogger, JsonGzipLogger
from RL4CC.experiments.train_with_plots import TrainingExperimentWithPlots


class TrainingTests(unittest.TestCase):
  def setUp(self):
    temp = TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.output = Path(temp.name)

  def test_default_standalone_logger(self):
    logger = make_result_logger(PPOConfig(), self.output)
    try:
      logger.on_result({"training_iteration": 1, "result": 5})
    finally:
      logger.close()
    with (self.output / "result.json").open() as stream:
      self.assertEqual(json.load(stream)["result"], 5)
    with (self.output / "progress.csv").open() as stream:
      self.assertEqual(next(csv.DictReader(stream))["result"], "5")

  def test_compressed_logs_survive_resume(self):
    for iteration in (1, 2):
      result = {"training_iteration": iteration, "evaluation": {"score": iteration}}
      for cls in (CsvGzipLogger, JsonGzipLogger):
        logger = cls({}, self.output)
        logger.on_result(result)
        logger.close()
      assert result["evaluation"] == {"score": iteration}
    for file, key in (("progress.csv", "training_iteration"),
                      ("evaluations.csv", "after_training_iteration")):
      with gzip.open(self.output / (file + ".gz"), "rt") as stream:
        assert [row[key] for row in csv.DictReader(stream)] == ["1", "2"]
    with gzip.open(self.output / "result.json.gz", "rt") as stream:
      assert [json.loads(line)["training_iteration"] for line in stream] == [1, 2]

  def test_training_and_resume(self):
    import ray

    config = {
      "algorithm": "PPO",
      "env_config": {"env_name": "BaseEnvironment", "min_time": 0,
                     "max_time": 4, "time_step": 1},
      "ray_config": {
        "framework": "torch", "num_rollout_workers": 0,
        "duration_per_worker": 2, "duration_unit": "episodes",
        "batch_size": 4, "num_train_batches": 1,
        "evaluation_num_workers": 0, "evaluation_duration_per_worker": 1,
        "callbacks_class": "RL4CC.callbacks.base_callbacks_for_plots.BaseCallbacksForPlots",
        "reporting": {"keep_per_episode_custom_metrics": True},
        "training": {"model": {"fcnet_hiddens": [8]}},
        "debugging": {"logger_config": {"type": "ray.tune.logger.CSVLogger"}},
      },
      "logdir": str(self.output), "evaluation_interval": 1,
      "stopping_criteria": {"max_iterations": 1},
    }
    ray.init(address="local", num_cpus=1, include_dashboard=False)
    try:
      exp = TrainingExperimentWithPlots(exp_config=config)
      exp.run()
      output = Path(exp.logdir)
      assert output.parent == self.output
      assert (output / "plots/current_time_last_evaluation.png").stat().st_size > 0
      with (output / "exp_progress.json").open() as stream:
        progress = json.load(stream)
      assert progress["last_iteration"] == 1

      resumed = TrainingExperimentWithPlots(exp_config={
        "algorithm": "PPO", "from_checkpoint": progress["last_checkpoint_dir"],
        "evaluation_interval": 1, "save_manual_checkpoints": True,
        "stopping_criteria": {"max_iterations": 1},
      })
      resumed.run()
      with (Path(resumed.logdir) / "exp_progress.json").open() as stream:
        progress = json.load(stream)
      assert progress["last_iteration"] == 2
      restored = Algorithm("PPO", checkpoint_path=progress["last_checkpoint_dir"])
      try:
        assert restored.last_iteration() == 2
        assert restored.train()["training_iteration"] == 3
      finally:
        restored.stop()
      for iteration in range(3):
        with (output / "custom_metrics" / f"iteration_{iteration}.json").open() as stream:
          assert len(json.load(stream)["current_time"]) == 4
      with (output / "progress.csv").open() as stream:
        assert [row["training_iteration"] for row in csv.DictReader(stream)] == ["1", "2", "3"]
      with (output / "evaluations.json").open() as stream:
        evaluations = json.load(stream)["evaluations"]
      assert [e["after_training_iteration"] for e in evaluations] == [1, 2]
      assert all(e["hist_stats"]["episode_lengths"] == [4] for e in evaluations)
      if not hasattr(tune_logger, "UnifiedLogger"):
        # Deploying a checkpoint must not require the training machine's logdir.
        relative = Path(progress["last_checkpoint_dir"]).relative_to(output)
        moved = output.rename(self.output / "moved")
        deployed = Algorithm("PPO", checkpoint_path=str(moved / relative))
        try:
          assert deployed.compute_single_action(np.array([0], dtype=np.float32)) == 0
          assert not output.exists()
        finally:
          deployed.stop()
    finally:
      ray.shutdown()
