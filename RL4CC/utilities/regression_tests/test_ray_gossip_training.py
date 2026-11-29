import json
from pathlib import Path

from RL4CC.experiments.gossip_train import GossipTrainingExperiment


def test_second_round_trains_with_the_neighbors_weights(tmp_path, ray_runtime):
  config = {
    "algorithm": "PPO",
    "env_config": {
      "env_name": "BaseMultiAgentEnvironment", "agents": ["a", "b"],
      "neighborhood": {"a": ["b"], "b": ["a"]},
      "min_time": 0, "max_time": 4, "time_step": 1,
    },
    "ray_config": {
      "framework": "torch", "num_rollout_workers": 0,
      "duration_unit": "timesteps", "duration_per_worker": 8,
      "batch_size": 4, "num_train_batches": 1,
      "evaluation_num_workers": 0, "evaluation_duration_per_worker": 1,
      # Freeze local updates so exchanged weights can be compared exactly.
      "training": {"lr": 0.0, "model": {"fcnet_hiddens": [8]}},
    },
    "stopping_criteria": {"max_iterations": 1, "max_federation_rounds": 2},
    "logdir": str(tmp_path), "evaluation_interval": 1,
  }
  experiment = GossipTrainingExperiment(exp_config=config)
  experiment.run()

  output = Path(experiment.logdir)
  progress = json.loads((output / "exp_progress.json").read_text())
  assert progress["last_iteration"] == progress["last_federation_round"] == 2
  evaluations = json.loads((output / "evaluations.json").read_text())["evaluations"]
  assert [row["after_training_iteration"] for row in evaluations] == [1, 2]
  rounds = Path(experiment.federation_folder)
  local = json.loads((rounds / "round_1/weights.json").read_text())
  assert local["a"] != local["b"]
  swapped = {"a": local["b"], "b": local["a"]}
  assert json.loads((rounds / "round_1/agg_weights.json").read_text()) == swapped
  assert json.loads((rounds / "round_2/weights.json").read_text()) == swapped
