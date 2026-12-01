import pytest

from RL4CC.utilities.common import compare_dictionaries


def test_snapshot_comparison_checks_values_by_default():
  assert compare_dictionaries({"config": {"lr": 0.01}}, {"config": {"lr": 0.02}}) == (
    False, ["lr"]
  )


@pytest.mark.parametrize(("actual", "expected", "key"), [
  ({}, {"callbacks": None}, "callbacks"),
  ({"layers": [64]}, {"layers": [64, 32]}, "layers"),
  ({"bounds": [[0, 1]]}, {"bounds": [[0, 1], [2, 3]]}, "bounds"),
  ({"bounds": [[0, 1]]}, {"bounds": [[0]]}, "bounds"),
  ({"model": {"layers": [8]}}, {"model": None}, "model"),
])
def test_snapshot_differences_are_symmetric(actual, expected, key):
  for left, right in ((actual, expected), (expected, actual)):
    assert compare_dictionaries(left, right, ignore_keys=[]) == (False, [key])


def test_snapshot_tolerates_json_sequences_and_run_specific_values():
  actual = {"tune": {"backend": "mps", "logdir": "logs/PPO/run-a"},
            "bounds": ((1, 2), (3, 4))}
  expected = {"tune": {"logdir": "logs/PPO/run-b"}, "bounds": [[1, 2], [3, 4]]}
  assert compare_dictionaries(actual, expected, ["backend"]) == (True, [])
  expected["tune"]["logdir"] = "logs/DQN/run-b"
  assert compare_dictionaries(actual, expected, ["backend"]) == (False, ["logdir"])


@pytest.mark.parametrize(("training_counts", "expected_status"), [((2, 2), 0), ((1, 2), 1)])
def test_regression_cli_exit_status(monkeypatch, training_counts, expected_status):
  import runpy
  from RL4CC.utilities import regression_tests

  monkeypatch.setattr(regression_tests.test_generators, "main", lambda: (1, 1))
  monkeypatch.setattr(regression_tests.test_training_experiment, "main", lambda: training_counts)
  with pytest.raises(SystemExit) as exit_status:
    runpy.run_module("RL4CC.run_regression_tests", run_name="__main__")
  assert exit_status.value.code == expected_status


def test_missing_reference_skips_dependent_restore(tmp_path):
  from RL4CC.log_and_report.rl4cc_logger import Logger
  from RL4CC.utilities.regression_tests.test_training_experiment import test_training_experiment

  experiment = tmp_path / "PPOtraining"
  experiment.mkdir()
  (experiment / "exp_config.json").write_text('{"algorithm": "PPO"}')
  counts = test_training_experiment(
    Logger(), experiment.name, str(tmp_path), str(tmp_path / "missing"), "avg", 1e-5
  )
  assert counts == (0, 2)
