import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from gymnasium.spaces import Box, Dict
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.connectors.agent.obs_preproc import ObsPreprocessorConnector
from ray.rllib.connectors.connector import ConnectorContext
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.policy.sample_batch import DEFAULT_POLICY_ID

from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.algorithms.generators.tune_config_generator import TuneConfigGenerator
from RL4CC.algorithms.tuner import Tuner


def test_tune_configuration(tmp_path):
  config = {"num_tune_trials": 1, "metric": "score", "mode": "max"}
  search, run = TuneConfigGenerator().generate(
    config, {"training_iteration": 1}, str(tmp_path),
    checkpoint_config={"checkpoint_at_end": True}
  )
  assert search.metric == "score" and search.num_samples == 1
  assert run.checkpoint_config.checkpoint_at_end
  if hasattr(tune, "RunConfig"):
    assert isinstance(run, tune.RunConfig)
    assert isinstance(run.checkpoint_config, tune.CheckpointConfig)


def test_dqn_tuner_retains_generator_trainable_on_restore(tmp_path):
  tuner = Tuner(
    "DQN", env_config={"env_name": "CartPole-v1"}, storage_path=str(tmp_path),
    tune_config={"num_tune_trials": 1, "metric": "score", "mode": "max"},
    stopping_criterion={"training_iteration": 1},
  )
  trainable = tuner.algo_config_generator.tune_trainable
  assert tuner.tuner._local_tuner.trainable == trainable
  restored = Tuner("DQN", checkpoint_path=str(tmp_path / tuner.run_config.name))
  assert restored.tuner._local_tuner.trainable == trainable


@pytest.mark.parametrize("multiagent", [False, True])
@pytest.mark.parametrize("space_kind", ["vector", "flattened_dict", "raw_dict"])
def test_served_action_uses_policy_observation_space(
    tmp_path, monkeypatch, multiagent, space_kind
  ):
  pytest.importorskip("fastapi")
  observation = {"time": [1.25]}
  vector = Box(-10., 10., (1,), dtype=np.float32)
  space = vector if space_kind == "vector" else Dict({"time": vector})
  policy_space = (get_preprocessor(space)(space).observation_space
                  if space_kind == "flattened_dict" else space)
  connector = ObsPreprocessorConnector(ConnectorContext(observation_space=policy_space))

  def compute_action(obs, explore):
    np.testing.assert_array_equal(obs["time"] if space_kind == "raw_dict" else obs, [1.25])
    assert explore
    return np.int64(1), [], {}

  policy = SimpleNamespace(observation_space=policy_space,
    agent_connectors={ObsPreprocessorConnector: [connector]},
    compute_single_action=compute_action)
  algorithm = object.__new__(Algorithm)
  algorithm.algo_config = PPOConfig().multi_agent(
    policies={"agent_0", "agent_1"} if multiagent else {DEFAULT_POLICY_ID})
  algorithm.get_policy = lambda policy_id=None: policy
  config = tmp_path / "config.json"
  config.write_text('{"algorithm":"PPO"}')
  monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
  monkeypatch.setenv("CONFIGURATION_FILE", str(config))
  with patch("RL4CC.algorithms.algorithm.Algorithm", return_value=algorithm):
    server = runpy.run_module("RL4CC.serve.rl_agent_server")
  request = server["ActionRequest"](
    observation={"agent_1": observation} if multiagent else observation,
    agent_parameters={"explore": True}
  )
  response = server["post_action_request"](request)
  assert response.body == (b'{"agent_1":1}' if multiagent else b"1")
