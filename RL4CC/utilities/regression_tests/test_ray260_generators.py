import json
import unittest
from pathlib import Path

from ray.rllib.algorithms import AlgorithmConfig
from ray.tune.registry import get_trainable_cls

from RL4CC.algorithms.generators_factory import ACGfactory


@unittest.skipUnless(hasattr(AlgorithmConfig, "api_stack"), "requires RLlib's split API stacks")
class RayConfigGeneratorTests(unittest.TestCase):
  def test_registered_mappo_default_config_validates(self):
    config = get_trainable_cls("MAPPO").get_default_config()
    config.validate()
    self.assertEqual(config.model["custom_model"], "centralizedcritic")
    self.assertFalse(config.enable_rl_module_and_learner)
    self.assertFalse(config.enable_env_runner_and_connector_v2)

  def test_existing_algorithm_configuration_files(self):
    fixtures = Path(__file__).resolve().parents[2] / "config_files" / "regression_tests"
    for algorithm in ("PPO", "MAPPO", "DQN", "SAC"):
      with self.subTest(algorithm=algorithm):
        folder = fixtures / f"{algorithm}generator"
        env = json.loads((folder / "env_config.json").read_text())
        params = json.loads((folder / "ray_config.json").read_text())
        generator = ACGfactory.create(algorithm)
        config = generator.generate_algo_config(env, params, eval_interval=5)
        config.validate()
        self.assertFalse(config.enable_rl_module_and_learner)
        self.assertFalse(config.enable_env_runner_and_connector_v2)
        self.assertEqual(config.num_env_runners, params["rollouts"]["num_rollout_workers"])
        if algorithm in ("PPO", "MAPPO"):
          self.assertEqual(config.minibatch_size, params["training"]["batch_size"])
          self.assertEqual(config.num_epochs, params["training"]["num_train_batches"])
        if algorithm in ("DQN", "SAC"):
          self.assertEqual(config.total_train_batch_size, params["training"]["batch_size"])
          self.assertEqual(generator.calculate_rr_weights(config)[1], params["training"]["num_train_batches"])
        self.assertIsInstance(json.loads(generator.to_json(config)), dict)
        if algorithm == "MAPPO":
          self.assertEqual(set(config.policies), set(env["agents"]))
          self.assertEqual(config.model["custom_model_config"]["n_agents"], len(env["agents"]))

  def test_worker_counts_and_per_policy_overrides(self):
    for workers, evaluation_workers in [
        ("num_rollout_workers", "evaluation_num_workers"),
        ("num_env_runners", "evaluation_num_env_runners"),
    ]:
      with self.subTest(workers=workers):
        config = ACGfactory.create("PPO").generate_algo_config(
          {"env_name": "BaseMultiAgentEnvironment", "agents": ["a", "b"]},
          {
            workers: 3, evaluation_workers: 2, "evaluation_duration_per_worker": 4,
            "duration_per_worker": 8, "batch_size": 4, "num_train_batches": 2,
            "multiagent_policies_config": {
              "a": {"sgd_minibatch_size": 2}, "policies_to_train": ["a"]
            },
          },
          eval_interval=1, multiagent=True,
        )
        self.assertEqual(config.train_batch_size, 24)
        self.assertEqual(config.evaluation_duration, 8)
        self.assertEqual(config.policies["a"].config["minibatch_size"], 2)
        self.assertEqual(config.policies_to_train, ["a"])

  def test_dqn_builds_its_validated_replay_buffer(self):
    config = ACGfactory.create("DQN").generate_algo_config({"env_name": "CartPole-v1"})
    config.validate()
    # Exercise the buffer-construction step independently of a running Ray cluster.
    algorithm = object.__new__(config.algo_class)
    buffer = algorithm._create_local_replay_buffer_if_necessary(config)
    self.assertIsInstance(buffer, config.replay_buffer_config["type"])

  def test_default_configs(self):
    for algorithm in ("PPO", "DQN", "SAC"):
      with self.subTest(algorithm=algorithm):
        config = ACGfactory.create(algorithm).generate_algo_config({"env_name": "CartPole-v1"})
        config.validate()
