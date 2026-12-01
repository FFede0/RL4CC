import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from RL4CC.experiments.federated_train import FederatedTrainingExperiment
from RL4CC.experiments.gossip_train import GossipTrainingExperiment


@pytest.fixture
def config(tmp_path):
  agents = ["a", "b", "c"]
  return {
    "algorithm": "PPO",
    "env_config": {"agents": agents, "neighborhood": {
      agent: [peer for peer in agents if peer != agent] for agent in agents}},
    "ray_config": {},
    "logdir": str(tmp_path),
    "stopping_criteria": {"max_iterations": 1, "max_federation_rounds": 2},
    "private_layers": ["policy.private"],
  }


@pytest.fixture
def weights():
  models = {
    agent: {
      "policy.shared": np.array([value, value + 1.]),
      "policy.private.bias": np.array([value]),
      "value.bias": np.array([value]),
      "policy.head": np.array([value]),
    }
    for agent, value in zip(("a", "b", "c"), (1., 5., 12.))
  }
  models["a"]["policy.head"] = np.array([7., 8.])
  models["a"]["policy.private.a_only"] = np.array([10.])
  models["b"]["value.b_only"] = np.array([11.])
  models["b"]["policy.partial"] = np.array([15.])
  models["c"]["policy.partial"] = np.array([30.])
  return models


def round_trip(experiment, weights):
  loaded = {}
  algo = SimpleNamespace(get_weights=lambda: weights, set_weights=loaded.update)
  experiment.on_iteration_start(algo, 1)
  experiment.on_iteration_end(algo, 1)
  experiment.first_round = False
  experiment.on_iteration_start(algo, 2)
  return loaded


@pytest.mark.parametrize("all_networks", [False, True])
def test_federated_models_keep_local_layers(config, weights, all_networks):
  if not all_networks:
    config["networks_to_aggregate"] = ["policy"]
  loaded = round_trip(FederatedTrainingExperiment(exp_config=config), weights)
  assert loaded.keys() == weights.keys()
  for agent, model in weights.items():
    assert loaded[agent].keys() == model.keys()
    expected = {**model, "policy.shared": [6., 7.]}
    if all_networks:
      expected["value.bias"] = [6.]
    for layer, value in expected.items():
      np.testing.assert_array_equal(loaded[agent][layer], value)


def test_gossip_replaces_only_compatible_shared_layers(config, weights):
  config.update(networks_to_aggregate=["policy"], n_models_to_share=2)
  loaded = round_trip(GossipTrainingExperiment(exp_config=config), weights)
  expected_shared = {"a": [8.5, 9.5], "b": [6.5, 7.5], "c": [3., 4.]}
  assert loaded.keys() == weights.keys()
  for agent, model in weights.items():
    expected = {**model, "policy.shared": expected_shared[agent]}
    for layer, value in expected.items():
      np.testing.assert_array_equal(loaded[agent][layer], value)
    assert loaded[agent].keys() == model.keys()


def test_gossip_samples_a_repeatable_subset_and_records_its_contributors(config):
  agents = ["a", "b", "c", "d"]
  neighborhood = {agent: [p for p in agents if p != agent] for agent in agents}
  config["env_config"].update(agents=agents, neighborhood=neighborhood)
  config.update(n_models_to_share=2, exp_seed=777)
  weights = {agent: {"policy": np.array([2. ** i])} for i, agent in enumerate(agents)}
  pairings = []
  for _ in range(2):
    experiment = GossipTrainingExperiment(exp_config=config)
    loaded = round_trip(experiment, weights)
    path = Path(experiment.federation_folder) / "round_1" / "who_receives_from_whom.json"
    pairs = json.loads(path.read_text())
    assert pairs.keys() == neighborhood.keys()
    for agent, donors in pairs.items():
      assert len(donors) == len(set(donors)) == 2
      assert set(donors) <= set(neighborhood[agent])
      left, right = donors
      expected = (weights[left]["policy"] + weights[right]["policy"]) / 2
      np.testing.assert_array_equal(loaded[agent]["policy"], expected)
    pairings.append(pairs)
  assert pairings[0] == pairings[1]


def test_gossip_without_sampled_neighbors_keeps_the_receivers_weights(config):
  config["env_config"] = {"agents": ["a"], "neighborhood": {"a": []}}
  config["n_models_to_share"] = 0
  weights = {"a": {"policy": np.array([4., 9.])}}
  experiment = GossipTrainingExperiment(exp_config=config)
  loaded = round_trip(experiment, weights)
  np.testing.assert_array_equal(loaded["a"]["policy"], [4., 9.])


def test_gossip_custom_aggregation_receives_only_sampled_models(config):
  class MaxGossip(GossipTrainingExperiment):
    def aggregate_shared_weights(self, weights, agents, shared_network_layer):
      return {
        key: np.maximum.reduce([model[key] for model in weights.values()])
        for key in shared_network_layer
      }

  config["n_models_to_share"] = 2
  weights = {agent: {"w": np.array([v])} for agent, v in zip("abc", (1., 5., 12.))}
  loaded = round_trip(MaxGossip(exp_config=config), weights)
  np.testing.assert_array_equal(loaded["c"]["w"], [5.])
