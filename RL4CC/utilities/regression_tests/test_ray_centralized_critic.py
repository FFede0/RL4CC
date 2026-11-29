import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Discrete
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch

from RL4CC.algorithms.generators_factory import ACGfactory
from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.algorithms.mappo import CCPPOTorchPolicy


def make_policy(mode="concat", hiddens=(4,)):
  config = ACGfactory.create("MAPPO").generate_algo_config(
    {"env_name": "BaseMultiAgentEnvironment", "agents": ["a", "b", "c"]},
    {"training": {"model": {"fcnet_hiddens": [4], "custom_model_config": {
      "mode": mode, "central_vf_fcnet_hiddens": list(hiddens),
    }}}},
  ).to_dict()
  config.update({"gamma": 0.5, "lambda": 1.0, "vf_clip_param": 100.0})
  return CCPPOTorchPolicy(Box(-1, 1, (2,), dtype=np.float32), Discrete(3), config)


def trajectory(policy):
  own = SampleBatch({
    SampleBatch.OBS: np.array([[0, 1], [1, 0]], dtype=np.float32),
    SampleBatch.ACTIONS: np.array([0, 1]),
    SampleBatch.REWARDS: np.array([1, -2], dtype=np.float32),
    SampleBatch.TERMINATEDS: np.array([False, True]),
    SampleBatch.ACTION_LOGP: np.full(2, -np.log(3), dtype=np.float32),
    SampleBatch.ACTION_DIST_INPUTS: np.zeros((2, 3), dtype=np.float32),
  })
  others = {
    "b": ("b", policy, SampleBatch({
      SampleBatch.OBS: np.array([[1, 0], [0, 1]], dtype=np.float32),
      SampleBatch.ACTIONS: np.array([0, 2]),
    })),
    "c": ("c", policy, SampleBatch({
      SampleBatch.OBS: np.array([[0, -1], [1, 0]], dtype=np.float32),
      SampleBatch.ACTIONS: np.array([1, 0]),
    })),
  }
  return policy.postprocess_trajectory(own, others)


@pytest.mark.parametrize("mode, observations, actions", [
  ("concat", [[1, 0, 0, -1], [0, 1, 1, 0]], [[0, 1], [2, 0]]),
  ("avg", [[0.5, -0.5], [0.5, 0.5]], [[0.5], [1]]),
])
def test_opponent_trajectories_drive_value_predictions_and_advantages(mode, observations, actions):
  policy = make_policy(mode)
  batch = trajectory(policy)
  np.testing.assert_array_equal(batch[policy.OPPONENT_OBS], observations)
  np.testing.assert_array_equal(batch[policy.OPPONENT_ACTION], actions)
  with torch.no_grad():
    values = policy.model.central_value_function(
      torch.as_tensor(batch[SampleBatch.OBS]), torch.tensor(observations), torch.tensor(actions)
    ).numpy()
  np.testing.assert_allclose(batch[SampleBatch.VF_PREDS], values, atol=1e-6)
  np.testing.assert_allclose(batch[Postprocessing.VALUE_TARGETS], [0, -2], atol=1e-6)
  np.testing.assert_allclose(batch[Postprocessing.ADVANTAGES], [0, -2] - values, atol=1e-6)


def test_ppo_loss_updates_the_critic_on_the_supplied_model_tower():
  policy = make_policy()
  tower = make_policy().model
  batch = trajectory(policy)
  tensors = SampleBatch({key: torch.as_tensor(value) for key, value in batch.items()})
  policy.loss(tower, policy.dist_class, tensors).backward()
  assert all(p.grad is not None and torch.any(p.grad != 0) for p in tower.central_vf.parameters())
  assert all(p.grad is None for p in policy.model.central_vf.parameters())


def test_failed_ppo_loss_restores_the_models_value_function():
  policy = make_policy()
  original = policy.model.value_function
  batch = trajectory(policy)
  del batch[SampleBatch.ACTION_LOGP]
  tensors = SampleBatch({key: torch.as_tensor(value) for key, value in batch.items()})
  with pytest.raises(KeyError, match=SampleBatch.ACTION_LOGP):
    policy.loss(policy.model, policy.dist_class, tensors)
  assert policy.model.value_function == original


def test_checkpoint_restores_the_next_critic_update(tmp_path):
  policy = make_policy(hiddens=(8, 8))
  batch = trajectory(policy)
  policy.learn_on_batch(batch)
  policy.export_checkpoint(str(tmp_path))
  restored = Policy.from_checkpoint(str(tmp_path))
  before = trajectory(restored)[SampleBatch.VF_PREDS]
  policy.learn_on_batch(batch)
  restored.learn_on_batch(batch)
  after = trajectory(restored)[SampleBatch.VF_PREDS]
  assert not np.array_equal(before, after)
  np.testing.assert_array_equal(after, trajectory(policy)[SampleBatch.VF_PREDS])


def test_mappo_trains_and_restores_both_agent_policies(tmp_path, ray_runtime):
  algo = Algorithm(
    "MAPPO", logdir=str(tmp_path),
    env_config={"env_name": "BaseMultiAgentEnvironment", "agents": ["a", "b"],
                "min_time": 0, "max_time": 4, "time_step": 1},
    ray_config={"num_rollout_workers": 0, "duration_unit": "timesteps",
                "duration_per_worker": 8, "batch_size": 4, "num_train_batches": 1,
                "callbacks_class": "RL4CC.callbacks.base_callbacks.BaseCallbacks",
                "training": {"model": {"fcnet_hiddens": [8]}}},
  )
  algo.build()
  try:
    result = algo.train()
    metrics = result.get("env_runners", result)["custom_metrics"]
    for agent in ("a", "b"):
      assert isinstance(algo.get_policy(agent), CCPPOTorchPolicy)
      assert metrics[f"current_time_{agent}_avg_mean"] == pytest.approx(2.5)
    checkpoint = algo.save_checkpoint(path=str(tmp_path / "checkpoint"))
  finally:
    algo.stop()
  restored = Algorithm("MAPPO", checkpoint_path=checkpoint)
  try:
    assert restored.train()["training_iteration"] == 2
  finally:
    restored.stop()


@pytest.mark.xfail(strict=True, raises=RuntimeError,
                   reason="The output expects 4 features but the preceding layer emits 8.")
def test_unequal_hidden_widths_produce_one_value_per_timestep():
  policy = make_policy(hiddens=(8, 4))
  batch = trajectory(policy)
  assert batch[SampleBatch.VF_PREDS].shape == (2,)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Existing [8, 8] checkpoints have a single 8-unit hidden layer.")
def test_repeated_hidden_widths_include_every_configured_layer():
  policy = make_policy(hiddens=(8, 8))
  assert [m.out_features for m in policy.model.central_vf.modules()
          if isinstance(m, torch.nn.Linear)] == [8, 8, 1]
