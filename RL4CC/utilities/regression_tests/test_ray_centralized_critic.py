import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Dict, Discrete
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.policy import Policy, PolicySpec
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.spaces.simplex import Simplex
from ray.tune.registry import register_env

from RL4CC.algorithms.generators_factory import ACGfactory
from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.algorithms.mappo import CCPPOTorchPolicy
from RL4CC.environment import BaseMultiAgentEnvironment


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


class MixedActionEnvironment(BaseMultiAgentEnvironment):
  def define_action_spaces(self):
    self._action_space = Dict({
      agent: Dict({"replicas": Discrete(width), "route": Simplex((width,))})
      for agent, width in zip(self.agents, (2, 3))
    })


@pytest.mark.parametrize("env_name", ["BaseMultiAgentEnvironment", "MixedActionEnvironment"])
def test_mappo_trains_and_restores_both_agent_policies(tmp_path, ray_runtime, env_name):
  register_env("MixedActionEnvironment", lambda config: MixedActionEnvironment(config))
  algo = Algorithm(
    "MAPPO", logdir=str(tmp_path), eval_interval=1,
    env_config={"env_name": env_name, "agents": ["a", "b"],
                "min_time": 0, "max_time": 4, "time_step": 1},
    ray_config={"num_rollout_workers": 0, "duration_unit": "timesteps",
                "duration_per_worker": 8, "batch_size": 4, "num_train_batches": 1,
                "evaluation_num_workers": 0, "evaluation_duration_per_worker": 1,
                "callbacks_class": "RL4CC.callbacks.base_callbacks.BaseCallbacks",
                "training": {"model": {"fcnet_hiddens": [8],
                                       "custom_model_config": {"central_vf_fcnet_hiddens": [8, 4]}}}},
  )
  algo.build()
  try:
    result = algo.train()
    assert np.isfinite(result["evaluation"]["env_runners"]["episode_reward_mean"])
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


def test_unequal_hidden_widths_produce_one_value_per_timestep():
  policy = make_policy(hiddens=(8, 4))
  batch = trajectory(policy)
  assert batch[SampleBatch.VF_PREDS].shape == (2,)


def test_repeated_hidden_widths_include_every_configured_layer():
  policy = make_policy(hiddens=(8, 8))
  assert [m.out_features for m in policy.model.central_vf.modules()
          if isinstance(m, torch.nn.Linear)] == [8, 8, 1]


def mixed_policy_specs(mode, agents=("a", "b", "c")):
  spaces = {
    pid: PolicySpec(observation_space=Box(-1, 1, (width,), dtype=np.float32),
                    action_space=Dict({"route": Simplex((width,)), "replicas": Discrete(3)}))
    for pid, width in zip(agents, (2, 3, 4))
  }
  config = ACGfactory.create("MAPPO").generate_algo_config(
    {"env_name": "BaseMultiAgentEnvironment", "agents": list(spaces)},
    {"training": {"model": {"fcnet_hiddens": [4], "custom_model_config": {"mode": mode}}}},
  )
  return config.get_multi_agent_setup(policies=spaces)[0]


def test_mixed_spaces_feed_the_critic_and_survive_policy_restore(tmp_path):
  specs = mixed_policy_specs("concat")
  spec = specs["a"]
  policy = CCPPOTorchPolicy(spec.observation_space, spec.action_space, spec.config.to_dict())
  others = {}
  for agent, width in (("c", 4), ("b", 3)):
    others[agent] = (agent, None, SampleBatch({
      SampleBatch.OBS: np.full((2, width), 1 / width, dtype=np.float32),
      SampleBatch.ACTIONS: np.ones((2, width + 1), dtype=np.float32),
    }))
  own = SampleBatch({
    SampleBatch.OBS: np.zeros((2, 2), dtype=np.float32),
    SampleBatch.REWARDS: np.ones(2, dtype=np.float32),
    SampleBatch.TERMINATEDS: np.array([False, True]),
  })
  batch = policy.postprocess_trajectory(own, others)
  np.testing.assert_allclose(batch[policy.OPPONENT_OBS], [[1/3]*3 + [1/4]*4] * 2)
  assert batch[policy.OPPONENT_ACTION].shape == (2, 9)
  predictions = batch[SampleBatch.VF_PREDS].copy()
  assert np.isfinite(predictions).all()
  policy.export_checkpoint(str(tmp_path))
  restored = Policy.from_checkpoint(str(tmp_path))
  np.testing.assert_array_equal(restored.postprocess_trajectory(own, others)[SampleBatch.VF_PREDS],
                                predictions)


def test_averaging_different_opponent_widths_fails_at_setup():
  with pytest.raises(ValueError, match="concat"):
    mixed_policy_specs("avg")


def test_two_different_policies_can_average_a_single_opponent():
  specs = mixed_policy_specs("avg", agents=("a", "b"))
  spec = specs["a"]
  policy = CCPPOTorchPolicy(spec.observation_space, spec.action_space, spec.config.to_dict())
  values = policy.model.central_value_function(torch.ones(2, 2), torch.ones(2, 3), torch.ones(2, 4))
  assert values.shape == (2,)
