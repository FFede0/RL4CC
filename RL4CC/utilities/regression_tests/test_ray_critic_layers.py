import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Discrete
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy import Policy

from RL4CC.models.centralized_critic_model import CCPPOTorchPolicy


def make_policy(widths, **overrides):
  config = PPOConfig().framework("torch")
  if hasattr(config, "api_stack"):
    config.api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
  config.training(model={"custom_model": "centralizedcritic", "fcnet_hiddens": [4],
                         "custom_model_config": {"n_agents": 2, "central_vf_fcnet_hiddens": widths}})
  return CCPPOTorchPolicy(Box(-1, 1, (2,), dtype=np.float32), Discrete(2),
                         {**config.to_dict(), **overrides})


def values(policy):
  obs = torch.tensor([[0., 1.], [1., 0.]])
  return policy.model.central_value_function(obs, obs.flip(0), torch.ones(2, 1))


@pytest.mark.parametrize("widths", [[], [4], [8, 4], [8, 8], [8, 4, 2]])
def test_each_hidden_width_is_used(widths):
  policy = make_policy(widths)
  layers = [m for m in policy.model.central_vf.modules() if isinstance(m, torch.nn.Linear)]
  assert [m.out_features for m in layers] == [*widths, 1]
  predictions = values(policy)
  assert predictions.shape == (2,)
  predictions.sum().backward()
  assert all(layer.weight.grad is not None for layer in layers)


def update_critic(policy):
  optimizer = policy._optimizers[0]
  optimizer.zero_grad()
  values(policy).sum().backward()
  optimizer.step()


@pytest.mark.parametrize("recorded_widths", [[8, 8], [8, 4, 4]])
def test_historical_checkpoint_resumes_the_same_optimizer_update(tmp_path, recorded_widths):
  effective_widths = recorded_widths[:-1]
  policy = make_policy(effective_widths)
  update_critic(policy)
  # Older checkpoints recorded the full list but saved one fewer hidden layer.
  policy.config["model"]["custom_model_config"]["central_vf_fcnet_hiddens"] = recorded_widths
  policy.export_checkpoint(str(tmp_path))
  restored = Policy.from_checkpoint(str(tmp_path))
  torch.testing.assert_close(values(restored), values(policy), rtol=0, atol=0)
  update_critic(restored)
  update_critic(policy)
  expected = policy.model.state_dict()
  actual = restored.model.state_dict()
  assert actual.keys() == expected.keys()
  for name in expected:
    torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_different_policy_configuration_is_not_treated_as_a_legacy_checkpoint():
  policy = make_policy([8, 8])
  with pytest.raises((ValueError, RuntimeError)):
    policy.set_state(make_policy([8]).get_state())
  assert len(policy.model.central_vf) == 3


def test_legacy_restore_updates_every_cpu_model_tower():
  old = make_policy([8])
  old.config["model"]["custom_model_config"]["central_vf_fcnet_hiddens"] = [8, 8]
  restored = make_policy([8, 8], _fake_gpus=True, num_gpus=2)
  restored.set_state(old.get_state())
  assert len(restored.model_gpu_towers) == 2
  for tower in restored.model_gpu_towers:
    assert len(tower.central_vf) == 2
  assert restored.multi_gpu_param_groups == [set(range(len(list(restored.model.parameters()))))]
