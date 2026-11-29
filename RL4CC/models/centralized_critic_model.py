try:
  from ray.rllib.examples._old_api_stack.models.centralized_critic_models import (
    TorchCentralizedCriticModel
  )
except ModuleNotFoundError:
  from ray.rllib.examples.models.centralized_critic_models import (
    TorchCentralizedCriticModel
  )
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.evaluation.postprocessing import compute_advantages
from ray.rllib.utils.torch_utils import convert_to_torch_tensor
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.misc import SlimFC

from gymnasium.spaces.utils import flatdim

torch, nn = try_import_torch()
import numpy as np


def action_width(space):
  # RLlib stores one scalar per discrete action (also inside Dict and Tuple).
  _, shape = ModelCatalog.get_action_shape(space, framework="torch")
  return int(np.prod(shape[1:]))


def _opponent_widths(config, obs_width, act_width):
  if "opponent_widths" in config:
    return config["opponent_widths"]
  count = 1 if config.get("mode") == "avg" else config.get("n_agents", 2) - 1
  return obs_width * count, act_width * count


class CentralizedValueMixin:
  """Add method to evaluate the central value function from the model."""
  def __init__(self):
    self.compute_central_vf = self.model.central_value_function


class CCPPOTorchPolicy(CentralizedValueMixin, PPOTorchPolicy):
  def __init__(self, observation_space, action_space, config):
    self.OPPONENT_OBS = "opponent_obs"
    self.OPPONENT_ACTION = "opponent_action"
    PPOTorchPolicy.__init__(self, observation_space, action_space, config)
    CentralizedValueMixin.__init__(self)

  def set_state(self, state):
    if isinstance(self.model, CustomTorchCCModel) and self.model._matches_legacy_critic(state):
      # RLlib loads optimizer slots before weights. Keep the exact trained graph
      # and parameter order on every tower before handing the state back to PPO.
      removed = set(self.model.central_vf[-2].parameters())
      for tower in self.model_gpu_towers:
        del tower.central_vf[-2]
      indices = {p: i for i, p in enumerate(self.model.parameters())}
      for i, optimizer in enumerate(self._optimizers):
        for p in removed:
          optimizer.state.pop(p, None)
        for group in optimizer.param_groups:
          group["params"] = [p for p in group["params"] if p not in removed]
        self.multi_gpu_param_groups[i] = {
          indices[p] for group in optimizer.param_groups for p in group["params"]
        }
    super().set_state(state)

  def _centralized_critic_postprocessing(
      self, sample_batch, other_agent_batches = None, episode = None
    ):
    """
    Grabs the opponent obs/act and includes it in the experience train_batch,
    and computes GAE using the central vf predictions.
    """
    # get model configuration info
    custom_model_config = self.config["model"].get("custom_model_config", {})
    mode = custom_model_config.get("mode", "concat")
    # run postprocessing
    if hasattr(self, "compute_central_vf"):
      assert other_agent_batches is not None
      # Keep the historical feature order for existing homogeneous checkpoints.
      agents = other_agent_batches.keys()
      if "opponent_widths" in custom_model_config:
        agents = sorted(agents)
      opponent_batches = [other_agent_batches[agent][-1] for agent in agents]
      # separate lists of observations and actions
      op_obs_list = [b[SampleBatch.CUR_OBS] for b in opponent_batches]
      op_act_list = [b[SampleBatch.ACTIONS].reshape(len(b[SampleBatch.OBS]), -1)
                     for b in opponent_batches]
      # -- define observations and actions
      opponent_obs, opponent_actions = None, None
      if mode == "avg":
        # --- average
        opponent_obs = np.mean(np.stack(op_obs_list, axis=0), axis=0)
        opponent_actions = np.mean(np.stack(op_act_list, axis=0), axis=0)
      elif mode == "concat":
        # --- concatenate along feature dimension
        opponent_obs = np.concatenate(op_obs_list, axis = 1)
        opponent_actions = np.concatenate(op_act_list, axis = 1)
      # record the opponent obs and actions in the trajectory
      sample_batch[self.OPPONENT_OBS] = opponent_obs
      sample_batch[self.OPPONENT_ACTION] = opponent_actions
      # overwrite default VF prediction with the central VF
      sample_batch[SampleBatch.VF_PREDS] = (
        self.compute_central_vf(
          convert_to_torch_tensor(
            sample_batch[SampleBatch.CUR_OBS], self.device
          ),
          convert_to_torch_tensor(
            sample_batch[self.OPPONENT_OBS], self.device
          ),
          convert_to_torch_tensor(
            sample_batch[self.OPPONENT_ACTION], self.device
          ),
        ).cpu().detach().numpy()
      )
    else:
      # RLlib traces the loss with a dummy batch before any opponents act.
      obs = sample_batch[SampleBatch.CUR_OBS]
      actions = sample_batch[SampleBatch.ACTIONS]
      obs_width, act_width = _opponent_widths(
        custom_model_config, int(np.prod(obs.shape[1:])), int(np.prod(actions.shape[1:]))
      )
      sample_batch[self.OPPONENT_OBS] = np.zeros((len(obs), obs_width), dtype=obs.dtype)
      sample_batch[self.OPPONENT_ACTION] = np.zeros((len(actions), act_width), dtype=actions.dtype)
      sample_batch[SampleBatch.VF_PREDS] = np.zeros_like(
        sample_batch[SampleBatch.REWARDS], dtype=np.float32
      )
    # record if completed
    completed = sample_batch[SampleBatch.TERMINATEDS][-1]
    if completed:
      last_r = 0.0
    else:
      last_r = sample_batch[SampleBatch.VF_PREDS][-1]
    # compute advantage
    train_batch = compute_advantages(
      sample_batch,
      last_r,
      self.config["gamma"],
      self.config["lambda"],
      use_gae = self.config["use_gae"]
    )
    return train_batch

  def _loss_with_central_critic(self, model, dist_class, train_batch):
    # save original value function
    vf_saved = model.value_function
    # calculate loss with a custom value function
    central_values = model.central_value_function(
      train_batch[SampleBatch.CUR_OBS],
      train_batch[self.OPPONENT_OBS],
      train_batch[self.OPPONENT_ACTION],
    )
    self._central_value_out = central_values
    model.value_function = lambda: central_values
    try:
      return super().loss(model, dist_class, train_batch)
    finally:
      model.value_function = vf_saved

  def loss(self, model, dist_class, train_batch):
    return self._loss_with_central_critic(model, dist_class, train_batch)

  def postprocess_trajectory(
      self, sample_batch, other_agent_batches = None, episode = None
    ):
    return self._centralized_critic_postprocessing(
      sample_batch, other_agent_batches, episode
    )


class CustomTorchCCModel(TorchCentralizedCriticModel):
  def __init__(self, obs_space, action_space, num_outputs, model_config, name):
    super().__init__(
      obs_space, action_space, num_outputs, model_config, name
    )
    # get model configuration info
    custom_model_config = model_config.get("custom_model_config", {})
    fcnet_hiddens = custom_model_config.get("central_vf_fcnet_hiddens", [16])
    fcnet_act = custom_model_config.get("central_vf_fcnet_activation", "tanh")
    obs_width = flatdim(obs_space)
    opponent_widths = _opponent_widths(custom_model_config, obs_width, action_width(action_space))
    input_size = obs_width + sum(opponent_widths)
    layers = []
    for width in fcnet_hiddens:
      layers.append(SlimFC(input_size, width, activation_fn=fcnet_act))
      input_size = width
    self.central_vf = nn.Sequential(*layers, SlimFC(input_size, 1))

  def _matches_legacy_critic(self, state):
    config = (state.get("policy_spec") or {}).get("config") or {}
    model_options = config.get("model", {}).get("custom_model_config", {})
    widths = model_options.get("central_vf_fcnet_hiddens", ())
    if len(widths) < 2 or widths[-2] != widths[-1] or len(self.central_vf) != len(widths) + 1:
      return False
    # The historical layout omitted the last hidden layer. It could train only
    # when the two final configured widths matched.
    legacy = nn.Sequential(*list(self.central_vf)[:-2], self.central_vf[-1])
    expected = {"central_vf." + k: v.shape for k, v in legacy.state_dict().items()}
    actual = {k: v.shape for k, v in state["weights"].items() if k.startswith("central_vf.")}
    return actual == expected

  def forward(self, input_dict, state, seq_lens):
    model_out, _ = self.model.forward(input_dict, state, seq_lens)
    return model_out, []

  def central_value_function(self, obs, opponent_obs, opponent_actions):
    # obs:             [B, obs_dim]
    # opponent_obs:    [B, N*obs_dim] or [B, obs_dim] (if averaged)
    # opponent_actions:[B, N*act_dim] or [B, act_dim]
    input_ = torch.cat(
      [
        obs,
        opponent_obs,
        opponent_actions,
      ],
      1,
    ).float()
    return torch.reshape(self.central_vf(input_), [-1])
