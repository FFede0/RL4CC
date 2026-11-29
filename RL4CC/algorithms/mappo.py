from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.models import ModelCatalog
from RL4CC.models.centralized_critic_model import CCPPOTorchPolicy, action_width

from ray.rllib.algorithms.ppo import PPO, PPOConfig


class MAPPO(PPO):
  @classmethod
  def get_default_policy_class(cls, config):
    return CCPPOTorchPolicy
  
  @classmethod
  def get_default_config(cls) -> AlgorithmConfig:
    return MAPPOConfig()


class MAPPOConfig(PPOConfig):
  def __init__(self, algo_class = None):
    super().__init__(algo_class = algo_class or MAPPO)
    if hasattr(self, "api_stack"):
      # CCPPOTorchPolicy uses a ModelV2 centralized critic.
      self.api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
    self.model["custom_model"] = "centralizedcritic"

  def get_multi_agent_setup(self, **kwargs):
    policies, is_policy_to_train = super().get_multi_agent_setup(**kwargs)
    critics = [pid for pid, spec in policies.items()
               if spec.config.model.get("custom_model") == "centralizedcritic"]
    if not critics:
      return policies, is_policy_to_train
    widths = {}
    for pid, spec in policies.items():
      preprocessor = ModelCatalog.get_preprocessor_for_space(spec.observation_space, spec.config.model)
      widths[pid] = (preprocessor.size, action_width(spec.action_space))

    if len(set(widths.values())) > 1:
      for pid in critics:
        options = policies[pid].config.model["custom_model_config"]
        peers = [width for other, width in widths.items() if other != pid]
        if options.get("mode") == "avg":
          if len(set(peers)) > 1:
            raise ValueError("MAPPO cannot average different opponent widths; use mode='concat'")
          options["opponent_widths"] = peers[0]
        else:
          options["opponent_widths"] = tuple(map(sum, zip(*peers)))
    return policies, is_policy_to_train
