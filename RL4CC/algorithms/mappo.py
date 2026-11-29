from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from RL4CC.models.centralized_critic_model import CCPPOTorchPolicy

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
