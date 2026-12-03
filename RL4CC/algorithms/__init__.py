import RL4CC.log_and_report
import RL4CC.environment
import RL4CC.models

try:
  from RL4CC.algorithms.mappo import MAPPOConfig

  from ray.rllib.algorithms.registry import (
    ALGORITHMS_CLASS_TO_NAME,
    POLICIES,
    ALGORITHMS
  )

  def _import_mappo():
    import RL4CC.algorithms.mappo as mappo
    return mappo.MAPPO, mappo.MAPPO.get_default_config()

  ALGORITHMS_CLASS_TO_NAME["MAPPO"] = "MAPPO"
  ALGORITHMS["MAPPO"] = _import_mappo
  POLICIES["CCPPOTorchPolicy"] = RL4CC.models.centralized_critic_model.CCPPOTorchPolicy
except ImportError:
  pass

# Ray RLlib learners as MORL/D population members
try:
  import RL4CC.algorithms.morld_ray_policy
except ImportError:
  pass
