from RL4CC.algorithms.backends.morl_algorithm_full_run_backend import MORLAlgorithmFullRunBackend

from morl_baselines.common.pareto import filter_pareto_dominated
from morl_baselines.common.performance_indicators import (
  hypervolume, expected_utility, cardinality, igd, maximum_utility_loss
)
from morl_baselines.common.weights import equally_spaced_weights
from morl_baselines.common.evaluation import policy_evaluation_mo

from gymnasium.wrappers.utils import RunningMeanStd
import gymnasium as gym

from copy import deepcopy
import numpy as np
import torch
import os


class DeterministicPolicy:
    def __init__(self, agent):
        self.agent = agent
        self.gamma = agent.gamma
   
    def eval(self, observation, weight_vector):
        obs_tensor = torch.as_tensor(observation).float().unsqueeze(0).to(self.agent.device)
        with torch.no_grad():
            action = self.agent.networks.actor_mean(obs_tensor)
        return action[0].cpu().numpy()

class PGMORLAlgorithmBackend(MORLAlgorithmFullRunBackend):
  """
  Backend for MORL-Baselines::PGMORL (population-based, full-run algorithm)
  """
  def get_train_arguments(self) -> dict:
    """
    Arguments for `PGMORL.train()`
    """
    return {
      "total_timesteps": self.additional_params["total_timesteps"],
      "eval_env": self.eval_env,
      "ref_point": self.additional_params["ref_point"],
      "known_pareto_front": self.evaluation_config.get("known_pareto_front"),
      "num_eval_weights_for_eval": self.evaluation_config["num_eval_weights_for_eval"],
    }

  def evaluate(self) -> dict:
    """
    Evaluate every policy in PGMORL's Pareto archive with its own weights
    """
    num_episodes = self.evaluation_config["num_eval_episodes_for_front"]
    eval_weights = []
    results = []
    current_front = []
    for agent in self.algo.archive.individuals:
      weights = self.get_weights(agent)
      res = policy_evaluation_mo(
        DeterministicPolicy(agent), 
        self.eval_env, 
        w = weights, 
        rep = num_episodes
      )
      eval_weights.append(weights)
      results.append(list(res))
      current_front.append(res[3])      # discounted vector return
    return {
      "eval_weights": eval_weights,
      "eval_res": results,
      "current_front": current_front,
      "eval_metrics": self.compute_front_metrics(current_front)
    }

  def compute_front_metrics(self, current_front: list) -> list:
    """
    Same metrics as `log_all_multi_policy_metrics`, without using wandb
    as PGMORL closes wandb at the end of training
    """
    front = list(filter_pareto_dominated(current_front))
    weights = equally_spaced_weights(
      self.algo.reward_dim,
      n = self.evaluation_config["num_eval_weights_for_eval"]
    )
    metrics = {
      "eval/hypervolume": hypervolume(self.additional_params["ref_point"], front),
      "eval/eum": expected_utility(front, weights_set = weights),
      "eval/cardinality": cardinality(front),
      "global_step": self.algo.global_step,
    }
    known_front = self.evaluation_config.get("known_pareto_front")
    if known_front is not None:
      metrics["eval/igd"] = igd(known_front, front)
      metrics["eval/mul"] = maximum_utility_loss(
        front, reference_set = known_front, weights_set = weights
      )
    front_table = [
      {f"objective_{i + 1}": float(v) for i, v in enumerate(point)}
      for point in front
    ]
    return [metrics, {"eval/front": front_table}]

  def compute_single_action(
      self,
      obs,
      explore: bool = False,
      weight: np.ndarray = None
    ):
    if weight is None:
      raise ValueError("A weight vector is required for MORL algorithms")
    agent = self.select_policy(weight)
    obs = self.normalize_observation(np.asarray(obs))
    obs = torch.as_tensor(obs).float().unsqueeze(0).to(agent.device)
    with torch.no_grad():
      if explore:
        # sample from the policy's Gaussian
        action, _, _, _ = agent.networks.get_action_and_value(obs)
      else:
        # most likely action: the Gaussian's mean
        action = agent.networks.actor_mean(obs)
    action = action[0].cpu().numpy()
    return np.clip(action, self.eval_env.action_space.low, self.eval_env.action_space.high)

  def select_policy(self, weight: np.ndarray):
    """
    Pick the archive policy with the best scalarized result for `weight`
    """
    scores = [np.dot(ev, weight) for ev in self.algo.archive.evaluations]
    return self.algo.archive.individuals[int(np.argmax(scores))]

  def save_checkpoint(self, manual: bool = False, path: str = None) -> str:
    """
    Save the policies in PGMORL's Pareto archive (networks, weights and
    evaluations). This allows reusing the trained policies, not resuming
    training
    """
    checkpoint_dir = path if path is not None else os.path.join(
      self.logdir, f"checkpoints/{self.last_iteration()}"
    )
    os.makedirs(checkpoint_dir, exist_ok = True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{self.generator.algo}.tar")
    normalizer = self.get_eval_normalizer()
    torch.save(
      {
        "weights": [self.get_weights(agent) for agent in self.algo.archive.individuals],
        "evaluations": self.algo.archive.evaluations,
        "networks": [
          agent.networks.state_dict() for agent in self.algo.archive.individuals
        ],
        "obs_rms": {
            "mean": np.array(normalizer.obs_rms.mean),
            "var": np.array(normalizer.obs_rms.var),
            "count": float(np.array(normalizer.obs_rms.count)),
        },
      },
      checkpoint_file
    )
    self.logger.log(
      f"PGMORL archive policies saved in: '{checkpoint_file}'", 1
    )
    return checkpoint_file

  def load_checkpoint(self, path: str, **kwargs):
    """
    Restore the archive policies (for evaluation and inference only:
    PGMORL's `train()` always restarts from warmup, so training cannot resume)
    """
    if not os.path.exists(path):
      raise FileNotFoundError(f"ERROR: checkpoint path {path} does not exist")
    checkpoint = torch.load(path, weights_only = False)
    self.algo.archive.individuals = []
    self.algo.archive.evaluations = []
    for weights, evaluation, network_state in zip(
        checkpoint["weights"], checkpoint["evaluations"], checkpoint["networks"]
      ):
      agent = deepcopy(self.algo.agents[0])        # same architecture
      agent.networks.load_state_dict(network_state)
      agent.change_weights(weights)
      agent.np_weights = weights
      self.algo.archive.individuals.append(agent)
      self.algo.archive.evaluations.append(evaluation)
    stats = checkpoint["obs_rms"]
    rms = RunningMeanStd(shape = stats["mean"].shape)
    rms.mean, rms.var, rms.count = stats["mean"], stats["var"], stats["count"]
    self.get_eval_normalizer().obs_rms = rms
    self.training_done = True                      # don't retrain on top
    self.logger.warn(
      "PGMORL policies loaded for evaluation/inference; training cannot resume"
    )
  
  def get_weights(self, agent) -> np.ndarray:
    """
    Current scalarization weights of a policy (`np_weights` is not updated
    by MORL-Baselines when PGMORL reassigns weights)
    """
    return agent.weights.detach().cpu().numpy()

  def get_eval_normalizer(self):
    """
    The `NormalizeObservation` wrapper of the evaluation env
    """
    wrapper = self.eval_env
    while not isinstance(wrapper, gym.wrappers.NormalizeObservation):
      wrapper = wrapper.env
    return wrapper
  
  def normalize_observation(self, observation):
    """
    Normalize the provided observation using the evaluation env's normalizer
    """
    normalizer = self.get_eval_normalizer()
    observation = (observation - normalizer.obs_rms.mean) / np.sqrt(normalizer.obs_rms.var + normalizer.epsilon)
    return np.clip(observation, -10, 10)
