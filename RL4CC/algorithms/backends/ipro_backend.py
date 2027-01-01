"""One RL4CC iteration owns one complete native IPRO run."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from RL4CC.algorithms.backends.morl_algorithm_backend import MORLAlgorithmBackend


class IPROBackend(MORLAlgorithmBackend):
  def __init__(self, *args, **kwargs):
    self.result = None
    self.started = False
    self.iteration = 1
    self.outer_iterations = 0
    super().__init__(*args, **kwargs)
    # The common backend removes evaluation settings from the train kwargs.
    self.algo_config = (self.algo, self.eval_env, {
      **self.additional_params,
      "evaluation": {k: v for k, v in self.evaluation_config.items()
                     if k != "evaluation_interval"}
    })

  def build(self):
    return self.algo

  def _record_iteration(self, iteration, *metrics):
    self.outer_iterations = iteration

  def train(self):
    if self.result is not None:
      return self.result
    if self.started:
      raise RuntimeError("Cannot restart an incomplete IPRO solve")
    self.started = True
    start = perf_counter()
    try:
      with self.generator.random_state(self.algo.rl4cc_rng):
        self.pareto_set = self.algo.train(
          eval_env=self.eval_env, callback=self._record_iteration, **self.additional_params
        )
    finally:
      self.stop()
    self.iteration += 1
    front = self.algo.get_pareto_front()
    steps = self.algo.env.envs[0].steps
    metrics = {
      "training_time_s": perf_counter() - start,
      "outer_iterations": self.outer_iterations,
      "front_size": len(front),
      "evaluation_steps": self.eval_env.steps,
      "timesteps_total": steps,
    }
    # General IPRO can return before computing its hypervolume and error.
    if self.algo.bounding_box is not None:
      if self.algo.direction == "minimize":
        # Native hv mixes the signed internal front with the public reference.
        # Its indicator expects minimization coordinates. Leave search state alone.
        ref = self.additional_params["ref_point"]
        if ref is None:
          ref = -self.algo.nadir
        metrics["hypervolume"] = float(self.algo.compute_hypervolume(front, np.asarray(ref)))
      else:
        metrics["hypervolume"] = float(self.algo.hv)
      if np.isfinite(self.algo.error):
        metrics["outer_error"] = float(self.algo.error)
    self.result = {
      "training_iteration": self.last_iteration(), **metrics,
      "evaluation": {"current_front": front.tolist(), "eval_metrics": [metrics]}
    }
    if self.logdir:
      pd.DataFrame([{**metrics, "training_iteration": self.last_iteration()}]).to_csv(
        Path(self.logdir) / "progress.csv", index=False
      )
    return self.result

  def evaluate(self):
    if self.result is None:
      raise RuntimeError("Train IPRO before requesting its evaluated front")
    return self.result["evaluation"]

  def stop(self):
    if not self.algo.env.closed:
      try:
        self.algo.env.close()
      finally:
        self.eval_env.close()

  def save_checkpoint(self, manual=False, path=None):
    directory = Path(path) if path else Path(self.logdir) / "checkpoints" / str(self.last_iteration())
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "IPRO.tar"
    torch.save({
      "evaluation": self.evaluate(),
      "pareto_set": [(v.tolist(), policy.state_dict() if isinstance(policy, torch.nn.Module) else None)
                     for v, policy in self.pareto_set],
      "pareto_preferences": [getattr(policy, "ipro_preference", None)
                             for _, policy in self.pareto_set],
      "final_oracle": self.algo.agent.agent.state_dict(),
    }, target)
    return str(target)

  def load_checkpoint(self, path, **kwargs):
    self.stop()
    raise NotImplementedError("IPRO exports policies only. Search restoration is unsupported.")

  def compute_single_action(self, obs, explore=False, weight=None):
    raise NotImplementedError("IPRO policies need accrued rewards and their native preference")
