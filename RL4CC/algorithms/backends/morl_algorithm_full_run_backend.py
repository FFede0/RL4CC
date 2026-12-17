from RL4CC.algorithms.backends.morl_algorithm_backend import MORLAlgorithmBackend, WandbMetricsCollector

from RL4CC.algorithms.generators.morl_algorithm_generatory import MORLAlgorithmGenerator
from RL4CC.log_and_report.rl4cc_logger import Logger
import inspect

class MORLAlgorithmFullRunBackend(MORLAlgorithmBackend):
    """
    Backend for MORL-Baselines algorithms whose `train()` runs the whole
    algorithm: training happens once, in the first iteration
    """
    def __init__(
      self,
      generator: MORLAlgorithmGenerator,
      checkpoint_path: str = None,
      env_config: dict = None,
      learner_config: dict = None,
      logdir: str = None,
      eval_interval: int = None,
      logger: Logger = Logger(name = "RL4CC-MORLAlgorithmFullRunBackend")
    ):
        self.training_done = False
        super().__init__(
        generator = generator,
        checkpoint_path = checkpoint_path,
        env_config = env_config,
        learner_config = learner_config,
        logdir = logdir,
        eval_interval = eval_interval,
        logger = logger
        )
        
    def train(self) -> dict:
        """
        Run the full training procedure (only the first time it is called)
        """
        self.iteration += 1
        # the algorithm already ran completely: nothing left to train
        if self.training_done:
            raise RuntimeError(
                f"{self.generator.algo}: train() runs the whole algorithm and has "
                "already been done (or the policies were loaded from a checkpoint, "
                "which cannot resume training). Full-run algorithms need "
                "iterations = 1; set the training budget with total_timesteps."
            )
        # run the whole algorithm, collecting what it logs to wandb
        with WandbMetricsCollector() as collector:
            self.algo.train(**self.get_train_arguments())
        self.training_done = True
        return self.update_train_results(collector.records)
    
    def get_train_arguments(self) -> dict:
        """
        Arguments for the algorithm's `train()` method
        """
        return {
        "total_timesteps": self.additional_params["total_timesteps"],
        "eval_env": self.eval_env,
        "ref_point": self.additional_params["ref_point"],
        "known_pareto_front": self.evaluation_config.get("known_pareto_front"),
        "num_eval_weights_for_eval": self.evaluation_config["num_eval_weights_for_eval"],
        }

