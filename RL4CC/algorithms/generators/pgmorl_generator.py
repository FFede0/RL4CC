from RL4CC.utilities.generators import _compute_num_steps_per_episode
from RL4CC.algorithms.generators import MORLAlgorithmGenerator
from RL4CC.algorithms.backends.pgmorl_algorithm_backend import PGMORLAlgorithmBackend
from RL4CC.log_and_report.rl4cc_logger import Logger

from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL
import gymnasium as gym
from copy import deepcopy
import inspect
import numpy as np
import os


class PGMORLGenerator(MORLAlgorithmGenerator):
    backend_class = PGMORLAlgorithmBackend
    def __init__(
      self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")) -> None:
        super().__init__(logger)
        self.algo = "PGMORL"
        self._algo_init_keys = [
            "origin",
            "num_envs",
            "pop_size",
            "warmup_iterations",
            "steps_per_iteration",
            "evolutionary_iterations",
            "num_weight_candidates",
            "num_performance_buffer",
            "performance_buffer_size",
            "min_weight",
            "max_weight",
            "delta_weight",
            "sparsity_coef",
            "gamma",
            "seed",
            "net_arch",
            "num_minibatches",
            "update_epochs",
            "learning_rate",
            "anneal_lr",
            "clip_coef",
            "ent_coef",
            "vf_coef",
            "clip_vloss",
            "max_grad_norm",
            "norm_adv",
            "target_kl",
            "gae",
            "gae_lambda",
            "device",
        ]
        # generate default algorithm configuration
        self.generate_default_config()

    def convert_rollout_parameters(self, all_params: dict, env_config: dict):
        """
        Defines the number of parallel environments and the training duration
        """
        rollout_params = all_params.pop("rollouts", {})
        if rollout_params.get("num_rollout_workers", 1) != 1:
            raise ValueError(
                "MORL algorithms currently support only a single rollout worker"
            )
        # -- number of parallel environments per worker
        if "num_envs_per_worker" in rollout_params:
            all_params["num_envs"] = rollout_params["num_envs_per_worker"]
        # -- number of timesteps per rollout fragment
        if "rollout_fragment_length" in rollout_params:
            self.logger.warn(
                "PGMORL ignores `rollout_fragment_length`; "
                "set `train_batch_size` in `training` instead"
            )
        # -- counting timesteps
        duration_unit = rollout_params.get("duration_unit", "timesteps")
        if duration_unit == "timesteps":
            all_params["total_timesteps"] = rollout_params["duration_per_worker"]
        # -- couting whole episodes
        elif duration_unit == "episodes":
            nspe = _compute_num_steps_per_episode(env_config)
            all_params["total_timesteps"] = nspe * all_params["duration_per_worker"]
        else:
            raise ValueError(f"Unsupported `duration_unit`: {duration_unit}")
        
    def convert_exploration_parameters(self, all_params: dict):
        """
        PPO explores through its stochastic policy 
        there are no epsilon parameters to convert
        """
        exploration_params = all_params.pop("exploration", None)
        if exploration_params:
            self.logger.warn(
                "PGMORL ignores `exploration` settings; use `ent_coef` in `training` instead"
            )

    def convert_training_parameters(self, all_params: dict):
        """
        Defines the appropriate parameters related to the definition and
        behavior of the policy training algorithm, converting PPO
        keys to PGMORL arguments and deriving batch sizes from
        `train_batch_size` and `sgd_minibatch_size`
        """
        renames = {
            "lr": "learning_rate",
            "grad_clip": "max_grad_norm",
            "hiddens": "net_arch",
            "num_sgd_iter": "update_epochs",
            "clip_param": "clip_coef",
            "entropy_coeff": "ent_coef",
            "vf_loss_coeff": "vf_coef",
            "lambda": "gae_lambda",
            "use_gae": "gae",
            }
        training_params = all_params.pop("training", {})
        # batch sizes are handled separately below
        train_batch_size = training_params.pop("train_batch_size", None)
        sgd_minibatch_size = training_params.pop("sgd_minibatch_size", None)
        for k, v in training_params.items():
            # reference points must be numpy arrays
            if k in ("origin", "ref_point"):
                all_params[k] = np.array(v)
            elif k in renames:
                all_params[renames[k]] = v
            # PGMORL keys and anything else pass through
            else:
                all_params[k] = v
        # batch size: PGMORL collects steps_per_iteration * num_envs per update
        if train_batch_size is not None:
            num_envs = all_params.get("num_envs", self.default_init_config["num_envs"])
            all_params["steps_per_iteration"] = train_batch_size // num_envs
            if sgd_minibatch_size is not None:
                all_params["num_minibatches"] = train_batch_size // sgd_minibatch_size
        elif sgd_minibatch_size is not None:
            self.logger.warn(
                "PGMORL ignores `sgd_minibatch_size` without `train_batch_size`"
            )
    
    def convert_evaluation_parameters(
        self, all_params: dict, env_config: dict, eval_interval: int
        ):
        """
        Defines the appropriate parameters related to the evaluation
        environment and procedure
        """
        eval_config = deepcopy(all_params.get("evaluation", {}))
        all_params["evaluation"] = {}
        # evaluation interval
        if eval_interval is not None and not np.isinf(eval_interval):
            all_params["evaluation"]["eval_freq"] = eval_interval * all_params[
                "total_timesteps"
            ]
        # env config for evaluation
        eval_env_config = deepcopy(env_config)
        eval_env_config.update(eval_config.pop("evaluation_config", {}))
        all_params["evaluation"]["evaluation_config"] = eval_env_config
         # number of workers
        if eval_config.pop("evaluation_num_workers", 1) != 1:
            raise ValueError(
                "MORL algorithms currently support only a single rollout worker"
            )
        # duration
        unit = eval_config.pop("evaluation_duration_unit", "episodes")
        if "evaluation_duration_per_worker" in eval_config:
            duration = eval_config.pop(
                "evaluation_duration_per_worker"
            )
            if unit == "timesteps":
                nspe = _compute_num_steps_per_episode(env_config)
                all_params["evaluation"]["num_eval_episodes_for_front"] = int(
                np.ceil(duration/nspe)
                )
            elif unit == "episodes":
                all_params["evaluation"]["num_eval_episodes_for_front"] = duration
            else:
                raise ValueError(f"ERROR: invalid `evaluation_duration_unit` {unit}")
        else:
            all_params["evaluation"]["num_eval_episodes_for_front"] = 5
         # all additional evaluation parameters
        for k, v in eval_config.items():
            all_params["evaluation"][k] = v
        # add default values
        all_params["evaluation"].setdefault("num_eval_weights_for_front", 100)
        all_params["evaluation"].setdefault("num_eval_weights_for_eval", 50)

    def _register_env(self, env_config: dict, exp_logdir: str = None) -> str:
        env_id = f"PGMORL-{env_config['env_name']}-v0"
        gym.register(
            id=env_id,
            entry_point=gym.spec(env_config["env_name"]).entry_point,
            kwargs={"env_config": {**env_config, "exp_logdir": exp_logdir, "continuous_actions": True}},
        )
        return env_id

    def generate(
        self,
        env_config: dict,
        learner_config: dict = None,
        exp_logdir: str = None,
        eval_interval: int = None,
        **kwargs
        ):
        """
        Generates the `MORL-Baselines::PGMORL` algorith considering the provided 
        environment and configuration dictionaries
        """
        # process configuration parameters
        morl_config, all_params = self.process_config_parameters(
        learner_config, env_config, eval_interval
        )
       # make evaluation environment (continuous actions, like training)
        train_env_config = {**env_config, "continuous_actions": True}
        eval_env_config = all_params.get("evaluation", {}).get("evaluation_config")
        if eval_env_config is not None:
            eval_env_config = {**eval_env_config, "continuous_actions": True}
        _, eval_env = self.make_env(train_env_config, eval_env_config, exp_logdir)
        # PGMORL only supports continuous (Box) action spaces
        if not isinstance(eval_env.action_space, gym.spaces.Box):
            raise ValueError(
                f"PGMORL requires a continuous (Box) action space, but "
                f"`{env_config['env_name']}` has {eval_env.action_space}. "
                f"Enable `continuous_actions` in the environment or use a "
                f"continuous environment"
            )
        # generate algorithm
        expname = self.algo if exp_logdir is None else os.path.basename(exp_logdir)
        algo = PGMORL(
        env_id=self._register_env(env_config, exp_logdir),
        **morl_config,
        log = True if "debugging" not in all_params else all_params.pop(
            "debugging", {"logger_config": {"wandb_log": True}}
        ).get(
            "logger_config", {"wandb_log": True}
        ).get(
            "wandb_log", True
        ),
        project_name = self.algo,
        experiment_name = expname
        )
        return algo, eval_env, all_params

    def generate_default_config(self):
        defaults = {}
        for name, param in inspect.signature(PGMORL.__init__).parameters.items():
            if name not in self._algo_init_keys:
                continue
            if param.default is inspect.Parameter.empty:
                continue
            defaults[name] = param.default
        self.default_init_config = defaults
        self.base_algo_config = (None, None, {})
        
    def to_dict(self, generator_output) -> dict:
        algo = generator_output[0]
        if algo is not None:
            init_config = algo.get_config()          # real PGMORL from generate()
        else:
            init_config = deepcopy(self.default_init_config)   # defaults, no algo built
        return {
            "morl_init_config": init_config,
            "morl_train_config": deepcopy(generator_output[-1]),
        }


