from gymnasium.utils.env_checker import check_env
from ray.rllib.utils.pre_checks.env import check_multiagent_environments

from RL4CC.environment import BaseEnvironment, BaseMultiAgentEnvironment


def test_simulation_time_matches_observation_spaces():
  config = dict(min_time=0, max_time=4, time_step=1, exp_logdir=None)
  check_env(BaseEnvironment(config), skip_render_check=True)
  agents = ["first", "second"]
  env = BaseMultiAgentEnvironment(dict(config, agents=agents))
  observations, _ = env.reset()
  assert set(env.get_agent_ids()) == set(agents)
  assert env.observation_space.contains(observations)
  assert env.observation_space.contains(env.step(env.action_space.sample())[0])
  check_multiagent_environments(env)


def test_mappo_checkpoint_policy_round_trip():
  from gymnasium.spaces import Discrete
  from ray.rllib.policy.policy import PolicySpec
  from RL4CC.algorithms.mappo import CCPPOTorchPolicy

  spec = PolicySpec(CCPPOTorchPolicy, Discrete(2), Discrete(2), {})
  assert PolicySpec.deserialize(spec.serialize()).policy_class is CCPPOTorchPolicy


def test_evaluate_policy_stops_at_truncation():
  from RL4CC.utilities.postprocessing import evaluate_policy

  class TimeLimited(BaseEnvironment):
    def step(self, action):
      obs, reward, done, truncated, info = super().step(action)
      assert self.current_time <= self.max_time
      return obs, reward, False, truncated, info

  class Policy:
    def compute_single_action(self, obs, explore):
      return 0, [], {}

  env = TimeLimited(dict(min_time=0, max_time=2, time_step=1, exp_logdir=None))
  episodes = evaluate_policy(Policy(), env, num_eval_episodes=2, seed=42)
  assert [len(ep["evaluation_steps"]) for ep in episodes] == [2, 2]
