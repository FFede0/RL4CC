# IPRO through RL4CC

Architecture A exposes native Pareto search through the MORL backend.
The generator factory selects IPRO, validates the configuration, constructs
separate training and evaluation environments and configures the NLMOPPO
oracle. RL4CC isolates RNG state, snapshots evaluated networks and manages
logging and cleanup. MORL-Baselines owns the entire outer loop, replay,
bounds, evaluated archive and Pareto membership.

## Installation

Use sibling RL4CC and morl-baselines checkouts on Linux x86-64 with
CPython 3.11.18. Start in their parent directory. The CPU profile pins
Gymnasium 1.3.0, MO-Gymnasium 1.3.2 and NumPy 1.25.0. Use a package
index or wheel cache containing the pinned builds.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.3 setuptools==84.0.0
python -m pip install --no-deps torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -r RL4CC/requirements-ipro.txt
rev=8114133a563f563f328b60409a397c8ce2871b8e
python -m pip install --no-build-isolation "morl-baselines @ git+file://$PWD/morl-baselines@$rev" "./RL4CC[morl]"
python -m pip check
```

The local version 1.3.0+ipro.1 identifies this source build. After publication,
set MORL_GIT_URL to the published repository's HTTPS clone URL and replace
the native requirement with `"morl-baselines @ git+${MORL_GIT_URL}@8114133a563f563f328b60409a397c8ce2871b8e"`.
Keep the commit pin even when using the release branch.

## Run and reload

Run this Python example from outside both checkouts. Each configuration
uses a flat Box observation, zero-based Discrete actions and a Box reward
vector. The reward space selects IPRO2D for two objectives and IPRO for
three. Match the reference point to the reward order. These short examples
exercise the interface with constant terminal rewards.

```python
import gymnasium as gym
import torch
from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.environment.base_multiobjective_environment import BaseMultiObjectiveEnvironment
from morl_baselines.single_policy.ser.nl_mo_ppo import Agent

class ThreeObjectives(BaseMultiObjectiveEnvironment):
    def define_reward_space(self):
        self.reward_dim = 3
        self.reward_space = gym.spaces.Box(0, 1, shape=(3,))

gym.register("ThreeObjectives-v0", entry_point=ThreeObjectives)
for d, name in [(2, "BaseMultiObjectiveEnvironment"), (3, "ThreeObjectives-v0")]:
    env = dict(env_name=name, min_time=0, max_time=3, time_step=1)
    learner = {
        "training": dict(seed=7, device="cpu", max_iterations=1, ref_point=[0]*d,
                         oracle=dict(num_steps=8, num_minibatches=2,
                                     update_epochs=1, mc_k=2, gamma=0.99)),
        "rollouts": dict(duration_unit="timesteps", duration_per_worker=8,
                         num_rollout_workers=1),
        "evaluation": dict(deterministic=False)
    }
    run = Algorithm("IPRO", env_config=env, learner_config=learner)
    run.build()
    try:
        result = run.train()
        solver = run.backend.algo
        print(result["evaluation"]["current_front"], solver.search_report)
        path = run.save_checkpoint(path=f"export-{d}")
        cp = torch.load(path, map_location="cpu", weights_only=True)
        value, weights = cp["pareto_set"][0]
        pref = cp["pareto_preferences"][0]
        net = Agent(solver.env, d, d)
        net.load_state_dict(weights, strict=True)
        net.eval()
        cls = BaseMultiObjectiveEnvironment if d == 2 else ThreeObjectives
        with cls(dict(env, exp_logdir=None)) as test, torch.no_grad():
            obs, _ = test.reset(seed=7)
            accrued = torch.zeros(d)
            for t in range(3):
                action = net.get_greedy_action(torch.as_tensor(obs).float(), accrued, pref)
                obs, reward, done, truncated, _ = test.step(action.item())
                accrued += 0.99**t * torch.as_tensor(reward)
                if done or truncated:
                    break
            print(value, accrued.tolist())
    finally:
        run.stop()
```

One RL4CC training iteration runs one complete solve. Repeated calls return
the cached result. Use one worker. The rollout duration is the training
budget per oracle call and must be divisible by num_steps. Initialization
and subsequent queries can each consume multiple rollout batches.
training.max_iterations limits outer iterations. Read timesteps_total and
evaluation_steps separately for actual interactions. Use evaluation.deterministic
for greedy evaluation and reserve training.update_freq for general IPRO.

The native get_pareto_front() returns objective rows. The backend's pareto_set
can contain multiple policies for the same row. Keep each exported state
with its preference at the same index. The example uses the closed vector
environment only for network shape metadata. In a separate process rebuild
the matching vector environment and preprocessing. Start accrued rewards
at zero and use the training discount. Greedy returns can differ from sampled
evaluations. IPRO.tar supports inference only. The final_oracle entry is the
last live network. Search restoration and compute_single_action are unsupported.

Inspect solver.search_report before discarding the solver. Save it separately
from the export. Check termination, bounds and uncertified_queries. An oracle
miss can exclude a region heuristically. Neither an empty queue nor tolerance
certifies Pareto coverage. Geometry describes the last search state. Use
reporting_front and reporting_hv for final archive metrics.

## Regression tests

From the same parent directory with the environment active, run

```bash
export OMP_NUM_THREADS=1 WANDB_MODE=disabled
python -I -m unittest -v RL4CC.utilities.regression_tests.test_ipro
python -m unittest discover -s morl-baselines/tests -p 'test_ipro*.py'
python -m unittest discover -s morl-baselines/tests -p test_evaluation_schedule.py
(cd RL4CC/RL4CC && python -I -c 'from RL4CC.utilities.regression_tests.test_generators import main; a,b=main(); assert a==b>=4')
```
