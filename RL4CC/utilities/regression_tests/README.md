## RL4CC Regression Tests

Run to check if any change modifed stable parts of the RL4CC library.

The existing regression tests concern algorithm configuration and training 
for PPO, DQN and SAC. Expected outputs are saved in suitable subdirectories 
accoding to the tested version of Ray (2.8.1, 2.10.0, 2.20.0). 

> [!CAUTION]
> For the historical fixtures above, install numpy < 2.0.0 to avoid
> issues with `np.product`.

Regression tests are automatically performed by running:

```
python run_regression_tests.py
```

The output of any test raising errors is saved in `regression_tests/ERRORS`, 
while regular outputs are saved in `regression_tests/LOGDIR`.

> [!WARNING]
> The evaluation interval in training experiments has been set to 1 to avoid 
> issues with a `num_env_steps_sampled_for_evaluation_this_iter` key appearing 
> in `info` when restoring a checkpoint (at least, it is saved in the 
> progress file right from the start). This has to be fixed as soon as 
> possible!


### Ray 2.60.1 compatibility tests

From the repository root, install the CPU test dependencies in a virtual
environment and run the following commands.

```bash
python -m pip install 'ray[rllib,tune]==2.60.1' torch numpy matplotlib pandas pytest fastapi
python -m pytest -q RL4CC/utilities/regression_tests/test_ray*.py
python -m RL4CC.utilities.regression_tests.test_custom_torch_model_ac
```

The training tests start a local Ray runtime and use temporary directories for
their logs and checkpoints.

To measure coverage of the RL4CC package in the process running the tests,
install `coverage` in the same environment and run both checks under it.

```bash
python -m pip install coverage
omit='*/utilities/regression_tests/*,*/run_regression_tests.py'
python -m coverage run --branch --source=RL4CC --omit="$omit" -m pytest -q RL4CC/utilities/regression_tests/test_ray*.py
python -m coverage run --append --branch --source=RL4CC --omit="$omit" -m RL4CC.utilities.regression_tests.test_custom_torch_model_ac
python -m coverage report -m
```

Two strict expected failures document the centralized critic's hidden layers.
With `[8, 4]`, the output layer receives the wrong number of features.
With `[8, 8]`, the critic builds only one hidden layer. Existing checkpoints
use that layout.
