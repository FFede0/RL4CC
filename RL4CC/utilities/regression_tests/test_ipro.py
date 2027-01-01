"""Small CPU integration tests, including a direct MORL-Baselines control."""
from contextlib import contextmanager
from inspect import signature
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import mo_gymnasium as mo
import numpy as np
import torch
from morl_baselines.common.evaluation import seed_everything
from morl_baselines.multi_policy.ipro.ipro import IPRO
from morl_baselines.multi_policy.ipro.ipro_2d import IPRO2D
from morl_baselines.single_policy.ser.nl_mo_ppo import NLMOPPO

from RL4CC.algorithms.algorithm import Algorithm
from RL4CC.algorithms.generators import ipro_generator as ipro
from RL4CC.algorithms.generators_factory import AGfactory
from RL4CC.environment.base_multiobjective_environment import BaseMultiObjectiveEnvironment
from RL4CC.experiments.train import TrainingExperiment


CONFIG = Path(__file__).resolve().parents[2] / "config_files/regression_tests/IPROgenerator"


class ThreeObjectives(BaseMultiObjectiveEnvironment):
  def define_reward_space(self):
    self.reward_dim = 3
    self.reward_space = gym.spaces.Box(0, 1, shape=(3,))


class IPROTests(unittest.TestCase):
  def setUp(self):
    self.env = json.loads((CONFIG / "env_config.json").read_text())
    self.learner = json.loads((CONFIG / "learner_config.json").read_text())
    temp = TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.config = dict(algorithm="IPRO", env_config=self.env,
                       learner_config=self.learner, logdir=temp.name,
                       stopping_criteria={"max_iterations": 1})

  def test_native_version(self):
    required = "1.3.0+ipro.1"
    with patch.object(ipro.morl_baselines, "__version__", required), \
         patch.object(ipro.metadata, "version", return_value=required) as version:
      ipro._check_native_version()
      version.assert_called_once_with("morl-baselines")
      version.side_effect = ipro.metadata.PackageNotFoundError
      ipro._check_native_version()

  def assert_version_rejected(self, imported, installed):
    generator = AGfactory.create("IPRO")
    with patch.object(ipro.morl_baselines, "__version__", imported), \
         patch.object(ipro.metadata, "version", return_value=installed) as version, \
         patch.object(ipro, "_IPRO") as general, patch.object(ipro, "_IPRO2D") as planar:
      if imported is None:
        del ipro.morl_baselines.__version__
      if installed is None:
        version.side_effect = ipro.metadata.PackageNotFoundError
      with self.assertRaisesRegex(RuntimeError, r"IPRO requires morl-baselines==1\.3\.0\+ipro\.1"):
        generator.generate(self.env, self.learner)[0].train()
      for constructor in (general, planar):
        constructor.assert_not_called()
        constructor.return_value.train.assert_not_called()

  def test_stock_version(self):
    self.assert_version_rejected("1.3.0", "1.3.0")

  def test_incompatible_version(self):
    for version in ("1.4.0", "1.3.0+ipro.2", ""):
      with self.subTest(version=version):
        self.assert_version_rejected(version, None)

  def test_missing_version(self):
    self.assert_version_rejected(None, None)
    self.assert_version_rejected(None, "1.3.0+ipro.1")

  def test_conflicting_versions(self):
    self.assert_version_rejected("1.3.0+ipro.1", "1.3.0")
    self.assert_version_rejected("1.3.0", "1.3.0+ipro.1")

  def test_invalid(self):
    self.assertEqual(AGfactory.get_backend("IPRO"), "morl")
    generator = AGfactory.create("IPRO")
    for section, key, value in [
        ("training", "ref_point", [1]), ("training", "update_freq", 2),
        ("training", "oracle", {"bogus": 1}), ("training", "direction", "both"),
        ("rollouts", "duration_per_worker", 9), ("rollouts", "num_rollout_workers", 2),
        ("evaluation", "evaluation_duration_per_worker", 1)]:
      with self.subTest(key=key), self.assertRaises(ValueError):
        settings = {**self.learner, section: {**self.learner[section], key: value}}
        generator.generate(self.env, settings)
    with self.assertRaisesRegex(ValueError, "one RL4CC"):
      TrainingExperiment(exp_config={**self.config, "stopping_criteria": {"max_iterations": 2}})
    with self.assertRaisesRegex(ValueError, "evaluation_interval"):
      TrainingExperiment(exp_config={**self.config, "evaluation_interval": 0})
    with self.assertRaisesRegex(ValueError, "single-agent"):
      Algorithm("IPRO", env_config=self.env, learner_config=self.learner, multiagent=True)
    with self.assertRaisesRegex(ValueError, "Discrete"):
      generator.generate({"env_name": "Pendulum-v1", "gym_kwargs": {}}, self.learner)

  def test_failed_evaluation_construction(self):
    train = Mock()
    with patch.object(mo, "make", side_effect=[train, RuntimeError("evaluation")]):
      with self.assertRaisesRegex(RuntimeError, "evaluation"):
        Algorithm("IPRO", env_config=self.env, learner_config=self.learner)
    train.close.assert_called_once()

  def test_minimization_reporting(self):
    self.learner["training"].update(direction="minimize", ref_point=[2, 2])
    algo = Algorithm("IPRO", env_config=self.env, learner_config=self.learner)
    result = algo.train()
    point = algo.evaluate()["current_front"][0]
    self.assertAlmostEqual(result["hypervolume"], np.prod(2 - np.asarray(point)))
    self.assertEqual(algo.backend.algo.ref_point.tolist(), [2, 2])

  def test_failed_solve_closes_environments(self):
    algo = Algorithm("IPRO", env_config=self.env, learner_config=self.learner)
    backend = algo.backend
    with patch.object(backend.algo, "train", side_effect=ValueError("failed")), \
         patch.object(backend.eval_env, "close", wraps=backend.eval_env.close) as close:
      with self.assertRaisesRegex(ValueError, "failed"):
        algo.train()
      with self.assertRaisesRegex(RuntimeError, "restart"):
        algo.train()
      close.assert_called_once()
      self.assertTrue(backend.algo.env.closed)

  def test_target(self):
    with patch("wandb.init") as init:
      experiment = TrainingExperiment(exp_config=self.config)
      algo = experiment.run()
      init.assert_not_called()
    self.assertIsInstance(algo.backend.algo, IPRO2D)
    self.assertIsInstance(algo.backend.algo.agent, NLMOPPO)
    self.assertTrue(algo.backend.algo.env.closed)
    result = algo.train()
    self.assertEqual(result["outer_iterations"], 0)
    self.assertEqual(result["evaluation_steps"], 600)
    self.assertEqual(result["timesteps_total"], 12)
    np.testing.assert_allclose(algo.evaluate()["current_front"], [[.99**2] * 2])
    directory = Path(experiment.logdir)
    saved = json.loads((directory / "evaluations.json").read_text())
    self.assertEqual(saved["evaluations"][0]["hist_stats"], algo.evaluate())
    checkpoint = torch.load(directory / "checkpoints/1/IPRO.tar", weights_only=True)
    self.assertEqual(len(checkpoint["pareto_set"]), len(algo.backend.pareto_set))
    self.assertTrue(checkpoint["pareto_set"][0][1])
    torch.testing.assert_close(torch.stack(checkpoint["pareto_preferences"]), torch.eye(2))
    self.assertEqual(len((directory / "progress.csv").read_text().splitlines()), 2)

  def test_general(self):
    name = "RL4CCThreeObjectives-v0"
    gym.register(name, entry_point=ThreeObjectives)
    self.addCleanup(gym.registry.pop, name)
    self.env["env_name"] = name
    self.learner["training"]["ref_point"] = [0] * 3
    algo = TrainingExperiment(exp_config=self.config).run()
    self.assertIsInstance(algo.backend.algo, IPRO)
    self.assertEqual(algo.train()["evaluation_steps"], 1800)
    np.testing.assert_allclose(algo.evaluate()["current_front"], [[.99**2] * 3])

  @contextmanager
  def observe_search(self, solver, trace):
    initialize = solver.init_phase
    cap = solver.max_iterations
    initial = []
    root = None

    def checked(*args, **kwargs):
      nonlocal root
      extrema = signature(initialize).bind(*args, **kwargs).arguments.get("extrema")
      rows, done = initialize(*args, **kwargs)
      if extrema is None:
        points = np.array([v for _, v, _ in rows])
        self.assertEqual(points.shape, (2, 2))
        self.assertTrue(np.isfinite(points).all())
        # Two maximizing rows. Keep the first on an exact tie.
        x, y = points
        front = [x] if np.all(x >= y) else [y] if np.all(y >= x) else points
        np.testing.assert_array_equal(solver.pf, front)
        self.assertEqual(done, len(front) == 1)
        root = solver.bounding_box
        self.assertEqual(list(solver.box_queue), [root])
        np.testing.assert_array_equal(root.nadir, points.min(axis=0) - solver.offset)
        np.testing.assert_array_equal(root.ideal, points.max(axis=0) + solver.offset)
        self.assertEqual(solver.total_hv, np.prod(root.ideal - root.nadir))
        self.assertEqual(solver.coverage, 0)
        self.assertEqual(solver.error, max(root.ideal - root.nadir))
        initial.append((points.tolist(), done, solver.hv))
      return rows, done

    history = []

    def record(*metrics):
      self.assertEqual(metrics, (len(history) + 1, solver.hv, solver.dominated_hv,
                                 solver.discarded_hv, solver.coverage, solver.error))
      self.assertEqual(calls.call_count, len(history) + 1)
      self.assertTrue(0 <= solver.coverage <= 1 + 1e-12)
      self.assertEqual(solver.error, max((b.max_dist for b in solver.box_queue), default=0))
      # These short, in-box traces omit at most two small children per split.
      residual = (1 - solver.coverage) * solver.total_hv
      area = sum(b.volume for b in solver.box_queue)
      self.assertTrue(-1e-12 <= residual - area <= 2 * calls.call_count * solver.tolerance + 1e-12)
      if history:
        self.assertGreater(1 - history[-1][4], solver.tolerance)
      history.append(metrics)

    with patch.object(solver, "init_phase", checked), \
         patch.object(solver, "oracle_train", wraps=solver.oracle_train) as calls:
      yield record
    self.assertEqual(len(initial), 1)
    self.assertEqual(calls.call_count, len(history))
    trace.update(initial=initial[0], history=history)
    points, singleton, hv = initial[0]
    self.assertEqual(solver.max_iterations, cap)
    self.assertLessEqual(len(history), cap)
    if singleton:
      self.assertEqual(history, [])
      self.assertEqual(solver.replay_triggered, 0)
      self.assertEqual(solver.completed.size + solver.robust_points.size, 0)
      self.assertEqual((solver.coverage, solver.dominated_hv, solver.discarded_hv), (0, 0, 0))
      self.assertEqual(solver.hv, hv)
      np.testing.assert_array_equal(solver.pf, [np.max(points, axis=0)])
      self.assertEqual(list(solver.box_queue), [root])
      self.assertIs(solver.bounding_box, root)
      np.testing.assert_array_equal(root.nadir, np.min(points, axis=0) - solver.offset)
      np.testing.assert_array_equal(root.ideal, np.max(points, axis=0) + solver.offset)
      self.assertEqual(solver.error, max(root.ideal - root.nadir))
    else:
      self.assertTrue(history)
      # finish() recomputes HV and dominated area after filtering the front.
      self.assertEqual((solver.coverage, solver.error), history[-1][4:])
      self.assertEqual(solver.error, max((b.max_dist for b in solver.box_queue), default=0))
      if len(history) < cap:
        self.assertTrue(not solver.box_queue or 1 - solver.coverage <= solver.tolerance)

  def train_cached(self, algo, record, expected):
    backend = algo.backend
    solver = backend.algo
    report = backend._record_iteration

    def forward(*args):
      record(*args)
      report(*args)

    with patch.object(backend, "_record_iteration", forward), \
         patch.object(solver, "train", wraps=solver.train) as solve:
      result = algo.train()
      algo.build()
      self.assertIs(algo.backend.algo, solver)
      self.assertIs(algo.train(), result)
      solve.assert_called_once()
    self.assertEqual(backend.outer_iterations, expected)
    self.assertEqual(result["outer_iterations"], expected)
    self.assertEqual(result["training_iteration"], 1)
    return result

  def assert_snapshot(self, policy, pref, weights):
    torch.testing.assert_close(policy.ipro_preference, pref)
    self.assertEqual(len(list(policy.parameters())), len(weights))
    for param, other in zip(policy.parameters(), weights):
      torch.testing.assert_close(param, other, rtol=0, atol=0)

  def test_scripted_termination(self):
    name = "deep-sea-treasure-v0"
    tradeoff = [(8, 2), (2, 8)]
    # The midpoint leaves two boxes of area 16 in a root of area 64.
    for reason, outputs, limit, tolerance, remaining in (
        ("singleton", [(8, 2), (8, 1)], 2, 1e-6, 1),
        ("duplicate", [(8, 2), (8, 2)], 2, 1e-6, 1),
        ("cap", tradeoff + [(5, 5), (6, 4)], 2, 1e-6, 3),
        ("empty", tradeoff + [(1, 4)], 2, 1e-6, 0),
        ("tolerance", tradeoff + [(5, 5)], 2, .5, 2)):
      with self.subTest(reason=reason):
        settings = dict(max_iterations=limit, tolerance=tolerance, seed=7)
        vector = mo.wrappers.vector.MOSyncVectorEnv([lambda: mo.make(name, max_episode_steps=5)])
        self.addCleanup(vector.close)
        native = IPRO2D(vector, device="cpu", log=False, **settings)
        self.learner["training"].update(settings, ref_point=[0, 0])
        algo = Algorithm("IPRO", env_config=dict(env_name=name, gym_kwargs={"max_episode_steps": 5}),
                         learner_config=self.learner)
        algo.build()
        backend = algo.backend
        self.addCleanup(algo.stop)
        traces = []
        expected = len(outputs) - 2
        for solver in (native, backend.algo):
          responses = iter(outputs)
          traces.append({})

          def scripted(eval_env, u_func, pref, deterministic):
            solver.agent.pref = pref
            return np.array(next(responses), dtype=float)

          with patch.object(solver.agent, "train", scripted), self.observe_search(solver, traces[-1]) as record:
            if solver is native:
              native.train(backend.eval_env, [0, 0], callback=record)
            else:
              result = self.train_cached(algo, record, expected)
              self.assertEqual(result["timesteps_total"], 0)
          self.assertEqual(len(traces[-1]["history"]), expected)
          self.assertEqual(len(solver.box_queue), remaining)
          if reason == "tolerance":
            self.assertEqual(1 - solver.coverage, tolerance)
          if reason == "cap":
            self.assertGreater(1 - solver.coverage, tolerance)
        self.assertEqual(traces[0], traces[1])
        np.testing.assert_array_equal(native.pf, backend.algo.pf)
        self.assertEqual(result["hypervolume"], native.hv)

  def test_native_parity(self):
    name = "deep-sea-treasure-v0"
    for seed, limit, reset in ((1, 1, False), (7, 1, False), (1, 2, True)):
      with self.subTest(seed=seed, reset_agent=reset):
        seed_everything(seed)
        vector = mo.wrappers.vector.MOSyncVectorEnv([lambda: mo.make(name, max_episode_steps=5)])
        evaluation = mo.make(name, max_episode_steps=5)
        self.addCleanup(vector.close)
        self.addCleanup(evaluation.close)
        native = IPRO2D(vector, seed=seed, device="cpu", max_iterations=limit, reset_agent=reset,
                        iter_total_timesteps=8, num_steps=8, num_minibatches=2,
                        update_epochs=1, mc_k=2, log=False)
        native_trace = {}
        integrated_trace = {}
        # Compare with weights at evaluation time. Native result objects alias
        # the mutable PPO network when reset_agent is false.
        evaluated = {}
        evaluate = native.agent.policy_evaluate

        def capture(*args, **kwargs):
          value = evaluate(*args, **kwargs)
          evaluated[tuple(value)] = (native.agent.pref.clone(), [
            param.detach().clone() for param in native.agent.agent.parameters()
          ])
          return value

        with self.observe_search(native, native_trace) as record, \
             patch.object(native.agent, "policy_evaluate", capture):
          pairs = native.train(evaluation, [0, -6], deterministic=False,
                               callback=record)
        history = native_trace["history"]
        self.learner["training"].update(seed=seed, ref_point=[0, -6],
                                        max_iterations=limit, reset_agent=reset)
        env = dict(env_name=name, gym_kwargs={"max_episode_steps": 5})
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                  os.environ.get("PYTHONHASHSEED"))
        algo = Algorithm("IPRO", env_config=env, learner_config=self.learner)
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))
        torch.rand(20)  # Simulate another algorithm running before train().
        caller_state = torch.get_rng_state()
        algo.build()
        backend = algo.backend
        with self.observe_search(backend.algo, integrated_trace) as observe, \
             patch.object(backend.algo.env, "step", wraps=backend.algo.env.step) as slots:
          result = self.train_cached(algo, observe, len(history))
          self.assertEqual(slots.call_count, (2 + len(history)) * 8)
        self.assertEqual(before[0], random.getstate())
        np.testing.assert_equal(before[1], np.random.get_state())
        self.assertEqual(before[3], os.environ.get("PYTHONHASHSEED"))
        self.assertTrue(torch.equal(caller_state, torch.get_rng_state()))
        self.assertEqual(algo.last_iteration(), 1)
        self.assertEqual(integrated_trace, native_trace)
        self.assertLessEqual(len(history), limit)
        self.assertEqual(backend.algo.coverage, native.coverage)
        self.assertEqual(result["front_size"], len(native.pf))
        self.assertEqual({tuple(v) for v, _ in pairs}, set(map(tuple, native.pf)))
        self.assertEqual(backend.algo.replay_triggered, native.replay_triggered)
        self.assertEqual(algo.evaluate()["current_front"], native.get_pareto_front().tolist())
        self.assertEqual(result["hypervolume"], native.hv)
        self.assertEqual(result["outer_error"], native.error)
        self.assertEqual(len(backend.pareto_set), len(pairs))
        self.assertEqual(len({id(pol) for _, pol in backend.pareto_set}), len(pairs))
        for (v, policy), (expected, _) in zip(backend.pareto_set, pairs):
          np.testing.assert_array_equal(v, expected)
          pref, weights = evaluated[tuple(expected)]
          self.assert_snapshot(policy, pref, weights)

  def test_envelope_train(self):
    settings = json.loads((CONFIG.parent / "EnvelopeQLearninggenerator/learner_config.json").read_text())
    settings["rollouts"]["duration_per_worker"] = 8
    settings["training"]["replay_buffer_config"]["capacity"] = 64
    settings["training"]["num_steps_sampled_before_learning_starts"] = 4
    settings["training"]["batch_size"] = 4
    algo = Algorithm("EnvelopeQLearning", env_config=self.env, learner_config=settings)
    algo.build()
    self.addCleanup(algo.stop)
    self.assertEqual(algo.train()["timesteps_total"], 8)
