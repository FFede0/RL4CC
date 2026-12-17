"""Check the `mask_inactive_agents` option of VDN / QMIX (no Ray cluster)."""
from types import SimpleNamespace
import random

import numpy as np
import torch
from gymnasium.spaces import Box

from RL4CC.algorithms.vdn_qmix import VDNQMIX, _ReplayBuffer
from RL4CC.models.value_decomp_model import AgentQNet, build_mixer

AGENTS = ["A1", "A2"]
LAST_STEP = {"A1": 3, "A2": 5}
OBS_DIM = 4
N_ACTIONS = 3


class StaggeredEnv:
  """A1 finishes at step 3, A2 (and the episode) at step 5."""

  def __init__(self, report_active: bool = True):
    self.report_active = report_active

  def _obs(self):
    return {
      a: np.full(OBS_DIM, (i + 1) * min(self.t, LAST_STEP[a]) / 10.0, np.float32)
      for i, a in enumerate(AGENTS)
    }

  def reset(self):
    self.t = 0
    return self._obs(), {}

  def step(self, action_dict):
    self.t += 1
    done = self.t >= max(LAST_STEP.values())
    infos = {}
    if self.report_active:
      infos = {a: {"active": self.t < LAST_STEP[a]} for a in AGENTS}
    return (
      self._obs(), {a: 1.0 for a in AGENTS}, {"__all__": done},
      {"__all__": False}, infos
    )


def build_algo(mixer: str, mask: bool, batch_size: int = 5) -> VDNQMIX:
  """VDNQMIX with its networks and buffer only, without RLlib workers."""
  torch.manual_seed(0)
  random.seed(0)
  algo = VDNQMIX.__new__(VDNQMIX)
  algo.config = SimpleNamespace(
    mask_inactive_agents=mask, train_batch_size=batch_size, gamma=0.9,
    grad_clip=10.0
  )
  algo._device = torch.device("cpu")
  algo._agents = AGENTS
  algo._n_agents = len(AGENTS)
  algo._n_actions = N_ACTIONS
  algo._obs_space = Box(-1.0, 1.0, (OBS_DIM,), np.float32)
  algo._state_dim = OBS_DIM * len(AGENTS)

  def q_nets():
    return torch.nn.ModuleList(
      [AgentQNet(OBS_DIM, N_ACTIONS, (8,)) for _ in AGENTS]
    )

  algo.q_nets, algo.target_q_nets = q_nets(), q_nets()
  algo.mixer = build_mixer(mixer, len(AGENTS), algo._state_dim, 8)
  algo.target_mixer = build_mixer(mixer, len(AGENTS), algo._state_dim, 8)
  algo._optimizer = torch.optim.Adam(
    list(algo.q_nets.parameters()) + list(algo.mixer.parameters()), lr=1e-3
  )
  algo._buffer = _ReplayBuffer(100)
  return algo


def losses(mixer: str, mask: bool, report_active: bool) -> list:
  algo = build_algo(mixer, mask)
  for _ in range(3):
    algo._run_episode(StaggeredEnv(report_active), epsilon=0.5)
  return [algo._train_step() for _ in range(5)]


def check_masks():
  algo = build_algo("vdn", mask=True)
  algo._run_episode(StaggeredEnv(), epsilon=1.0)
  dones = np.stack([t[7] for t in algo._buffer.data])
  weights = np.stack([t[8] for t in algo._buffer.data])
  assert dones.tolist() == [[0, 0], [0, 0], [1, 0], [0, 0], [1, 1]], dones
  assert weights.tolist() == [[1, 1], [1, 1], [1, 1], [0, 1], [0, 1]], weights
  # option off: one done flag for the whole episode, every step counts
  algo = build_algo("vdn", mask=False)
  algo._run_episode(StaggeredEnv(), epsilon=1.0)
  dones = np.stack([t[7] for t in algo._buffer.data])
  weights = np.stack([t[8] for t in algo._buffer.data])
  assert dones.tolist() == [[0, 0]] * 4 + [[1, 1]], dones
  assert weights.tolist() == [[1, 1]] * 5, weights


def check_no_effect_without_inactive_agents(mixer: str):
  # the option changes nothing if the env does not report inactive agents...
  baseline = losses(mixer, mask=False, report_active=False)
  assert losses(mixer, mask=True, report_active=False) == baseline
  # ...and the env info changes nothing if the option is off
  assert losses(mixer, mask=False, report_active=True) == baseline
  assert losses(mixer, mask=True, report_active=True) != baseline


def check_gradients(mixer: str):
  """Only the steps after the end of A1: its network must not be updated."""
  for mask in (True, False):
    algo = build_algo(mixer, mask, batch_size=2)
    algo._run_episode(StaggeredEnv(), epsilon=1.0)
    algo._buffer.data = algo._buffer.data[3:]
    algo._train_step()
    grads = [
      sum(p.grad.abs().sum().item() for p in net.parameters())
      for net in algo.q_nets
    ]
    assert (grads[0] == 0.0) == mask, grads
    assert grads[1] > 0.0, grads


def check_vdn_loss():
  """VDN: Q_tot and the target are sums over the active agents only."""
  algo = build_algo("vdn", mask=True)
  algo._run_episode(StaggeredEnv(), epsilon=1.0)
  expected = []
  with torch.no_grad():
    for t, (obs, actions, reward, next_obs, *_) in enumerate(algo._buffer.data, 1):
      error = -float(reward)
      for i, a in enumerate(AGENTS):
        if t <= LAST_STEP[a]:
          error += algo.q_nets[i](torch.as_tensor(obs[i]))[actions[i]].item()
        if t < LAST_STEP[a]:
          next_q = algo.target_q_nets[i](torch.as_tensor(next_obs[i]))
          error -= algo.config.gamma * next_q.max().item()
      expected.append(error ** 2)
  # the batch contains the whole episode
  assert np.isclose(algo._train_step(), np.mean(expected), rtol=1e-5)


def main():
  check_masks()
  check_vdn_loss()
  for mixer in ("vdn", "qmix"):
    check_no_effect_without_inactive_agents(mixer)
    check_gradients(mixer)
  print("test_vdn_qmix_mask: all checks passed")


if __name__ == "__main__":
  main()
