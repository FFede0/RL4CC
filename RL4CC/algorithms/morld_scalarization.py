"""
Copyright 2026 Nicola Chiarani, Federica Filippini

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
import numpy as np
import torch


def _as_weights(reward, values):
  """
  Converts `values` (weights or reference point) to the type, dtype and
  device of `reward`
  """
  if isinstance(reward, torch.Tensor):
    return torch.as_tensor(values, dtype = reward.dtype, device = reward.device)
  return np.asarray(values, dtype = np.asarray(reward).dtype)


def ws(reward, weights: np.ndarray, ref_point: np.ndarray = None):
  """
  Weighted sum of a reward vector, or of a batch of reward vectors (the
  objectives lie along the last axis): `weights^T reward`
  ---
  Note: the reference point is not used (it is accepted for uniformity
  with `tch`); numpy arrays and torch tensors are supported
  """
  if not isinstance(reward, torch.Tensor):
    reward = np.asarray(reward, dtype = np.float64)
  return reward @ _as_weights(reward, weights)


def tch(reward, weights: np.ndarray, ref_point: np.ndarray):
  """
  Tchebycheff scalarization of a reward vector, or of a batch of reward
  vectors (the objectives lie along the last axis):
  `-max_i weights_i * |reward_i - ref_point_i|`
  ---
  Note: `ref_point` is an ideal point, better than all the observed ones; numpy
  arrays and torch tensors are supported
  """
  if isinstance(reward, torch.Tensor):
    distance = _as_weights(reward, weights) * torch.abs(
      reward - _as_weights(reward, ref_point)
    )
    return -torch.max(distance, dim = -1).values
  reward = np.asarray(reward, dtype = np.float64)
  distance = _as_weights(reward, weights) * np.abs(
    reward - _as_weights(reward, ref_point)
  )
  return -np.max(distance, axis = -1)


SCALARIZATIONS = {"ws": ws, "tch": tch}


def scalarize(
    method: str,
    reward,
    weights: np.ndarray,
    ref_point: np.ndarray = None
  ):
  """
  Applies the scalarization `method` ("ws" or "tch") to a reward vector or
  to a batch of reward vectors
  """
  if method not in SCALARIZATIONS:
    raise ValueError(f"Unsupported scalarization method: {method}")
  if method == "tch" and ref_point is None:
    raise ValueError("The `tch` scalarization requires a reference point")
  return SCALARIZATIONS[method](reward, weights, ref_point)
