"""Derived model constant recomputation for mujoco_apple."""

from __future__ import annotations

from mujoco_apple._src.native import sync_expanded_model
from mujoco_apple._src.types import Data, Model, SetConstGroup


def _recompute(m: Model, d: Data, level: int) -> None:
  sync_expanded_model(m, d)
  d._lib.mjApple_recomputeConstants(d._batch, level)


def set_const(m: Model, d: Data, groups: SetConstGroup = SetConstGroup.ALL) -> None:
  """Recompute derived model constants for the requested SetConstGroup flags."""
  if groups == SetConstGroup.NONE:
    return
  if groups == SetConstGroup.FIXED:
    _recompute(m, d, 2)
  elif groups == SetConstGroup.KIN0 or groups == SetConstGroup.INERT0:
    _recompute(m, d, 1)
  else:
    _recompute(m, d, 0)


def set_const_0(m: Model, d: Data) -> None:
  _recompute(m, d, 1)


def set_const_fixed(m: Model, d: Data) -> None:
  _recompute(m, d, 2)
