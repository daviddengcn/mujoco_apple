"""Forward dynamics stepping for mujoco_apple."""

from __future__ import annotations

from mujoco_apple._src.native import sync_expanded_model
from mujoco_apple._src.types import Data, Model


def step(m: Model, d: Data) -> None:
  """Advance simulation by one step across all worlds."""
  sync_expanded_model(m, d)
  d._lib.mjApple_step(d._batch, 1)


def forward(m: Model, d: Data) -> None:
  """Compute forward dynamics without advancing time."""
  sync_expanded_model(m, d)
  d._lib.mjApple_forward(d._batch)
