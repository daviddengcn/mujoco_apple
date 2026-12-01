"""BVH stubs for mujoco_apple."""

from __future__ import annotations

from typing import Any

from mujoco_apple._src.types import Data, Model


def refit_bvh(m: Model, d: Data, rc: Any) -> None:
  del m, d, rc
