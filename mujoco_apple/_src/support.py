"""Support utilities for mujoco_apple."""

from __future__ import annotations

import mujoco
import numpy as np
import warp as wp

from mujoco_apple._src.types import Data, Model


def jac(
  m: Model,
  d: Data,
  jacp: wp.array | None,
  jacr: wp.array | None,
  point: wp.array,
  body: wp.array,
) -> None:
  """Compute translational and rotational Jacobian for point on body."""
  mj_model = m._mj_model
  if mj_model is None:
    raise RuntimeError("Model._mj_model is required for jac()")

  mj_data = mujoco.MjData(mj_model)
  nsim = d.nworld
  nv = mj_model.nv
  qpos_np = d.qpos.numpy()
  point_np = point.numpy()
  body_np = body.numpy()

  jacp_out = np.zeros((nsim, 3, nv), dtype=np.float32) if jacp is not None else None
  jacr_out = np.zeros((nsim, 3, nv), dtype=np.float32) if jacr is not None else None
  jp = np.empty((3, nv), dtype=np.float64) if jacp is not None else None
  jr = np.empty((3, nv), dtype=np.float64) if jacr is not None else None

  for i in range(nsim):
    mj_data.qpos[:] = qpos_np[i]
    mujoco.mj_kinematics(mj_model, mj_data)
    mujoco.mj_jac(mj_model, mj_data, jp, jr, np.asarray(point_np[i], dtype=np.float64), int(body_np[i]))
    if jacp_out is not None and jp is not None:
      jacp_out[i] = jp
    if jacr_out is not None and jr is not None:
      jacr_out[i] = jr

  if jacp is not None and jacp_out is not None:
    wp.copy(jacp, wp.from_numpy(jacp_out, dtype=wp.float32, device="cpu"))
  if jacr is not None and jacr_out is not None:
    wp.copy(jacr, wp.from_numpy(jacr_out, dtype=wp.float32, device="cpu"))
