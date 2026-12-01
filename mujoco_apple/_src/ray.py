"""Batched raycasting for mujoco_apple."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import warp as wp

from mujoco_apple._src.types import Data, Model


def rays(
  m: Model,
  d: Data,
  pnt: wp.array,
  vec: wp.array,
  geomgroup: Any = None,
  flg_static: bool = True,
  bodyexclude: wp.array | None = None,
  dist: wp.array | None = None,
  geomid: wp.array | None = None,
  normal: wp.array | None = None,
  rc: Any = None,
) -> None:
  """Cast batched rays across all worlds."""
  del m, rc
  nsim = d.nworld
  nrays = pnt.shape[1]
  pnt_np = np.ascontiguousarray(pnt.numpy(), dtype=np.float32)
  vec_np = np.ascontiguousarray(vec.numpy(), dtype=np.float32)
  dist_np = np.empty((nsim, nrays), dtype=np.float32)
  gid_np = np.empty((nsim, nrays), dtype=np.int32)
  nrm_np = np.empty((nsim, nrays, 3), dtype=np.float32)

  gg_ptr = None
  if geomgroup is not None and not all(int(g) < 0 for g in geomgroup):
    gg_np = np.ascontiguousarray([max(0, int(g)) for g in geomgroup], dtype=np.uint8)
    gg_ptr = gg_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

  bex_ptr = None
  if bodyexclude is not None:
    bex_np = np.ascontiguousarray(bodyexclude.numpy(), dtype=np.int32)
    bex_ptr = bex_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

  d._lib.mjApple_rays(
    d._batch,
    int(nrays),
    pnt_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    vec_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    gg_ptr,
    1 if flg_static else 0,
    bex_ptr,
    dist_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    gid_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    nrm_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
  )
  if dist is not None:
    wp.copy(dist, wp.from_numpy(dist_np, dtype=wp.float32, device="cpu"))
  if geomid is not None:
    wp.copy(geomid, wp.from_numpy(gid_np, dtype=wp.int32, device="cpu"))
  if normal is not None:
    wp.copy(normal, wp.from_numpy(nrm_np, dtype=wp.float32, device="cpu"))
