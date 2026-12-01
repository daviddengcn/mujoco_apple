"""Model and data I/O for mujoco_apple."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import warp as wp

from mujoco_apple._src.native import load_lib
from mujoco_apple._src.types import BroadphaseFilter, BroadphaseType, Data, Model

_PENDING_SPEC: tuple[str, dict[str, bytes]] | None = None


def set_pending_spec(xml: str, assets: dict[str, bytes]) -> None:
  """Store (xml, assets) from Scene.compile() for put_data()."""
  global _PENDING_SPEC
  _PENDING_SPEC = (xml, assets)


def put_model(mj_model: mujoco.MjModel) -> Model:
  """Copy an MjModel into a mujoco_apple Model."""
  keepalive: list[Any] = []

  def to_wp(arr: np.ndarray) -> wp.array:
    a = np.ascontiguousarray(arr, dtype=np.float32)[None, ...]
    keepalive.append(a)
    return wp.from_numpy(a, dtype=wp.float32, device="cpu")

  return Model(
    opt=SimpleNamespace(
      ls_parallel=True,
      contact_sensor_maxmatch=64,
      timestep=float(mj_model.opt.timestep),
      broadphase=BroadphaseType.NXN,
      broadphase_filter=BroadphaseFilter(0),
      graph_conditional=False,
    ),
    geom_friction=to_wp(mj_model.geom_friction),
    body_ipos=to_wp(mj_model.body_ipos),
    body_mass=to_wp(mj_model.body_mass),
    body_inertia=to_wp(mj_model.body_inertia),
    body_iquat=to_wp(mj_model.body_iquat),
    body_subtreemass=to_wp(mj_model.body_subtreemass),
    body_invweight0=to_wp(mj_model.body_invweight0),
    dof_armature=to_wp(mj_model.dof_armature),
    dof_damping=to_wp(mj_model.dof_damping),
    dof_frictionloss=to_wp(mj_model.dof_frictionloss),
    dof_invweight0=to_wp(mj_model.dof_invweight0),
    qpos0=to_wp(mj_model.qpos0),
    body_gravcomp=to_wp(mj_model.body_gravcomp),
    tendon_length0=to_wp(mj_model.tendon_length0),
    tendon_invweight0=to_wp(mj_model.tendon_invweight0),
    _mj_model=mj_model,
    _keepalive=keepalive,
  )


def put_data(
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  nworld: int = 1,
  nconmax: int | None = None,
  njmax: int | None = None,
  nccdmax: int | None = None,
) -> Data:
  """Allocate batched Data across nworld Apple GCD workers."""
  del mj_data, nconmax, njmax, nccdmax
  if _PENDING_SPEC is None:
    raise RuntimeError(
      "mujoco_apple.set_pending_spec(xml, assets) was not called before put_data()"
    )
  xml, assets = _PENDING_SPEC
  lib = load_lib()

  names = list(assets.keys())
  n_assets = len(names)
  c_names = (ctypes.c_char_p * max(1, n_assets))()
  c_ptrs = (ctypes.c_void_p * max(1, n_assets))()
  c_sizes = (ctypes.c_int * max(1, n_assets))()
  keep_bufs = []
  for idx, k in enumerate(names):
    c_names[idx] = k.encode("utf-8")
    raw = assets[k]
    buf = ctypes.create_string_buffer(raw, len(raw))
    keep_bufs.append(buf)
    c_ptrs[idx] = ctypes.cast(buf, ctypes.c_void_p)
    c_sizes[idx] = len(raw)

  xml = xml.replace("<default/>", "").replace('<default class=""/>', "")
  err = ctypes.create_string_buffer(1024)
  batch = lib.mjApple_createFromXMLVFS(
    xml.encode("utf-8"),
    n_assets,
    c_names,
    c_ptrs,
    c_sizes,
    int(nworld),
    err,
    1024,
  )
  if not batch:
    raise RuntimeError(f"mjApple_createFromXMLVFS failed: {err.value.decode()}")

  grav = (ctypes.c_double * 3)(*mj_model.opt.gravity)
  lib.mjApple_setOpt(
    batch,
    float(mj_model.opt.timestep),
    int(mj_model.opt.integrator),
    int(mj_model.opt.cone),
    int(mj_model.opt.solver),
    int(mj_model.opt.jacobian),
    int(mj_model.opt.iterations),
    int(mj_model.opt.ls_iterations),
    float(mj_model.opt.impratio),
    grav,
    int(mj_model.opt.disableflags),
    int(mj_model.opt.enableflags),
  )
  return Data(batch, lib)


def reset_data(m: Model, d: Data, reset: wp.array | None = None) -> None:
  """Reset simulation data for all or masked worlds."""
  del m
  if reset is None:
    d._lib.mjApple_resetData(d._batch, None)
  else:
    mask_np = np.ascontiguousarray(reset.numpy().astype(np.uint8))
    ptr = mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    d._lib.mjApple_resetData(d._batch, ptr)
