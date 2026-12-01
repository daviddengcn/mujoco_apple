"""Core types for mujoco_apple matching the mujoco_warp API."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import enum
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import warp as wp

from mujoco_apple._src.native import broadcast_wp, view_wp


class BroadphaseType(enum.IntEnum):
  """Type of broadphase algorithm."""

  NXN = 0
  SAP_TILE = 1
  SAP_SEGMENTED = 2


class BroadphaseFilter(enum.IntFlag):
  """Bitmask specifying which collision functions to run during broadphase."""

  PLANE = 1 << 0
  SPHERE = 1 << 1
  AABB = 1 << 2
  OBB = 1 << 3


class SetConstGroup(enum.IntFlag):
  """Groups of set_const computations."""

  NONE = 0
  FIXED = 1 << 0
  KIN0 = 1 << 1
  INERT0 = 1 << 2
  ALL = FIXED | KIN0 | INERT0


Option = SimpleNamespace
RenderContext = SimpleNamespace


@dataclass
class Model:
  """Batched simulation model wrapper."""

  opt: SimpleNamespace = field(
    default_factory=lambda: SimpleNamespace(
      ls_parallel=True,
      contact_sensor_maxmatch=64,
      timestep=0.002,
      broadphase=BroadphaseType.NXN,
      broadphase_filter=BroadphaseFilter(0),
      graph_conditional=False,
    )
  )
  geom_friction: wp.array | None = None
  body_ipos: wp.array | None = None
  body_mass: wp.array | None = None
  body_inertia: wp.array | None = None
  body_iquat: wp.array | None = None
  body_subtreemass: wp.array | None = None
  body_invweight0: wp.array | None = None
  dof_armature: wp.array | None = None
  dof_damping: wp.array | None = None
  dof_frictionloss: wp.array | None = None
  dof_invweight0: wp.array | None = None
  qpos0: wp.array | None = None
  body_gravcomp: wp.array | None = None
  tendon_length0: wp.array | None = None
  tendon_invweight0: wp.array | None = None
  _mj_model: mujoco.MjModel | None = field(default=None, repr=False)
  _batch: Any = field(default=None, repr=False)
  _keepalive: list[Any] = field(default_factory=list, repr=False)

  def __getattr__(self, name: str) -> Any:
    if name.startswith("_") or self._mj_model is None or not hasattr(self._mj_model, name):
      raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    val = getattr(self._mj_model, name)
    if isinstance(val, np.ndarray):
      if np.issubdtype(val.dtype, np.floating):
        wp_arr = broadcast_wp(val, self._keepalive)
      else:
        a = np.ascontiguousarray(
          val, dtype=np.int32 if np.issubdtype(val.dtype, np.integer) else val.dtype
        )
        self._keepalive.append(a)
        wp_arr = wp.from_numpy(
          a, dtype=wp.int32 if np.issubdtype(val.dtype, np.integer) else None, device="cpu"
        )
      setattr(self, name, wp_arr)
      return wp_arr
    return val


class Data:
  """Batched simulation state wrapper backed by Apple GCD workers."""

  def __init__(self, batch: Any, lib: ctypes.CDLL) -> None:
    self._batch = batch
    self._lib = lib
    nsim = lib.mjApple_nsim(batch)
    self.nworld = nsim
    nq = lib.mjApple_nq(batch)
    nv = lib.mjApple_nv(batch)
    nu = lib.mjApple_nu(batch)
    nbody = lib.mjApple_nbody(batch)
    ngeom = lib.mjApple_ngeom(batch)
    nsite = lib.mjApple_nsite(batch)
    nsens = lib.mjApple_nsensordata(batch)

    self.qpos = view_wp(lib.mjApple_qpos(batch), (nsim, nq))
    self.qvel = view_wp(lib.mjApple_qvel(batch), (nsim, nv))
    self.qacc = view_wp(lib.mjApple_qacc(batch), (nsim, nv))
    self.qfrc_bias = view_wp(lib.mjApple_qfrc_bias(batch), (nsim, nv))
    self.qfrc_actuator = view_wp(lib.mjApple_qfrc_actuator(batch), (nsim, nv))
    self.qfrc_constraint = view_wp(lib.mjApple_qfrc_constraint(batch), (nsim, nv))
    njmax = lib.mjApple_njmax(batch)
    self.nefc = view_wp(lib.mjApple_nefc(batch), (nsim,), np.int32)
    self.efc = SimpleNamespace(
      type=view_wp(lib.mjApple_efc_type(batch), (nsim, njmax), np.int32),
      id=view_wp(lib.mjApple_efc_id(batch), (nsim, njmax), np.int32),
      force=view_wp(lib.mjApple_efc_force(batch), (nsim, njmax)),
    )
    self.ctrl = view_wp(lib.mjApple_ctrl(batch), (nsim, nu))
    self.qfrc_applied = view_wp(lib.mjApple_qfrc_applied(batch), (nsim, nv))
    self.xfrc_applied = view_wp(lib.mjApple_xfrc_applied(batch), (nsim, nbody, 6))
    self.xpos = view_wp(lib.mjApple_xpos(batch), (nsim, nbody, 3))
    self.xquat = view_wp(lib.mjApple_xquat(batch), (nsim, nbody, 4))
    self.xmat = view_wp(lib.mjApple_xmat(batch), (nsim, nbody, 3, 3))
    self.cvel = view_wp(lib.mjApple_cvel(batch), (nsim, nbody, 6))
    self.geom_xpos = view_wp(lib.mjApple_geom_xpos(batch), (nsim, ngeom, 3))
    self.geom_xmat = view_wp(lib.mjApple_geom_xmat(batch), (nsim, ngeom, 3, 3))
    self.site_xpos = view_wp(lib.mjApple_site_xpos(batch), (nsim, nsite, 3))
    self.site_xmat = view_wp(lib.mjApple_site_xmat(batch), (nsim, nsite, 3, 3))
    self.sensordata = view_wp(lib.mjApple_sensordata(batch), (nsim, nsens))
    self.subtree_angmom = view_wp(lib.mjApple_subtree_angmom(batch), (nsim, nbody, 3))
    self.subtree_com = view_wp(lib.mjApple_subtree_com(batch), (nsim, nbody, 3))
    self.xipos = view_wp(lib.mjApple_xipos(batch), (nsim, nbody, 3))
    self.actuator_force = view_wp(lib.mjApple_actuator_force(batch), (nsim, nu))
    ntendon = lib.mjApple_ntendon(batch)
    self.ten_length = view_wp(lib.mjApple_ten_length(batch), (nsim, ntendon))
    self.ten_velocity = view_wp(lib.mjApple_ten_velocity(batch), (nsim, ntendon))
    self.mocap_pos = wp.zeros((nsim, 0, 3), dtype=wp.float32, device="cpu")
    self.mocap_quat = wp.zeros((nsim, 0, 4), dtype=wp.float32, device="cpu")
    self.time = view_wp(lib.mjApple_time(batch), (nsim,))

  def __del__(self) -> None:
    if getattr(self, "_batch", None) is not None and getattr(self, "_lib", None) is not None:
      self._lib.mjApple_destroy(self._batch)
      self._batch = None
