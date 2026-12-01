"""Drop-in mujoco_warp-compatible shim backed by the Apple GCD batch engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import enum
import glob
import hashlib
import os
import platform
import subprocess
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import warp as wp

_LIB: ctypes.CDLL | None = None
_PENDING_SPEC: tuple[str, dict[str, bytes]] | None = None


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


def set_pending_spec(xml: str, assets: dict[str, bytes]) -> None:
  """Store (xml, assets) from Scene.compile() for put_data()."""
  global _PENDING_SPEC
  _PENDING_SPEC = (xml, assets)


def _find_mujoco_lib() -> tuple[str, str]:
  """Return (include_dir, libmujoco_dylib_path) from the installed mujoco package."""
  mj_dir = os.path.dirname(os.path.abspath(mujoco.__file__))
  inc_dir = os.path.join(mj_dir, "include")
  libs = sorted(glob.glob(os.path.join(mj_dir, "libmujoco*.dylib")))
  if not os.path.isdir(inc_dir) or not libs:
    raise FileNotFoundError(
      f"Could not locate MuJoCo headers/dylib inside {mj_dir} (found libs={libs})"
    )
  return inc_dir, libs[0]


def _compile_native_lib(src_dir: str) -> str:
  """Compile mj_apple_batch.cc against the runtime mujoco package and cache the dylib."""
  cc_path = os.path.join(src_dir, "mj_apple_batch.cc")
  h_path = os.path.join(src_dir, "mj_apple_batch.h")
  if not os.path.exists(cc_path):
    raise FileNotFoundError(f"Native source not found: {cc_path}")

  inc_dir, mj_lib = _find_mujoco_lib()
  mj_dir = os.path.dirname(mj_lib)

  hasher = hashlib.sha256()
  for p in (cc_path, h_path):
    if os.path.exists(p):
      with open(p, "rb") as f:
        hasher.update(f.read())
  hasher.update(f"{mujoco.__version__}:{platform.machine()}:{mj_lib}".encode("utf-8"))
  key = hasher.hexdigest()[:16]

  cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "mujoco_apple", key)
  os.makedirs(cache_dir, exist_ok=True)
  out_dylib = os.path.join(cache_dir, "libmujoco_apple_batch.dylib")
  if os.path.exists(out_dylib):
    return out_dylib

  tmp_dylib = f"{out_dylib}.{os.getpid()}.tmp"
  cmd = [
    "clang++",
    "-std=c++20",
    "-O3",
    "-shared",
    "-fPIC",
    f"-I{inc_dir}",
    f"-I{src_dir}",
    cc_path,
    mj_lib,
    f"-Wl,-rpath,{mj_dir}",
    "-o",
    tmp_dylib,
  ]
  subprocess.run(cmd, check=True)
  os.replace(tmp_dylib, out_dylib)
  return out_dylib


def _resolve_lib_path() -> str:
  env_lib = os.environ.get("MUJOCO_APPLE_LIB")
  if env_lib and os.path.exists(env_lib):
    return env_lib

  here = os.path.dirname(os.path.abspath(__file__))
  native_dir = os.path.join(here, "_native")
  bundled = os.path.join(native_dir, "libmujoco_apple_batch.dylib")
  if os.path.exists(bundled):
    return bundled

  return _compile_native_lib(native_dir)


def _load_lib() -> ctypes.CDLL:
  global _LIB
  if _LIB is not None:
    return _LIB

  lib_path = _resolve_lib_path()
  lib = ctypes.CDLL(lib_path)
  vp = ctypes.c_void_p
  fp = ctypes.POINTER(ctypes.c_float)
  dp = ctypes.POINTER(ctypes.c_double)

  lib.mjApple_createFromXMLVFS.argtypes = [
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(vp),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
  ]
  lib.mjApple_createFromXMLVFS.restype = vp
  lib.mjApple_destroy.argtypes = [vp]
  lib.mjApple_destroy.restype = None

  lib.mjApple_setOpt.argtypes = [
    vp,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    dp,
    ctypes.c_int,
    ctypes.c_int,
  ]
  lib.mjApple_setOpt.restype = None

  lib.mjApple_step.argtypes = [vp, ctypes.c_int]
  lib.mjApple_step.restype = None
  lib.mjApple_forward.argtypes = [vp]
  lib.mjApple_forward.restype = None
  lib.mjApple_resetData.argtypes = [vp, ctypes.POINTER(ctypes.c_uint8)]
  lib.mjApple_resetData.restype = None
  lib.mjApple_recomputeConstants.argtypes = [vp, ctypes.c_int]
  lib.mjApple_recomputeConstants.restype = None
  lib.mjApple_setExpandedMask.argtypes = [vp, ctypes.c_uint64]
  lib.mjApple_setExpandedMask.restype = None
  lib.mjApple_rays.argtypes = [
    vp,
    ctypes.c_int,
    fp,
    fp,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    fp,
    ctypes.POINTER(ctypes.c_int),
    fp,
  ]
  lib.mjApple_rays.restype = None

  for fn in (
    "mjApple_nsim",
    "mjApple_nq",
    "mjApple_nv",
    "mjApple_nu",
    "mjApple_nbody",
    "mjApple_ngeom",
    "mjApple_nsite",
    "mjApple_nsensordata",
    "mjApple_ntendon",
    "mjApple_njmax",
  ):
    getattr(lib, fn).argtypes = [vp]
    getattr(lib, fn).restype = ctypes.c_int

  ip = ctypes.POINTER(ctypes.c_int)
  for fn in ("mjApple_nefc", "mjApple_efc_type", "mjApple_efc_id"):
    getattr(lib, fn).argtypes = [vp]
    getattr(lib, fn).restype = ip

  for fn in (
    "mjApple_qpos",
    "mjApple_qvel",
    "mjApple_qacc",
    "mjApple_qfrc_bias",
    "mjApple_qfrc_actuator",
    "mjApple_qfrc_constraint",
    "mjApple_efc_force",
    "mjApple_ctrl",
    "mjApple_qfrc_applied",
    "mjApple_xfrc_applied",
    "mjApple_xpos",
    "mjApple_xquat",
    "mjApple_xmat",
    "mjApple_cvel",
    "mjApple_geom_xpos",
    "mjApple_geom_xmat",
    "mjApple_site_xpos",
    "mjApple_site_xmat",
    "mjApple_sensordata",
    "mjApple_subtree_angmom",
    "mjApple_subtree_com",
    "mjApple_xipos",
    "mjApple_actuator_force",
    "mjApple_ten_length",
    "mjApple_ten_velocity",
    "mjApple_time",
    "mjApple_model_geom_friction",
    "mjApple_model_body_ipos",
    "mjApple_model_body_mass",
    "mjApple_model_body_inertia",
    "mjApple_model_body_iquat",
    "mjApple_model_body_subtreemass",
    "mjApple_model_body_invweight0",
    "mjApple_model_dof_armature",
    "mjApple_model_dof_damping",
    "mjApple_model_dof_frictionloss",
    "mjApple_model_dof_invweight0",
    "mjApple_model_qpos0",
    "mjApple_model_body_gravcomp",
    "mjApple_model_tendon_length0",
    "mjApple_model_tendon_invweight0",
  ):
    getattr(lib, fn).argtypes = [vp]
    getattr(lib, fn).restype = fp

  _LIB = lib
  return lib


def _view_wp(ptr: Any, shape: tuple[int, ...], dtype: Any = np.float32) -> wp.array:
  total = 1
  for s in shape:
    total *= s
  wp_dtype = wp.int32 if dtype == np.int32 else wp.float32
  if total == 0:
    return wp.zeros(shape, dtype=wp_dtype, device="cpu")
  arr = np.ctypeslib.as_array(ptr, shape=(total,)).reshape(shape)
  return wp.from_numpy(arr, dtype=wp_dtype, device="cpu")


_FIELD_BITS = {
  "geom_friction": 0,
  "body_ipos": 1,
  "body_mass": 2,
  "body_inertia": 3,
  "body_iquat": 4,
  "dof_armature": 5,
  "dof_damping": 6,
  "dof_frictionloss": 7,
  "qpos0": 8,
  "body_gravcomp": 9,
}


def _broadcast_wp(arr: np.ndarray, keepalive: list[Any]) -> wp.array:
  if np.issubdtype(arr.dtype, np.floating):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    wp_dtype = wp.float32
  elif np.issubdtype(arr.dtype, np.integer):
    a = np.ascontiguousarray(arr, dtype=np.int32)
    wp_dtype = wp.int32
  else:
    a = np.ascontiguousarray(arr)
    wp_dtype = wp.dtype_from_numpy(a.dtype)
  keepalive.append(a)
  if a.size == 0:
    return wp.zeros((1, *a.shape), dtype=wp_dtype, device="cpu")
  return wp.array(
    ptr=a.ctypes.data,
    shape=(1, *a.shape),
    strides=(0, *a.strides),
    dtype=wp_dtype,
    device="cpu",
  )


@dataclass
class Model:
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
        wp_arr = _broadcast_wp(val, self._keepalive)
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

    self.qpos = _view_wp(lib.mjApple_qpos(batch), (nsim, nq))
    self.qvel = _view_wp(lib.mjApple_qvel(batch), (nsim, nv))
    self.qacc = _view_wp(lib.mjApple_qacc(batch), (nsim, nv))
    self.qfrc_bias = _view_wp(lib.mjApple_qfrc_bias(batch), (nsim, nv))
    self.qfrc_actuator = _view_wp(lib.mjApple_qfrc_actuator(batch), (nsim, nv))
    self.qfrc_constraint = _view_wp(lib.mjApple_qfrc_constraint(batch), (nsim, nv))
    njmax = lib.mjApple_njmax(batch)
    self.nefc = _view_wp(lib.mjApple_nefc(batch), (nsim,), np.int32)
    self.efc = SimpleNamespace(
      type=_view_wp(lib.mjApple_efc_type(batch), (nsim, njmax), np.int32),
      id=_view_wp(lib.mjApple_efc_id(batch), (nsim, njmax), np.int32),
      force=_view_wp(lib.mjApple_efc_force(batch), (nsim, njmax)),
    )
    self.ctrl = _view_wp(lib.mjApple_ctrl(batch), (nsim, nu))
    self.qfrc_applied = _view_wp(lib.mjApple_qfrc_applied(batch), (nsim, nv))
    self.xfrc_applied = _view_wp(lib.mjApple_xfrc_applied(batch), (nsim, nbody, 6))
    self.xpos = _view_wp(lib.mjApple_xpos(batch), (nsim, nbody, 3))
    self.xquat = _view_wp(lib.mjApple_xquat(batch), (nsim, nbody, 4))
    self.xmat = _view_wp(lib.mjApple_xmat(batch), (nsim, nbody, 3, 3))
    self.cvel = _view_wp(lib.mjApple_cvel(batch), (nsim, nbody, 6))
    self.geom_xpos = _view_wp(lib.mjApple_geom_xpos(batch), (nsim, ngeom, 3))
    self.geom_xmat = _view_wp(lib.mjApple_geom_xmat(batch), (nsim, ngeom, 3, 3))
    self.site_xpos = _view_wp(lib.mjApple_site_xpos(batch), (nsim, nsite, 3))
    self.site_xmat = _view_wp(lib.mjApple_site_xmat(batch), (nsim, nsite, 3, 3))
    self.sensordata = _view_wp(lib.mjApple_sensordata(batch), (nsim, nsens))
    self.subtree_angmom = _view_wp(lib.mjApple_subtree_angmom(batch), (nsim, nbody, 3))
    self.subtree_com = _view_wp(lib.mjApple_subtree_com(batch), (nsim, nbody, 3))
    self.xipos = _view_wp(lib.mjApple_xipos(batch), (nsim, nbody, 3))
    self.actuator_force = _view_wp(lib.mjApple_actuator_force(batch), (nsim, nu))
    ntendon = lib.mjApple_ntendon(batch)
    self.ten_length = _view_wp(lib.mjApple_ten_length(batch), (nsim, ntendon))
    self.ten_velocity = _view_wp(lib.mjApple_ten_velocity(batch), (nsim, ntendon))
    self.mocap_pos = wp.zeros((nsim, 0, 3), dtype=wp.float32, device="cpu")
    self.mocap_quat = wp.zeros((nsim, 0, 4), dtype=wp.float32, device="cpu")
    self.time = _view_wp(lib.mjApple_time(batch), (nsim,))

  def __del__(self) -> None:
    if getattr(self, "_batch", None) is not None and getattr(self, "_lib", None) is not None:
      self._lib.mjApple_destroy(self._batch)
      self._batch = None


def put_model(mj_model: mujoco.MjModel) -> Model:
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
  del mj_data, nconmax, njmax, nccdmax
  if _PENDING_SPEC is None:
    raise RuntimeError(
      "mujoco_apple.set_pending_spec(xml, assets) was not called before put_data()"
    )
  xml, assets = _PENDING_SPEC
  lib = _load_lib()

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


def _sync_expanded_model(m: Model, d: Data) -> None:
  lib = d._lib
  batch = d._batch
  nsim = lib.mjApple_nsim(batch)
  mask = 0
  getters = {
    "geom_friction": (lib.mjApple_model_geom_friction, (nsim, lib.mjApple_ngeom(batch), 3)),
    "body_ipos": (lib.mjApple_model_body_ipos, (nsim, lib.mjApple_nbody(batch), 3)),
    "body_mass": (lib.mjApple_model_body_mass, (nsim, lib.mjApple_nbody(batch))),
    "body_inertia": (lib.mjApple_model_body_inertia, (nsim, lib.mjApple_nbody(batch), 3)),
    "body_iquat": (lib.mjApple_model_body_iquat, (nsim, lib.mjApple_nbody(batch), 4)),
    "dof_armature": (lib.mjApple_model_dof_armature, (nsim, lib.mjApple_nv(batch))),
    "dof_damping": (lib.mjApple_model_dof_damping, (nsim, lib.mjApple_nv(batch))),
    "dof_frictionloss": (lib.mjApple_model_dof_frictionloss, (nsim, lib.mjApple_nv(batch))),
    "qpos0": (lib.mjApple_model_qpos0, (nsim, lib.mjApple_nq(batch))),
    "body_gravcomp": (lib.mjApple_model_body_gravcomp, (nsim, lib.mjApple_nbody(batch))),
  }
  for name, bit in _FIELD_BITS.items():
    arr = getattr(m, name, None)
    if arr is not None and arr.shape[0] == nsim and nsim > 1:
      mask |= 1 << bit
      getter, shape = getters[name]
      total = 1
      for s in shape:
        total *= s
      if total > 0:
        dst = np.ctypeslib.as_array(getter(batch), shape=(total,)).reshape(shape)
        src = arr.numpy()
        if dst.ctypes.data != src.ctypes.data:
          np.copyto(dst, src)
          setattr(m, name, wp.from_numpy(dst, dtype=wp.float32, device="cpu"))
  lib.mjApple_setExpandedMask(batch, mask)


def step(m: Model, d: Data) -> None:
  _sync_expanded_model(m, d)
  d._lib.mjApple_step(d._batch, 1)


def forward(m: Model, d: Data) -> None:
  _sync_expanded_model(m, d)
  d._lib.mjApple_forward(d._batch)


def reset_data(m: Model, d: Data, reset: wp.array | None = None) -> None:
  del m
  if reset is None:
    d._lib.mjApple_resetData(d._batch, None)
  else:
    mask_np = np.ascontiguousarray(reset.numpy().astype(np.uint8))
    ptr = mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    d._lib.mjApple_resetData(d._batch, ptr)


def _recompute(m: Model, d: Data, level: int) -> None:
  _sync_expanded_model(m, d)
  d._lib.mjApple_recomputeConstants(d._batch, level)


def set_const(m: Model, d: Data, groups: SetConstGroup = SetConstGroup.ALL) -> None:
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


def refit_bvh(m: Model, d: Data, rc: Any) -> None:
  del m, d, rc


def create_render_context(*args: Any, **kwargs: Any) -> RenderContext:
  del args, kwargs
  return RenderContext()


def render(m: Model, d: Data, rc: Any) -> None:
  del m, d, rc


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
