"""Native library loader and expanded-model synchronization for mujoco_apple."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import platform
import subprocess
from typing import Any

import mujoco
import numpy as np
import warp as wp

_LIB: ctypes.CDLL | None = None

FIELD_BITS = {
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


def _find_mujoco_lib() -> tuple[str, str]:
  """Return (include_dir, libmujoco_dylib_path) from the installed mujoco package."""
  mj_dir = os.path.dirname(os.path.abspath(mujoco.__file__))
  inc_dir = os.path.join(mj_dir, "include")
  exact = os.path.join(mj_dir, f"libmujoco.{mujoco.__version__}.dylib")
  libs = [exact] if os.path.exists(exact) else sorted(glob.glob(os.path.join(mj_dir, "libmujoco*.dylib")))
  if not os.path.isdir(inc_dir) or not libs:
    raise FileNotFoundError(
      f"Could not locate MuJoCo headers/dylib inside {mj_dir} (found libs={libs})"
    )
  return inc_dir, libs[-1]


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
    "-Wl,-headerpad_max_install_names",
    "-o",
    tmp_dylib,
  ]
  subprocess.run(cmd, check=True)
  dylib_id = subprocess.check_output(["otool", "-D", mj_lib], text=True).splitlines()[-1].strip()
  if dylib_id:
    subprocess.run(["install_name_tool", "-change", dylib_id, mj_lib, tmp_dylib], check=True)
  os.replace(tmp_dylib, out_dylib)
  return out_dylib


def _resolve_lib_path() -> str:
  env_lib = os.environ.get("MUJOCO_APPLE_LIB")
  if env_lib and os.path.exists(env_lib):
    return env_lib

  pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  native_dir = os.path.join(pkg_dir, "_native")
  bundled = os.path.join(native_dir, "libmujoco_apple_batch.dylib")
  if os.path.exists(bundled):
    return bundled

  return _compile_native_lib(native_dir)


def load_lib() -> ctypes.CDLL:
  """Load and bind the Apple batch C++ shared library."""
  global _LIB
  if _LIB is not None:
    return _LIB

  lib_path = _resolve_lib_path()
  lib = ctypes.CDLL(lib_path)
  vp = ctypes.c_void_p
  fp = ctypes.POINTER(ctypes.c_float)
  dp = ctypes.POINTER(ctypes.c_double)

  lib.mjApple_createFromMJB.argtypes = [
    vp,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
  ]
  lib.mjApple_createFromMJB.restype = vp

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


def view_wp(ptr: Any, shape: tuple[int, ...], dtype: Any = np.float32) -> wp.array:
  total = 1
  for s in shape:
    total *= s
  wp_dtype = wp.int32 if dtype == np.int32 else wp.float32
  if total == 0:
    return wp.zeros(shape, dtype=wp_dtype, device="cpu")
  arr = np.ctypeslib.as_array(ptr, shape=(total,)).reshape(shape)
  return wp.from_numpy(arr, dtype=wp_dtype, device="cpu")


def broadcast_wp(arr: np.ndarray, keepalive: list[Any]) -> wp.array:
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


def sync_expanded_model(m: Any, d: Any) -> None:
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
  for name, bit in FIELD_BITS.items():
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
