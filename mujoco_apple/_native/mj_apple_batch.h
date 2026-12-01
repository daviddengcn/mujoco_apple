// Copyright 2026 DeepMind Technologies Limited / majoco_apple contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MUJOCO_SRC_APPLE_BATCH_MJ_APPLE_BATCH_H_
#define MUJOCO_SRC_APPLE_BATCH_MJ_APPLE_BATCH_H_

#include <mujoco/mjdata.h>
#include <mujoco/mjexport.h>
#include <mujoco/mjmodel.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mjAppleBatch_ mjAppleBatch;

// Create a batched simulation from an XML string + optional in-memory VFS
// assets (e.g. STL meshes from MjSpec.assets).
MJAPI mjAppleBatch* mjApple_createFromMJB(
    const void* mjb,
    int mjb_size,
    int nsim,
    char* error,
    int error_sz);

mjAppleBatch* mjApple_createFromXMLVFS(
    const char* xml,
    int n_assets,
    const char** asset_names,
    const void** asset_data,
    const int* asset_sizes,
    int nsim,
    char* error,
    int error_sz);

MJAPI void mjApple_destroy(mjAppleBatch* batch);

// Configure opt fields on all per-env models (matches mjlab MujocoCfg).
MJAPI void mjApple_setOpt(
    mjAppleBatch* batch,
    double timestep,
    int integrator,
    int cone,
    int solver,
    int jacobian,
    int iterations,
    int ls_iterations,
    double impratio,
    const double* gravity3,
    int disableflags,
    int enableflags);

// Physics operations (parallelized across Apple Silicon cores via GCD).
MJAPI void mjApple_step(mjAppleBatch* batch, int nstep);
MJAPI void mjApple_forward(mjAppleBatch* batch);
MJAPI void mjApple_resetData(mjAppleBatch* batch, const uint8_t* mask);

// Domain randomization: sync model DR buffers -> per-env mjModels, run
// mj_setConst* in parallel, and sync derived fields back.
// level: 0 = set_const, 1 = set_const_0, 2 = set_const_fixed.
MJAPI void mjApple_recomputeConstants(mjAppleBatch* batch, int level);
MJAPI void mjApple_rays(
    mjAppleBatch* batch,
    int nrays,
    const float* pnt,
    const float* vec,
    const uint8_t* geomgroup6,
    int flg_static,
    const int* bodyexclude,
    float* dist,
    int* geomid,
    float* normal);

// Mark specific DR model fields as expanded (nworld = nsim) vs shared (nworld = 1).
// Field bitmask:
//   bit 0:  geom_friction      (nsim, ngeom, 3)
//   bit 1:  body_ipos          (nsim, nbody, 3)
//   bit 2:  body_mass          (nsim, nbody)
//   bit 3:  body_inertia       (nsim, nbody, 3)
//   bit 4:  body_iquat         (nsim, nbody, 4)
//   bit 5:  dof_armature       (nsim, nv)
//   bit 6:  dof_damping        (nsim, nv)
//   bit 7:  dof_frictionloss   (nsim, nv)
//   bit 8:  qpos0              (nsim, nq)
//   bit 9:  body_gravcomp      (nsim, nbody)
MJAPI void mjApple_setExpandedMask(mjAppleBatch* batch, uint64_t mask);

// Dimensions.
MJAPI int mjApple_nsim(const mjAppleBatch* b);
MJAPI int mjApple_nq(const mjAppleBatch* b);
MJAPI int mjApple_nv(const mjAppleBatch* b);
MJAPI int mjApple_nu(const mjAppleBatch* b);
MJAPI int mjApple_nbody(const mjAppleBatch* b);
MJAPI int mjApple_ngeom(const mjAppleBatch* b);
MJAPI int mjApple_nsite(const mjAppleBatch* b);
MJAPI int mjApple_nsensordata(const mjAppleBatch* b);
MJAPI int mjApple_ntendon(const mjAppleBatch* b);

// Zero-copy float32 data buffer accessors (SoA: leading dim = nsim).
MJAPI float* mjApple_qpos(mjAppleBatch* b);
MJAPI float* mjApple_qvel(mjAppleBatch* b);
MJAPI float* mjApple_qacc(mjAppleBatch* b);
MJAPI float* mjApple_qfrc_bias(mjAppleBatch* b);
MJAPI float* mjApple_qfrc_actuator(mjAppleBatch* b);
MJAPI float* mjApple_qfrc_constraint(mjAppleBatch* b);
MJAPI int* mjApple_nefc(mjAppleBatch* b);
MJAPI int* mjApple_efc_type(mjAppleBatch* b);
MJAPI int* mjApple_efc_id(mjAppleBatch* b);
MJAPI float* mjApple_efc_force(mjAppleBatch* b);
MJAPI int mjApple_njmax(const mjAppleBatch* b);
MJAPI float* mjApple_ctrl(mjAppleBatch* b);
MJAPI float* mjApple_qfrc_applied(mjAppleBatch* b);
MJAPI float* mjApple_xfrc_applied(mjAppleBatch* b);
MJAPI float* mjApple_xpos(mjAppleBatch* b);
MJAPI float* mjApple_xquat(mjAppleBatch* b);
MJAPI float* mjApple_xmat(mjAppleBatch* b);
MJAPI float* mjApple_cvel(mjAppleBatch* b);
MJAPI float* mjApple_geom_xpos(mjAppleBatch* b);
MJAPI float* mjApple_geom_xmat(mjAppleBatch* b);
MJAPI float* mjApple_site_xpos(mjAppleBatch* b);
MJAPI float* mjApple_site_xmat(mjAppleBatch* b);
MJAPI float* mjApple_sensordata(mjAppleBatch* b);
MJAPI float* mjApple_subtree_angmom(mjAppleBatch* b);
MJAPI float* mjApple_subtree_com(mjAppleBatch* b);
MJAPI float* mjApple_xipos(mjAppleBatch* b);
MJAPI float* mjApple_actuator_force(mjAppleBatch* b);
MJAPI float* mjApple_ten_length(mjAppleBatch* b);
MJAPI float* mjApple_ten_velocity(mjAppleBatch* b);
MJAPI float* mjApple_time(mjAppleBatch* b);

// Zero-copy float32 model DR buffer accessors (leading dim = nsim).
MJAPI float* mjApple_model_geom_friction(mjAppleBatch* b);
MJAPI float* mjApple_model_body_ipos(mjAppleBatch* b);
MJAPI float* mjApple_model_body_mass(mjAppleBatch* b);
MJAPI float* mjApple_model_body_inertia(mjAppleBatch* b);
MJAPI float* mjApple_model_body_iquat(mjAppleBatch* b);
MJAPI float* mjApple_model_body_subtreemass(mjAppleBatch* b);
MJAPI float* mjApple_model_body_invweight0(mjAppleBatch* b);
MJAPI float* mjApple_model_dof_armature(mjAppleBatch* b);
MJAPI float* mjApple_model_dof_damping(mjAppleBatch* b);
MJAPI float* mjApple_model_dof_frictionloss(mjAppleBatch* b);
MJAPI float* mjApple_model_dof_invweight0(mjAppleBatch* b);
MJAPI float* mjApple_model_qpos0(mjAppleBatch* b);
MJAPI float* mjApple_model_body_gravcomp(mjAppleBatch* b);
MJAPI float* mjApple_model_tendon_length0(mjAppleBatch* b);
MJAPI float* mjApple_model_tendon_invweight0(mjAppleBatch* b);

#ifdef __cplusplus
}
#endif

#endif  // MUJOCO_SRC_APPLE_BATCH_MJ_APPLE_BATCH_H_
