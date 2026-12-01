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

#include "mj_apple_batch.h"

#include <dispatch/dispatch.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

inline void copy_d2f(float* dst, const mjtNum* src, int n) {
  for (int i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
}

inline void copy_f2d(mjtNum* dst, const float* src, int n) {
  for (int i = 0; i < n; ++i) dst[i] = static_cast<mjtNum>(src[i]);
}

}  // namespace

struct mjAppleBatch_ {
  int nsim = 0;
  int nq = 0;
  int nv = 0;
  int nu = 0;
  int nbody = 0;
  int ngeom = 0;
  int nsite = 0;
  int nsensordata = 0;
  int ntendon = 0;
  int njmax = 128;

  uint64_t expanded_mask = 0;

  mjModel* base_model = nullptr;
  int nworkers = 1;
  std::vector<mjModel*> worker_models;
  std::vector<mjData*> datas;

  // Contiguous SoA float32 data buffers (leading dim = nsim).
  std::vector<float> qpos;
  std::vector<float> qvel;
  std::vector<float> qacc;
  std::vector<float> qfrc_bias;
  std::vector<float> qfrc_actuator;
  std::vector<float> qfrc_constraint;
  std::vector<int> nefc;
  std::vector<int> efc_type;
  std::vector<int> efc_id;
  std::vector<float> efc_force;
  std::vector<float> ctrl;
  std::vector<float> qfrc_applied;
  std::vector<float> xfrc_applied;
  std::vector<float> xpos;
  std::vector<float> xquat;
  std::vector<float> xmat;
  std::vector<float> cvel;
  std::vector<float> geom_xpos;
  std::vector<float> geom_xmat;
  std::vector<float> site_xpos;
  std::vector<float> site_xmat;
  std::vector<float> sensordata;
  std::vector<float> subtree_angmom;
  std::vector<float> subtree_com;
  std::vector<float> xipos;
  std::vector<float> actuator_force;
  std::vector<float> ten_length;
  std::vector<float> ten_velocity;
  std::vector<float> time;

  // Contiguous SoA float32 model DR buffers (leading dim = nsim).
  std::vector<float> m_geom_friction;
  std::vector<float> m_body_ipos;
  std::vector<float> m_body_mass;
  std::vector<float> m_body_inertia;
  std::vector<float> m_body_iquat;
  std::vector<float> m_body_subtreemass;
  std::vector<float> m_body_invweight0;
  std::vector<float> m_dof_armature;
  std::vector<float> m_dof_damping;
  std::vector<float> m_dof_frictionloss;
  std::vector<float> m_dof_invweight0;
  std::vector<float> m_qpos0;
  std::vector<float> m_body_gravcomp;
  std::vector<float> m_tendon_length0;
  std::vector<float> m_tendon_invweight0;
};

static void push_inputs(mjAppleBatch* b, int i) {
  mjData* d = b->datas[i];
  copy_f2d(d->qpos, b->qpos.data() + i * b->nq, b->nq);
  copy_f2d(d->qvel, b->qvel.data() + i * b->nv, b->nv);
  if (b->nu > 0) copy_f2d(d->ctrl, b->ctrl.data() + i * b->nu, b->nu);
  copy_f2d(d->qfrc_applied, b->qfrc_applied.data() + i * b->nv, b->nv);
  copy_f2d(d->xfrc_applied, b->xfrc_applied.data() + i * b->nbody * 6,
           b->nbody * 6);
}

static void pull_outputs(mjAppleBatch* b, int i) {
  const mjData* d = b->datas[i];
  copy_d2f(b->qpos.data() + i * b->nq, d->qpos, b->nq);
  copy_d2f(b->qvel.data() + i * b->nv, d->qvel, b->nv);
  copy_d2f(b->qacc.data() + i * b->nv, d->qacc, b->nv);
  copy_d2f(b->qfrc_bias.data() + i * b->nv, d->qfrc_bias, b->nv);
  copy_d2f(b->qfrc_actuator.data() + i * b->nv, d->qfrc_actuator, b->nv);
  copy_d2f(b->qfrc_constraint.data() + i * b->nv, d->qfrc_constraint, b->nv);
  int nc = std::min(d->nefc, b->njmax);
  b->nefc[i] = nc;
  int* et = b->efc_type.data() + i * b->njmax;
  int* ei = b->efc_id.data() + i * b->njmax;
  float* ef = b->efc_force.data() + i * b->njmax;
  for (int k = 0; k < nc; ++k) {
    et[k] = d->efc_type[k];
    ei[k] = d->efc_id[k];
    ef[k] = static_cast<float>(d->efc_force[k]);
  }
  copy_d2f(b->xpos.data() + i * b->nbody * 3, d->xpos, b->nbody * 3);
  copy_d2f(b->xquat.data() + i * b->nbody * 4, d->xquat, b->nbody * 4);
  copy_d2f(b->xmat.data() + i * b->nbody * 9, d->xmat, b->nbody * 9);
  copy_d2f(b->cvel.data() + i * b->nbody * 6, d->cvel, b->nbody * 6);
  if (b->ngeom > 0) {
    copy_d2f(b->geom_xpos.data() + i * b->ngeom * 3, d->geom_xpos,
             b->ngeom * 3);
    copy_d2f(b->geom_xmat.data() + i * b->ngeom * 9, d->geom_xmat,
             b->ngeom * 9);
  }
  if (b->nsite > 0) {
    copy_d2f(b->site_xpos.data() + i * b->nsite * 3, d->site_xpos,
             b->nsite * 3);
    copy_d2f(b->site_xmat.data() + i * b->nsite * 9, d->site_xmat,
             b->nsite * 9);
  }
  if (b->nsensordata > 0) {
    copy_d2f(b->sensordata.data() + i * b->nsensordata, d->sensordata,
             b->nsensordata);
  }
  copy_d2f(b->subtree_angmom.data() + i * b->nbody * 3, d->subtree_angmom,
           b->nbody * 3);
  copy_d2f(b->subtree_com.data() + i * b->nbody * 3, d->subtree_com,
           b->nbody * 3);
  copy_d2f(b->xipos.data() + i * b->nbody * 3, d->xipos, b->nbody * 3);
  if (b->nu > 0) {
    copy_d2f(b->actuator_force.data() + i * b->nu, d->actuator_force, b->nu);
  }
  if (b->ntendon > 0) {
    copy_d2f(b->ten_length.data() + i * b->ntendon, d->ten_length, b->ntendon);
    copy_d2f(b->ten_velocity.data() + i * b->ntendon, d->ten_velocity,
             b->ntendon);
  }
  b->time[i] = static_cast<float>(d->time);
}

static void push_model_dr(mjAppleBatch* b, mjModel* m, int i) {
  uint64_t mask = b->expanded_mask;
  if (mask == 0) return;
  if (mask & (1ULL << 0))
    copy_f2d(m->geom_friction, b->m_geom_friction.data() + i * b->ngeom * 3,
             b->ngeom * 3);
  if (mask & (1ULL << 1))
    copy_f2d(m->body_ipos, b->m_body_ipos.data() + i * b->nbody * 3,
             b->nbody * 3);
  if (mask & (1ULL << 2))
    copy_f2d(m->body_mass, b->m_body_mass.data() + i * b->nbody, b->nbody);
  if (mask & (1ULL << 3))
    copy_f2d(m->body_inertia, b->m_body_inertia.data() + i * b->nbody * 3,
             b->nbody * 3);
  if (mask & (1ULL << 4))
    copy_f2d(m->body_iquat, b->m_body_iquat.data() + i * b->nbody * 4,
             b->nbody * 4);
  if (mask & (1ULL << 5))
    copy_f2d(m->dof_armature, b->m_dof_armature.data() + i * b->nv, b->nv);
  if (mask & (1ULL << 6))
    copy_f2d(m->dof_damping, b->m_dof_damping.data() + i * b->nv, b->nv);
  if (mask & (1ULL << 7))
    copy_f2d(m->dof_frictionloss, b->m_dof_frictionloss.data() + i * b->nv,
             b->nv);
  if (mask & (1ULL << 8))
    copy_f2d(m->qpos0, b->m_qpos0.data() + i * b->nq, b->nq);
  if (mask & (1ULL << 9))
    copy_f2d(m->body_gravcomp, b->m_body_gravcomp.data() + i * b->nbody,
             b->nbody);
  // Also push derived constants computed by mj_setConst.
  copy_f2d(m->body_subtreemass, b->m_body_subtreemass.data() + i * b->nbody,
           b->nbody);
  copy_f2d(m->body_invweight0, b->m_body_invweight0.data() + i * b->nbody * 2,
           b->nbody * 2);
  copy_f2d(m->dof_invweight0, b->m_dof_invweight0.data() + i * b->nv, b->nv);
  if (b->ntendon > 0) {
    copy_f2d(m->tendon_length0, b->m_tendon_length0.data() + i * b->ntendon,
             b->ntendon);
    copy_f2d(m->tendon_invweight0,
             b->m_tendon_invweight0.data() + i * b->ntendon, b->ntendon);
  }
}

static void pull_model_derived(mjAppleBatch* b, const mjModel* m, int i) {
  copy_d2f(b->m_body_subtreemass.data() + i * b->nbody, m->body_subtreemass,
           b->nbody);
  copy_d2f(b->m_body_invweight0.data() + i * b->nbody * 2, m->body_invweight0,
           b->nbody * 2);
  copy_d2f(b->m_dof_invweight0.data() + i * b->nv, m->dof_invweight0, b->nv);
  if (b->ntendon > 0) {
    copy_d2f(b->m_tendon_length0.data() + i * b->ntendon, m->tendon_length0,
             b->ntendon);
    copy_d2f(b->m_tendon_invweight0.data() + i * b->ntendon,
             m->tendon_invweight0, b->ntendon);
  }
}

template <typename Fn>
static void parallel_workers(mjAppleBatch* b, Fn&& fn) {
  int nw = b->nworkers;
  int nsim = b->nsim;
  dispatch_queue_t q =
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0);
  dispatch_apply(static_cast<size_t>(nw), q, ^(size_t w) {
    int wi = static_cast<int>(w);
    int start = (wi * nsim) / nw;
    int end = ((wi + 1) * nsim) / nw;
    mjModel* m = b->worker_models[wi];
    for (int i = start; i < end; ++i) {
      fn(m, i);
    }
  });
}

static mjAppleBatch* mjApple_initFromBaseModel(mjModel* base, int nsim) {
  auto* b = new mjAppleBatch_();
  b->nsim = nsim;
  b->nq = base->nq;
  b->nv = base->nv;
  b->nu = base->nu;
  b->nbody = base->nbody;
  b->ngeom = base->ngeom;
  b->nsite = base->nsite;
  b->nsensordata = base->nsensordata;
  b->ntendon = base->ntendon;
  b->base_model = base;

  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) hw = 8;
  b->nworkers = std::min(nsim, hw);
  b->worker_models.resize(b->nworkers);
  for (int w = 0; w < b->nworkers; ++w) {
    b->worker_models[w] = mj_copyModel(nullptr, base);
  }
  b->datas.resize(nsim);
  for (int i = 0; i < nsim; ++i) {
    b->datas[i] = mj_makeData(base);
  }
  mj_forward(base, b->datas[0]);

  b->qpos.assign(nsim * b->nq, 0.0f);
  b->qvel.assign(nsim * b->nv, 0.0f);
  b->qacc.assign(nsim * b->nv, 0.0f);
  b->qfrc_bias.assign(nsim * b->nv, 0.0f);
  b->qfrc_actuator.assign(nsim * b->nv, 0.0f);
  b->qfrc_constraint.assign(nsim * b->nv, 0.0f);
  b->nefc.assign(nsim, 0);
  b->efc_type.assign(nsim * b->njmax, 0);
  b->efc_id.assign(nsim * b->njmax, 0);
  b->efc_force.assign(nsim * b->njmax, 0.0f);
  b->ctrl.assign(nsim * b->nu, 0.0f);
  b->qfrc_applied.assign(nsim * b->nv, 0.0f);
  b->xfrc_applied.assign(nsim * b->nbody * 6, 0.0f);
  b->xpos.assign(nsim * b->nbody * 3, 0.0f);
  b->xquat.assign(nsim * b->nbody * 4, 0.0f);
  b->xmat.assign(nsim * b->nbody * 9, 0.0f);
  b->cvel.assign(nsim * b->nbody * 6, 0.0f);
  b->geom_xpos.assign(nsim * b->ngeom * 3, 0.0f);
  b->geom_xmat.assign(nsim * b->ngeom * 9, 0.0f);
  b->site_xpos.assign(nsim * b->nsite * 3, 0.0f);
  b->site_xmat.assign(nsim * b->nsite * 9, 0.0f);
  b->sensordata.assign(nsim * b->nsensordata, 0.0f);
  b->subtree_angmom.assign(nsim * b->nbody * 3, 0.0f);
  b->subtree_com.assign(nsim * b->nbody * 3, 0.0f);
  b->xipos.assign(nsim * b->nbody * 3, 0.0f);
  b->actuator_force.assign(nsim * b->nu, 0.0f);
  b->ten_length.assign(nsim * b->ntendon, 0.0f);
  b->ten_velocity.assign(nsim * b->ntendon, 0.0f);
  b->time.assign(nsim, 0.0f);

  b->m_geom_friction.assign(nsim * b->ngeom * 3, 0.0f);
  b->m_body_ipos.assign(nsim * b->nbody * 3, 0.0f);
  b->m_body_mass.assign(nsim * b->nbody, 0.0f);
  b->m_body_inertia.assign(nsim * b->nbody * 3, 0.0f);
  b->m_body_iquat.assign(nsim * b->nbody * 4, 0.0f);
  b->m_body_subtreemass.assign(nsim * b->nbody, 0.0f);
  b->m_body_invweight0.assign(nsim * b->nbody * 2, 0.0f);
  b->m_dof_armature.assign(nsim * b->nv, 0.0f);
  b->m_dof_damping.assign(nsim * b->nv, 0.0f);
  b->m_dof_frictionloss.assign(nsim * b->nv, 0.0f);
  b->m_dof_invweight0.assign(nsim * b->nv, 0.0f);
  b->m_qpos0.assign(nsim * b->nq, 0.0f);
  b->m_body_gravcomp.assign(nsim * b->nbody, 0.0f);
  b->m_tendon_length0.assign(nsim * b->ntendon, 0.0f);
  b->m_tendon_invweight0.assign(nsim * b->ntendon, 0.0f);

  for (int i = 0; i < nsim; ++i) {
    if (i > 0) mj_copyData(b->datas[i], base, b->datas[0]);
    pull_outputs(b, i);
    copy_d2f(b->m_geom_friction.data() + i * b->ngeom * 3,
             base->geom_friction, b->ngeom * 3);
    copy_d2f(b->m_body_ipos.data() + i * b->nbody * 3, base->body_ipos,
             b->nbody * 3);
    copy_d2f(b->m_body_mass.data() + i * b->nbody, base->body_mass, b->nbody);
    copy_d2f(b->m_body_inertia.data() + i * b->nbody * 3, base->body_inertia,
             b->nbody * 3);
    copy_d2f(b->m_body_iquat.data() + i * b->nbody * 4, base->body_iquat,
             b->nbody * 4);
    copy_d2f(b->m_dof_armature.data() + i * b->nv, base->dof_armature, b->nv);
    copy_d2f(b->m_dof_damping.data() + i * b->nv, base->dof_damping, b->nv);
    copy_d2f(b->m_dof_frictionloss.data() + i * b->nv, base->dof_frictionloss,
             b->nv);
    copy_d2f(b->m_qpos0.data() + i * b->nq, base->qpos0, b->nq);
    copy_d2f(b->m_body_gravcomp.data() + i * b->nbody, base->body_gravcomp,
             b->nbody);
    pull_model_derived(b, base, i);
  }

  return b;
}

extern "C" {

mjAppleBatch* mjApple_createFromMJB(
    const void* mjb,
    int mjb_size,
    int nsim,
    char* error,
    int error_sz) {
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  mj_addBufferVFS(&vfs, "model.mjb", mjb, mjb_size);
  mjModel* base = mj_loadModel("model.mjb", &vfs);
  mj_deleteVFS(&vfs);
  if (!base) {
    if (error && error_sz > 0) {
      std::snprintf(error, static_cast<size_t>(error_sz), "mj_loadModel(model.mjb) failed");
    }
    return nullptr;
  }
  return mjApple_initFromBaseModel(base, nsim);
}

mjAppleBatch* mjApple_createFromXMLVFS(
    const char* xml,
    int n_assets,
    const char** asset_names,
    const void** asset_data,
    const int* asset_sizes,
    int nsim,
    char* error,
    int error_sz) {
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  mj_addBufferVFS(&vfs, "model.xml", xml, static_cast<int>(std::strlen(xml)));
  for (int i = 0; i < n_assets; ++i) {
    mj_addBufferVFS(&vfs, asset_names[i], asset_data[i], asset_sizes[i]);
  }
  mjModel* base = mj_loadXML("model.xml", &vfs, error, error_sz);
  mj_deleteVFS(&vfs);
  if (!base) return nullptr;
  return mjApple_initFromBaseModel(base, nsim);
}

void mjApple_destroy(mjAppleBatch* b) {
  if (!b) return;
  for (int i = 0; i < b->nsim; ++i) {
    if (b->datas[i]) mj_deleteData(b->datas[i]);
  }
  for (mjModel* m : b->worker_models) {
    if (m) mj_deleteModel(m);
  }
  if (b->base_model) mj_deleteModel(b->base_model);
  delete b;
}

void mjApple_setOpt(
    mjAppleBatch* b,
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
    int enableflags) {
  auto apply = [&](mjModel* m) {
    m->opt.timestep = timestep;
    m->opt.integrator = integrator;
    m->opt.cone = cone;
    m->opt.solver = solver;
    m->opt.jacobian = jacobian;
    m->opt.iterations = iterations;
    m->opt.ls_iterations = ls_iterations;
    m->opt.impratio = impratio;
    if (gravity3) {
      m->opt.gravity[0] = gravity3[0];
      m->opt.gravity[1] = gravity3[1];
      m->opt.gravity[2] = gravity3[2];
    }
    m->opt.disableflags = disableflags;
    m->opt.enableflags = enableflags;
  };
  apply(b->base_model);
  for (mjModel* m : b->worker_models) {
    apply(m);
  }
}

void mjApple_setExpandedMask(mjAppleBatch* b, uint64_t mask) {
  b->expanded_mask = mask;
}

void mjApple_step(mjAppleBatch* b, int nstep) {
  parallel_workers(b, [&](mjModel* m, int i) {
    push_model_dr(b, m, i);
    push_inputs(b, i);
    mjData* d = b->datas[i];
    for (int s = 0; s < nstep; ++s) {
      mj_step(m, d);
    }
    pull_outputs(b, i);
  });
}

void mjApple_forward(mjAppleBatch* b) {
  parallel_workers(b, [&](mjModel* m, int i) {
    push_model_dr(b, m, i);
    push_inputs(b, i);
    mj_forward(m, b->datas[i]);
    pull_outputs(b, i);
  });
}

void mjApple_resetData(mjAppleBatch* b, const uint8_t* mask) {
  parallel_workers(b, [&](mjModel* m, int i) {
    if (mask && mask[i] == 0) return;
    mj_resetData(m, b->datas[i]);
    mj_forward(m, b->datas[i]);
    pull_outputs(b, i);
  });
}

void mjApple_recomputeConstants(mjAppleBatch* b, int level) {
  (void)level;
  parallel_workers(b, [&](mjModel* m, int i) {
    push_model_dr(b, m, i);
    mj_setConst(m, b->datas[i]);
    pull_model_derived(b, m, i);
  });
}

void mjApple_rays(
    mjAppleBatch* b,
    int nrays,
    const float* pnt,
    const float* vec,
    const uint8_t* geomgroup6,
    int flg_static,
    const int* bodyexclude,
    float* dist,
    int* geomid,
    float* normal) {
  parallel_workers(b, [&](mjModel* m, int i) {
    const mjData* d = b->datas[i];
    for (int r = 0; r < nrays; ++r) {
      int idx = i * nrays + r;
      mjtNum p[3] = {pnt[idx * 3 + 0], pnt[idx * 3 + 1], pnt[idx * 3 + 2]};
      mjtNum v[3] = {vec[idx * 3 + 0], vec[idx * 3 + 1], vec[idx * 3 + 2]};
      mjtNum nrm[3] = {0, 0, 0};
      int gid = -1;
      int bex = bodyexclude ? bodyexclude[idx] : -1;
      mjtNum res = mj_ray(m, d, p, v, geomgroup6, static_cast<mjtByte>(flg_static),
                          bex, &gid, nrm);
      dist[idx] = static_cast<float>(res);
      geomid[idx] = gid;
      normal[idx * 3 + 0] = static_cast<float>(nrm[0]);
      normal[idx * 3 + 1] = static_cast<float>(nrm[1]);
      normal[idx * 3 + 2] = static_cast<float>(nrm[2]);
    }
  });
}

int mjApple_nsim(const mjAppleBatch* b) { return b->nsim; }
int mjApple_nq(const mjAppleBatch* b) { return b->nq; }
int mjApple_nv(const mjAppleBatch* b) { return b->nv; }
int mjApple_nu(const mjAppleBatch* b) { return b->nu; }
int mjApple_nbody(const mjAppleBatch* b) { return b->nbody; }
int mjApple_ngeom(const mjAppleBatch* b) { return b->ngeom; }
int mjApple_nsite(const mjAppleBatch* b) { return b->nsite; }
int mjApple_nsensordata(const mjAppleBatch* b) { return b->nsensordata; }
int mjApple_ntendon(const mjAppleBatch* b) { return b->ntendon; }
int mjApple_njmax(const mjAppleBatch* b) { return b->njmax; }

float* mjApple_qpos(mjAppleBatch* b) { return b->qpos.data(); }
float* mjApple_qvel(mjAppleBatch* b) { return b->qvel.data(); }
float* mjApple_qacc(mjAppleBatch* b) { return b->qacc.data(); }
float* mjApple_qfrc_bias(mjAppleBatch* b) { return b->qfrc_bias.data(); }
float* mjApple_qfrc_actuator(mjAppleBatch* b) { return b->qfrc_actuator.data(); }
float* mjApple_qfrc_constraint(mjAppleBatch* b) { return b->qfrc_constraint.data(); }
int* mjApple_nefc(mjAppleBatch* b) { return b->nefc.data(); }
int* mjApple_efc_type(mjAppleBatch* b) { return b->efc_type.data(); }
int* mjApple_efc_id(mjAppleBatch* b) { return b->efc_id.data(); }
float* mjApple_efc_force(mjAppleBatch* b) { return b->efc_force.data(); }
float* mjApple_ctrl(mjAppleBatch* b) { return b->ctrl.data(); }
float* mjApple_qfrc_applied(mjAppleBatch* b) { return b->qfrc_applied.data(); }
float* mjApple_xfrc_applied(mjAppleBatch* b) { return b->xfrc_applied.data(); }
float* mjApple_xpos(mjAppleBatch* b) { return b->xpos.data(); }
float* mjApple_xquat(mjAppleBatch* b) { return b->xquat.data(); }
float* mjApple_xmat(mjAppleBatch* b) { return b->xmat.data(); }
float* mjApple_cvel(mjAppleBatch* b) { return b->cvel.data(); }
float* mjApple_geom_xpos(mjAppleBatch* b) { return b->geom_xpos.data(); }
float* mjApple_geom_xmat(mjAppleBatch* b) { return b->geom_xmat.data(); }
float* mjApple_site_xpos(mjAppleBatch* b) { return b->site_xpos.data(); }
float* mjApple_site_xmat(mjAppleBatch* b) { return b->site_xmat.data(); }
float* mjApple_sensordata(mjAppleBatch* b) { return b->sensordata.data(); }
float* mjApple_subtree_angmom(mjAppleBatch* b) { return b->subtree_angmom.data(); }
float* mjApple_subtree_com(mjAppleBatch* b) { return b->subtree_com.data(); }
float* mjApple_xipos(mjAppleBatch* b) { return b->xipos.data(); }
float* mjApple_actuator_force(mjAppleBatch* b) { return b->actuator_force.data(); }
float* mjApple_ten_length(mjAppleBatch* b) { return b->ten_length.data(); }
float* mjApple_ten_velocity(mjAppleBatch* b) { return b->ten_velocity.data(); }
float* mjApple_time(mjAppleBatch* b) { return b->time.data(); }

float* mjApple_model_geom_friction(mjAppleBatch* b) { return b->m_geom_friction.data(); }
float* mjApple_model_body_ipos(mjAppleBatch* b) { return b->m_body_ipos.data(); }
float* mjApple_model_body_mass(mjAppleBatch* b) { return b->m_body_mass.data(); }
float* mjApple_model_body_inertia(mjAppleBatch* b) { return b->m_body_inertia.data(); }
float* mjApple_model_body_iquat(mjAppleBatch* b) { return b->m_body_iquat.data(); }
float* mjApple_model_body_subtreemass(mjAppleBatch* b) { return b->m_body_subtreemass.data(); }
float* mjApple_model_body_invweight0(mjAppleBatch* b) { return b->m_body_invweight0.data(); }
float* mjApple_model_dof_armature(mjAppleBatch* b) { return b->m_dof_armature.data(); }
float* mjApple_model_dof_damping(mjAppleBatch* b) { return b->m_dof_damping.data(); }
float* mjApple_model_dof_frictionloss(mjAppleBatch* b) { return b->m_dof_frictionloss.data(); }
float* mjApple_model_dof_invweight0(mjAppleBatch* b) { return b->m_dof_invweight0.data(); }
float* mjApple_model_qpos0(mjAppleBatch* b) { return b->m_qpos0.data(); }
float* mjApple_model_body_gravcomp(mjAppleBatch* b) { return b->m_body_gravcomp.data(); }
float* mjApple_model_tendon_length0(mjAppleBatch* b) { return b->m_tendon_length0.data(); }
float* mjApple_model_tendon_invweight0(mjAppleBatch* b) { return b->m_tendon_invweight0.data(); }

}  // extern "C"
