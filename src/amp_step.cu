// The AMP location environment: one kernel does a control step of every world (action -> PD targets, the physics substeps,
// clock, task, reward, termination, reset, observation, the new frame of the discriminator's history), a second one the
// discriminator's observation of the transition (and refills the history of the worlds that were reset).
// Levels of detail as src/mimic_step.cu: 0 coarse; 1, 2 without self-collisions; 3 the original's full contact model.
#include "amp_task.h"
#include "mimic_exact.h"
#include <cstdio>

namespace {
constexpr int EXACT_BLOCKS = 512, DISC_THREADS = 128;

template <int LOD>
FN void physics(Trunk& t, Limb& l, const Target& tg, int lane, bool& fell, bool& stop, int& at) {
  if constexpr (LOD == 0) {
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) substep<false, 0, 6, false>(t, l, tg, lane, 1.0f / 120.0f, s == 3, fell, nullptr);
  } else if constexpr (LOD == 1) {
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) substep<true, 0, 8, false>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr);
  } else if constexpr (LOD == 2) {
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) substep<true, 3, 12, false>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr);
  } else {
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
      if (!stop) at = s;
      substep<true, 3, 12, false, true>(t, l, tg, lane, 1.0f / 240.0f, s == 7, fell, nullptr, &stop);
    }
  }
}
template <int LOD>
__global__ void __launch_bounds__(128) k_step(const AmpEnv E, float* __restrict__ eval) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3, lane = threadIdx.x & 31;
  const int wr = min(world, E.n - 1);
  Trunk t; Limb l; Meta m;
  load_state(E.state + size_t(wr) * SD, k, t, l, m);
  const float px = t.pos.x, py = t.pos.y;
  const Target tg = targets(E.action + size_t(wr) * AMP_ACT_ROW, k);
  bool fell = false, stop = false;
  int at = 0;
  physics<LOD>(t, l, tg, lane, fell, stop, at);
  if (LOD == 3 && stop) {  // k_exact goes on from substep `at`
    if (world < E.n) {
      store_state(E.state + size_t(world) * SD, k, t, l, m);
      if (k == 0) {
        E.task[size_t(world) * AMP_TASK + 4] = px;
        E.task[size_t(world) * AMP_TASK + 5] = py;
        E.list[4 + atomicAdd(E.list, 1)] = world | at << 27;
      }
    }
    return;
  }
  finish_amp(E, eval, t, l, m, fell, px, py, world, k, lane);
}

// The worlds that k_step stopped, a block each: the rest of their control step in the full contact model.
__global__ void k_exact(const AmpEnv E, float* __restrict__ eval) {
  __shared__ World w;
  const int tid = threadIdx.x, k = tid & 3;
  const Tri T = triangle(tid);
  #pragma unroll 1
  for (int e = blockIdx.x; e < E.list[0]; e += gridDim.x) {
    const int entry = E.list[4 + e], world = entry & 0x7ffffff;
    Trunk t; Limb l; Meta m;
    load_state(E.state + size_t(world) * SD, k, t, l, m);
    const Target tg = targets(E.action + size_t(world) * AMP_ACT_ROW, k);
    bool fell = false;
    __syncthreads();
    #pragma unroll 1
    for (int s = int(uint32_t(entry) >> 27); s < 8; ++s) substep_exact<20, false>(w, t, l, tg, tid, T, 1.0f / 240.0f, s == 7, fell, nullptr);
    const float* task = E.task + size_t(world) * AMP_TASK;
    if (tid < 32) finish_amp(E, eval, t, l, m, fell, task[4], task[5], tid < 4 ? world : E.n, k, tid);
    __syncthreads();
  }
}
__global__ void k_listed(int* list) { list[1] += list[0]; list[2] += 1; list[3] = max(list[3], list[0]); list[0] = 0; }

// A world a block: the discriminator's observation of the transition from the history (after k_step's new frame); then,
// for a world that was reset, its new history: the motion's frames up to the new instant (row: the state's phase).
__global__ void __launch_bounds__(DISC_THREADS) k_disc_obs(const AmpEnv E, int refill_only) {
  const int w = blockIdx.x, tid = threadIdx.x;
  const int head = __float_as_int(E.task[size_t(w) * AMP_TASK + 3]);
  float* ring = E.hist + size_t(w) * AMP_DISC;
  auto slot = [&](int k) { const int s = head + 1 + k; return s >= AMP_HIST ? s - AMP_HIST : s; };
  if (!refill_only) disc_row(E.disc + size_t(w) * AMP_DISC, [&](int k) { return ring + slot(k) * AMP_FRAME; }, tid, DISC_THREADS);
  if (!E.done[w]) return;
  __syncthreads();
  const int row = __float_as_int(E.state[size_t(w) * SD + 3]);
  for (int e = tid; e < AMP_DISC; e += DISC_THREADS) {
    const int k = e / AMP_FRAME, j = e - k * AMP_FRAME;
    ring[slot(k) * AMP_FRAME + j] = E.tab.frame[size_t(row - (AMP_HIST - 1 - k) * E.tab.sub) * AMP_FRAME + j];
  }
}

// every world to a random instant of the motions; stagger: random ages, so that the time limits do not arrive together
__global__ void k_reset(const AmpEnv E, float* __restrict__ eval, uint32_t seed, int stagger) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3;
  if (world >= E.n) return;
  Trunk t; Limb l; Meta m;
  const uint32_t key = world_key(seed, world, 0x632be5ab);
  const int row = sample_row(E.tab, key);
  load_state(E.tab.state + size_t(row) * SD, k, t, l, m);
  const int age = stagger ? int((uint64_t(mix(key + 77u)) * uint32_t(E.cfg.ep_steps)) >> 32) : 0;
  m = {row, age, 0, int(key >> 4)};
  const Kin K = kinematics(t, l, k);
  float tx, ty, tc;
  new_target(E.cfg, t.pos, age * AMP_DT, key + 0x27d4eb2fu, tx, ty, tc);
  observe_amp(E.obs + size_t(world) * OBS_ROW, nullptr, t, l, K, k, heading(K.Rp.a), tx, ty);
  store_state(E.state + size_t(world) * SD, k, t, l, m);
  float* task = E.task + size_t(world) * AMP_TASK;
  if (k == 0) { task[0] = tx; task[1] = ty; task[2] = tc; task[3] = __int_as_float(AMP_HIST - 1); E.done[world] = 1; }
  if (eval) eval[size_t(world) * 4 + k] = 0.0f;
}
__global__ void k_undone(uint8_t* done, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) done[i] = 0; }

// demonstrations: a block a row, an instant drawn as at a reset, its 10 frames from the tables
__global__ void __launch_bounds__(DISC_THREADS) k_demo(const AmpTables T, float* __restrict__ out, uint32_t seed, const unsigned* __restrict__ ctr) {
  const int r = blockIdx.x;
  const int row = sample_row(T, mix(mix(uint32_t(r) * 0x9e3779b9u ^ seed) + *ctr * 0x85ebca6bu));
  disc_row(out + size_t(r) * AMP_DISC, [&](int k) { return T.frame + size_t(row - (AMP_HIST - 1 - k) * T.sub) * AMP_FRAME; }, threadIdx.x, DISC_THREADS);
}
__global__ void k_count(unsigned* ctr) { *ctr += 1u; }

// (tests) the observations of the states as they are, and the discriminator's of the histories as they are
__global__ void k_observe(const AmpEnv E) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3;
  if (world >= E.n) return;
  Trunk t; Limb l; Meta m;
  load_state(E.state + size_t(world) * SD, k, t, l, m);
  const Kin K = kinematics(t, l, k);
  const float* task = E.task + size_t(world) * AMP_TASK;
  observe_amp(E.obs + size_t(world) * OBS_ROW, nullptr, t, l, K, k, heading(K.Rp.a), task[0], task[1]);
}
// (tests) the frames of the states as they are, pushed into the histories
__global__ void k_push(const AmpEnv E) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, world = i >> 2, k = i & 3;
  if (world >= E.n) return;
  Trunk t; Limb l; Meta m;
  load_state(E.state + size_t(world) * SD, k, t, l, m);
  const Kin K = kinematics(t, l, k);
  float* task = E.task + size_t(world) * AMP_TASK;
  int head = __float_as_int(task[3]);
  head = head >= AMP_HIST - 1 ? 0 : head + 1;
  float o[AMP_OBS_ROW];
  observe_amp(o, E.hist + (size_t(world) * AMP_HIST + head) * AMP_FRAME, t, l, K, k, heading(K.Rp.a), task[0], task[1]);
  __syncwarp(__activemask());
  if (k == 0) task[3] = __int_as_float(head);
}
}  // namespace
extern "C" int amp_push(const AmpEnv* e, void* stream) {
  k_push<<<(e->n * 4 + 127) / 128, 128, 0, cudaStream_t(stream)>>>(*e);
  return cudaGetLastError();
}

extern "C" int amp_step(const AmpEnv* e, int lod, int eval, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  const int blocks = (e->n * 4 + 127) / 128;
  float* ev = eval ? e->eval : nullptr;
  if (lod == 0) k_step<0><<<blocks, 128, 0, st>>>(*e, ev);
  else if (lod == 1) k_step<1><<<blocks, 128, 0, st>>>(*e, ev);
  else if (lod == 2) k_step<2><<<blocks, 128, 0, st>>>(*e, ev);
  else {
    k_step<3><<<blocks, 128, 0, st>>>(*e, ev);
    k_exact<<<EXACT_BLOCKS, TH, 0, st>>>(*e, ev);
    k_listed<<<1, 1, 0, st>>>(e->list);
  }
  k_disc_obs<<<e->n, DISC_THREADS, 0, st>>>(*e, eval);  // (evaluations: only the histories of the resets)
  return cudaGetLastError();
}
extern "C" int amp_reset(const AmpEnv* e, unsigned seed, int stagger, int eval, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  k_reset<<<(e->n * 4 + 127) / 128, 128, 0, st>>>(*e, eval ? e->eval : nullptr, seed, stagger);
  k_disc_obs<<<e->n, DISC_THREADS, 0, st>>>(*e, 1);  // (the histories: done is set)
  k_undone<<<(e->n + 255) / 256, 256, 0, st>>>(e->done, e->n);
  return cudaGetLastError();
}
extern "C" int amp_demo(const AmpEnv* e, float* out, int rows, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  k_demo<<<rows, DISC_THREADS, 0, st>>>(e->tab, out, e->seed ^ 0x5bd1e995u, e->ctr);
  k_count<<<1, 1, 0, st>>>(e->ctr);
  return cudaGetLastError();
}
extern "C" int amp_observe(const AmpEnv* e, void* stream) {
  const cudaStream_t st = cudaStream_t(stream);
  k_observe<<<(e->n * 4 + 127) / 128, 128, 0, st>>>(*e);
  k_disc_obs<<<e->n, DISC_THREADS, 0, st>>>(*e, 0);  // (done is 0 in tests: the histories stay)
  return cudaGetLastError();
}
