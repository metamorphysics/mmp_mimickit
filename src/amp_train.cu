// The AMP training loop: rollout (policy, physics + task, the discriminator's rows), demonstrations, returns (with the
// discriminator's reward), the PPO update and the discriminator's update of one iteration as a single CUDA graph.
// The host only launches graphs; the iterations' statistics collect in a device log. No PyTorch.
#include "mmp_ppo.h"
#include "amp_env.h"
#include <cstdio>
#include <vector>

namespace {
constexpr int LOG_ROW = 40, LOG_CAP = 16384;  // PPO stats[16], episode sums[4], AMP stats[16], -
__global__ void k_log(const float* stats, float* ep, const float* amp, float* log, int* n) {
  const int i = threadIdx.x, r = *n % LOG_CAP;
  __syncthreads();
  if (i < 16) log[r * LOG_ROW + i] = stats[i];
  else if (i < 20) { log[r * LOG_ROW + i] = ep[i - 16]; ep[i - 16] = 0.0f; }
  else if (i < 36) log[r * LOG_ROW + i] = amp ? amp[i - 20] : 0.0f;
  __syncthreads();
  if (i == 0) *n = *n + 1;
}
struct Trainer {
  MmpPpoConfig cfg;
  AmpEnv env = {};
  void* ppo = nullptr;
  float* demo = nullptr;
  std::vector<void*> mem;
  std::vector<cudaGraphExec_t> graphs;
  std::vector<cudaGraph_t> templates;
  cudaStream_t st = nullptr;
  float* log = nullptr;
  int* n_log = nullptr;
  template <class T> T* alloc(size_t n) { void* p = nullptr; if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr; cudaMemset(p, 0, n * sizeof(T)); mem.push_back(p); return static_cast<T*>(p); }
  template <class T> T* upload(const T* h, size_t n) { T* p = alloc<T>(n); if (p) cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice); return p; }
  ~Trainer() {
    for (auto g : graphs) cudaGraphExecDestroy(g);
    for (auto g : templates) cudaGraphDestroy(g);
    if (ppo) mmp_ppo_destroy(ppo);
    for (void* p : mem) cudaFree(p);
    if (st) cudaStreamDestroy(st);
  }
};
bool iteration(Trainer* t, int lod, cudaStream_t st) {
  const int T = t->cfg.num_steps_per_env;
  if (!mmp_ppo_begin_iter(t->ppo, st)) return false;
  for (int s = 0; s < T; ++s)
    if (!mmp_ppo_act(t->ppo, s, st) || amp_step(&t->env, lod, 0, st) || !mmp_ppo_process(t->ppo, s, st)) return false;
  return amp_demo(&t->env, t->demo, T * t->env.n, st) == 0 && mmp_ppo_returns(t->ppo, st) && mmp_ppo_update(t->ppo, st);
}
}  // namespace

extern "C" {
// tables: frame (rows, 142), state (rows, 88), the clips' start, count, cumulative weights (tools/gen_amp_tables.py)
void* at_create(const MmpPpoConfig* c, const MmpPpoAmpConfig* amp, const float* frame, const float* state, int rows, const int* start, const int* count,
                const float* cdf, int clips, int sub, const AmpTaskCfg* task, unsigned seed) {
  Trainer* t = new Trainer();
  t->cfg = *c;
  const size_t n = c->num_envs;
  AmpEnv& e = t->env;
  e.n = c->num_envs; e.seed = seed; e.cfg = *task;
  e.state = t->alloc<float>(n * 88); e.action = t->alloc<float>(n * AMP_ACT_ROW); e.obs = t->alloc<float>(n * AMP_OBS_ROW); e.reward = t->alloc<float>(n);
  e.done = t->alloc<uint8_t>(n); e.timeout = t->alloc<uint8_t>(n); e.eval = t->alloc<float>(n * 4); e.task = t->alloc<float>(n * AMP_TASK);
  e.hist = t->alloc<float>(n * AMP_DISC); e.disc = t->alloc<float>(n * AMP_DISC); e.list = t->alloc<int>(n + 4); e.ctr = t->alloc<unsigned>(1);
  e.tab = {t->upload(frame, size_t(rows) * AMP_FRAME), t->upload(state, size_t(rows) * 88), t->upload(start, clips), t->upload(count, clips), t->upload(cdf, clips), clips, sub};
  t->log = t->alloc<float>(size_t(LOG_CAP) * LOG_ROW); t->n_log = t->alloc<int>(1);
  cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking);
  t->ppo = mmp_ppo_create_cfg(c, seed, e.obs, e.reward, e.done, e.timeout, e.action);
  if (!t->ppo || !e.hist || !e.tab.frame || !t->log) { fprintf(stderr, "at_create failed\n"); delete t; return nullptr; }
  MmpPpoAmpConfig a = *amp;
  a.obs_dim = AMP_DISC;
  if (!mmp_ppo_set_amp(t->ppo, &a, e.disc)) { fprintf(stderr, "at_create: mmp_ppo_set_amp failed\n"); delete t; return nullptr; }
  t->demo = static_cast<float*>(mmp_ppo_amp_demo_ptr(t->ppo));
  return t;
}
void at_destroy(void* h) { delete static_cast<Trainer*>(h); }
void* at_ppo(void* h) { return static_cast<Trainer*>(h)->ppo; }
const AmpEnv* at_env(void* h) { return &static_cast<Trainer*>(h)->env; }
int at_reset(void* h, unsigned seed, int stagger, int eval) { Trainer* t = static_cast<Trainer*>(h); return amp_reset(&t->env, seed, stagger, eval, t->st); }
// iterations without a graph: the first one also tunes the GEMMs
int at_eager(void* h, int lod, int n) {
  Trainer* t = static_cast<Trainer*>(h);
  for (int i = 0; i < n; ++i)
    if (!iteration(t, lod, t->st)) return 0;
  return cudaStreamSynchronize(t->st) == cudaSuccess;
}
// captures `iters` iterations (kind 0) or `iters` deterministic evaluation steps (kind 1); (profiling) 2: policy steps,
// 3: env steps, 4: rewards and the discriminator's rows, 5: demonstrations and returns, 6: the update. Returns the graph's index or -1
int at_capture(void* h, int kind, int lod, int iters) {
  Trainer* t = static_cast<Trainer*>(h);
  float *stats = static_cast<float*>(mmp_ppo_stats_ptr(t->ppo)), *ep = static_cast<float*>(mmp_ppo_ep_ptr(t->ppo)), *amp = static_cast<float*>(mmp_ppo_amp_stats_ptr(t->ppo));
  const int T = t->cfg.num_steps_per_env;
  if (cudaStreamBeginCapture(t->st, cudaStreamCaptureModeGlobal) != cudaSuccess) return -1;
  bool ok = true;
  if (kind == 1) mmp_ppo_set_mode(t->ppo, 1, 0);
  for (int i = 0; i < iters && ok; ++i) {
    if (kind == 0) {
      ok = iteration(t, lod, t->st);
      k_log<<<1, 64, 0, t->st>>>(stats, ep, amp, t->log, t->n_log);
    } else if (kind == 1) {
      ok = mmp_ppo_act(t->ppo, 0, t->st) && amp_step(&t->env, lod, 1, t->st) == 0;
    } else if (kind == 2) {
      ok = mmp_ppo_act(t->ppo, i % T, t->st);
    } else if (kind == 3) {
      ok = amp_step(&t->env, lod, 0, t->st) == 0;
    } else if (kind == 4) {
      ok = mmp_ppo_process(t->ppo, i % T, t->st);
    } else if (kind == 5) {
      ok = amp_demo(&t->env, t->demo, T * t->env.n, t->st) == 0 && mmp_ppo_returns(t->ppo, t->st);
    } else {
      ok = mmp_ppo_update(t->ppo, t->st);
    }
  }
  if (kind == 1) mmp_ppo_set_mode(t->ppo, 0, 1);
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ex = nullptr;
  cudaError_t e = cudaStreamEndCapture(t->st, &g);
  if (!ok || e != cudaSuccess) { fprintf(stderr, "at_capture: %s\n", cudaGetErrorString(e)); return -1; }
  e = cudaGraphInstantiate(&ex, g, 0);
  if (e != cudaSuccess) { fprintf(stderr, "at_capture: instantiate: %s\n", cudaGetErrorString(e)); return -1; }
  t->graphs.push_back(ex); t->templates.push_back(g);
  return int(t->graphs.size()) - 1;
}
int at_nodes(void* h, int g) { size_t n = 0; cudaGraphGetNodes(static_cast<Trainer*>(h)->templates[g], nullptr, &n); return int(n); }
int at_run(void* h, int g, int times) {
  Trainer* t = static_cast<Trainer*>(h);
  for (int i = 0; i < times; ++i) { const cudaError_t e = cudaGraphLaunch(t->graphs[g], t->st); if (e) { fprintf(stderr, "at_run: %s\n", cudaGetErrorString(e)); return 0; } }
  return 1;
}
int at_sync(void* h) { const cudaError_t e = cudaStreamSynchronize(static_cast<Trainer*>(h)->st); if (e) fprintf(stderr, "at_sync: %s\n", cudaGetErrorString(e)); return e == cudaSuccess; }
int at_log(void* h, float* out, int max_rows) {  // the rows logged since the last call
  Trainer* t = static_cast<Trainer*>(h);
  int n = 0;
  if (!at_sync(h)) return -1;
  cudaMemcpy(&n, t->n_log, sizeof(int), cudaMemcpyDeviceToHost);
  if (n > max_rows) n = max_rows;
  if (n > LOG_CAP) n = LOG_CAP;
  cudaMemcpy(out, t->log, size_t(n) * LOG_ROW * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemset(t->n_log, 0, sizeof(int));
  return n;
}
int at_listed(void* h, int* out) { Trainer* t = static_cast<Trainer*>(h); return at_sync(h) && cudaMemcpy(out, t->env.list + 1, 12, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemset(t->env.list + 1, 0, 12) == cudaSuccess; }
// the worlds of another trainer with as many envs (states, observations, tasks, histories), and its discriminator's
// normalizer, sample counts and replay buffer: a next stage goes on where it stopped
int at_copy_env(void* dst, void* src) {
  Trainer *d = static_cast<Trainer*>(dst), *s = static_cast<Trainer*>(src);
  if (d->env.n != s->env.n || !at_sync(src) || !at_sync(dst)) return 0;
  const size_t n = d->env.n;
  auto cp = [](void* a, const void* b, size_t bytes) { return cudaMemcpy(a, b, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess; };
  return cp(d->env.state, s->env.state, n * 88 * 4) && cp(d->env.obs, s->env.obs, n * AMP_OBS_ROW * 4) && cp(d->env.task, s->env.task, n * AMP_TASK * 4) &&
         cp(d->env.hist, s->env.hist, n * AMP_DISC * 4) && cp(d->env.ctr, s->env.ctr, 4) && mmp_ppo_amp_copy_data(d->ppo, s->ppo);
}
int at_eval_read(void* h, float* out) { Trainer* t = static_cast<Trainer*>(h); return at_sync(h) && cudaMemcpy(out, t->env.eval, size_t(t->env.n) * 16, cudaMemcpyDeviceToHost) == cudaSuccess; }
int at_read_obs(void* h, float* obs, float* disc) {  // (tests) the current observations and the last transition's disc rows
  Trainer* t = static_cast<Trainer*>(h);
  const size_t n = t->env.n;
  return at_sync(h) && cudaMemcpy(obs, t->env.obs, n * AMP_OBS_ROW * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
         (!disc || cudaMemcpy(disc, t->env.disc, n * AMP_DISC * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
}
}
