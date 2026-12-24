// MimicKit's AMP location task on the 4 lanes of a world (src/amp_env.h), after the physics of src/mimic_phys.h.
// MimicKit's order after the physics (SimEnv._post_physics_step): time, the discriminator's history and a new target when
// its time has come (_update_misc), the observations, the reward (against the new target), the done flags. The agent then
// records the transition and resets the worlds that are done: the motion's state at a random instant, its 10 frames as
// the discriminator's history, a new target.
#pragma once
#include "mimic_task.h"  // (the lanes' joint tables, targets(), mix(), put3/put6, com_vel)
#include "amp_env.h"

namespace {
constexpr float AMP_DT = 1.0f / 30.0f;
constexpr int OBS_ROW = AMP_OBS_ROW;

struct Heading { float c, s; };
FN Heading heading(V3 x) {  // MimicKit's calc_heading: the yaw of the rotated x axis (x: R's first column)
  const float r2 = x.x * x.x + x.y * x.y;
  if (!(r2 > 0.0f)) return {1.0f, 0.0f};
  const float q = rsqrtf(r2);
  return {x.x * q, x.y * q};
}
FN V3 hrot(Heading h, V3 v) { return {fmaf(h.c, v.x, h.s * v.y), fmaf(h.c, v.y, -h.s * v.x), v.z}; }  // by -heading about z
FN M3 hrot(Heading h, const M3& R) { return {hrot(h, R.a), hrot(h, R.b), hrot(h, R.c)}; }
FN float u01(uint32_t x) { return float(x >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
FN uint32_t world_key(uint32_t seed, int world, int episode) { return mix(mix(uint32_t(world) * 0x9e3779b9u ^ seed) + uint32_t(episode) * 0x85ebca6bu); }

// The observation (heading frame: o, AMP_OBS_ROW floats) and the ring's new frame (world axes: f, AMP_FRAME floats, or null),
// each lane its part. o: root height | root rotation | root velocity | angular velocity | joints | dof velocities | key bodies
// - root | target - root (x, y). f: tools/gen_amp_tables.py's frame.
FN void observe_amp(float* __restrict__ o, float* __restrict__ f, const Trunk& t, const Limb& l, const Kin& K, int k, Heading h, float tx, float ty) {
  const bool leg = k < 2;
  float s, c;
  sincosf(l.th, &s, &c);
  const M3 R1 = q2m(l.q1), Rlo = leg ? M3{{c, 0, -s}, {0, 1, 0}, {s, 0, c}} : M3{{c, s, 0}, {-s, c, 0}, {0, 0, 1}};
  const M3 I3 = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const V3 end = (leg ? V3{0, 0, 0} : K.r_t) + K.r1 + K.r2 + (leg ? K.r3 : mul(K.R2, v3(K_RHAND[k])));
  float* J = o + 13;
  float* D = o + 97;
  put6(J + 6 * J_UP[k], R1);
  put6(J + 6 * J_LO[k], Rlo);
  put3(D + D_UP[k], l.w1);
  D[D_LO[k]] = l.thd;
  put3(o + 125 + 3 * KEY[k], hrot(h, end));
  if (k < 3) { put6(J + 6 * J_TIP[k], q2m(l.q3)); put3(D + D_TIP[k], l.w3); }
  if (!leg) put6(J + 6 * (J_LO[k] + 1), I3);  // (the hand is fixed)
  if (f) {
    float* FJ = f + 9;
    float* FD = f + 114;
    put6(FJ + 6 * J_UP[k], R1);
    put6(FJ + 6 * J_LO[k], Rlo);
    put3(FD + D_UP[k], l.w1);
    FD[D_LO[k]] = l.thd;
    put3(f + 93 + 3 * KEY[k], end);
    if (k < 3) { put6(FJ + 6 * J_TIP[k], q2m(l.q3)); put3(FD + D_TIP[k], l.w3); }
    if (!leg) put6(FJ + 6 * (J_LO[k] + 1), I3);
  }
  if (k == 0) {
    o[0] = t.pos.z;
    put6(o + 1, hrot(h, K.Rp));
    const V3 d = hrot(h, V3{tx - t.pos.x, ty - t.pos.y, 0.0f});
    o[140] = d.x;
    o[141] = d.y;
    if (f) { put3(f, t.pos); put6(f + 3, K.Rp); }
  }
  if (k == 1) {
    const V3 wp = mul(K.Rp, t.w), v = com_vel(t, K, wp);
    put3(o + 7, hrot(h, v));
    put3(o + 10, hrot(h, wp));
    if (f) { put3(f + 108, v); put3(f + 111, wp); }
  }
  if (k == 2) {
    const V3 head = K.r_t + K.r3;
    put3(o + 125, hrot(h, head));
    if (f) put3(f + 93, head);
  }
  if (k == 3) {
    put6(J, q2m(t.qa));
    put3(D, t.wa);
    if (f) { put6(f + 9, q2m(t.qa)); put3(f + 114, t.wa); }
  }
}

// TaskLocationEnv's compute_location_reward; p: the root's (x, y) before the step
FN float location_reward(const AmpTaskCfg& c, V3 pos, float px, float py, float tx, float ty, Heading h) {
  const float dx = tx - pos.x, dy = ty - pos.y, err = dx * dx + dy * dy;
  const float pos_r = expf(-c.pos_scale * err);
  const float inv = 1.0f / fmaxf(sqrtf(err), 1.0e-12f), ux = dx * inv, uy = dy * inv;
  const float speed = (ux * (pos.x - px) + uy * (pos.y - py)) * (1.0f / AMP_DT);
  const float verr = fmaxf(c.tar_speed - speed, 0.0f);
  float vel_r = speed <= 0.0f ? 0.0f : expf(-c.vel_scale * verr * verr);
  float face_r = fmaxf(ux * h.c + uy * h.s, 0.0f);
  if (err < c.dist_threshold) { face_r = 1.0f; vel_r = 1.0f; }
  return c.w_pos * pos_r + c.w_vel * vel_r + c.w_face * face_r;
}
// _reset_tar and the time of the next one (key: the draws)
FN void new_target(const AmpTaskCfg& c, V3 pos, float time, uint32_t key, float& tx, float& ty, float& tc) {
  const float d = c.dist_min + (c.dist_max - c.dist_min) * u01(mix(key ^ 0x1b873593u)), th = 6.28318531f * u01(mix(key ^ 0xcc9e2d51u));
  float s, co;
  sincosf(th, &s, &co);
  tx = pos.x + d * co;
  ty = pos.y + d * s;
  tc = time + c.change_min + (c.change_max - c.change_min) * u01(mix(key ^ 0xe6546b64u));
}
// a random instant of the motions: a clip by MimicKit's weights, a time in it; its row in the tables
FN int sample_row(const AmpTables& T, uint32_t key) {
  const float u = u01(key);
  int c = 0;
  while (c < T.clips - 1 && T.cdf[c] <= u) ++c;
  const int j = int((uint64_t(mix(key + 0x6a09e667u)) * uint32_t(T.count[c])) >> 32);
  return T.start[c] + (AMP_HIST - 1) * T.sub + j;
}

// After the physics, on the four lanes of a world (all 32 lanes of the warp call it): the transition, then the reset of a
// world that is done. p: the root's (x, y) before the step.
FN void finish_amp(const AmpEnv& E, float* eval, Trunk& t, Limb& l, Meta& m, const bool fell, float px, float py, const int world, const int k, const int lane) {
  const int g = lane & 28, wr = min(world, E.n - 1);
  ++m.step;
  const float time = float(m.step) * AMP_DT;
  Kin K = kinematics(t, l, k);
  Heading h = heading(K.Rp.a);
  float* task = E.task + size_t(wr) * AMP_TASK;
  float tx = task[0], ty = task[1], tc = task[2];
  int head = __float_as_int(task[3]);
  head = head >= AMP_HIST - 1 ? 0 : head + 1;
  const uint32_t key = world_key(E.seed, wr, m.episode);
  if (time >= tc) new_target(E.cfg, t.pos, time, key + uint32_t(m.step) * 0xc2b2ae35u, tx, ty, tc);  // (every lane alike)
  const bool fail = E.cfg.fall && (__ballot_sync(0xffffffffu, fell) >> g & 15u) != 0, over = m.step >= E.cfg.ep_steps;
  __syncwarp();  // (the lanes have read the task before lane 0 writes it)
  if (world >= E.n) return;
  observe_amp(E.obs + size_t(world) * OBS_ROW, E.hist + (size_t(world) * AMP_HIST + head) * AMP_FRAME, t, l, K, k, h, tx, ty);
  if (k == 0) {
    float r = location_reward(E.cfg, t.pos, px, py, tx, ty, h);
    if (!isfinite(r)) r = 0.0f;
    E.reward[world] = r;
    E.done[world] = fail || over;
    E.timeout[world] = over && !fail;
    if (eval) {
      float* v = eval + size_t(world) * 4;
      if (v[2] == 0.0f) { v[0] += r; v[1] += 1.0f; v[2] = fail || over; v[3] = fail; }
    }
    task[3] = __int_as_float(head);
  }
  if (fail || over) {  // reference state initialization at a random instant; amp_step's k_disc_obs refills the history
    const int ep = m.episode + 1;
    const uint32_t kr = world_key(E.seed, world, ep);
    const int row = sample_row(E.tab, kr);
    load_state(E.tab.state + size_t(row) * SD, k, t, l, m);
    m = {row, 0, 0, ep};
    K = kinematics(t, l, k);
    h = heading(K.Rp.a);
    new_target(E.cfg, t.pos, 0.0f, kr + 0x27d4eb2fu, tx, ty, tc);
    observe_amp(E.obs + size_t(world) * OBS_ROW, nullptr, t, l, K, k, h, tx, ty);
  }
  if (k == 0) { task[0] = tx; task[1] = ty; task[2] = tc; }
  store_state(E.state + size_t(world) * SD, k, t, l, m);
}

// One row of the discriminator's observation (AMP_DISC floats) from 10 frames in world axes (frame(0) the oldest),
// compute_disc_obs: positions and vectors relative to the newest frame's root and heading, the root's height absolute.
template <class F>
FN void disc_row(float* __restrict__ out, F frame, int tid, int nthreads) {
  const float* nw = frame(AMP_HIST - 1);
  const float px = nw[0], py = nw[1];
  const Heading h = heading(V3{nw[3], nw[4], nw[5]});
  for (int e = tid; e < AMP_DISC; e += nthreads) {
    const int k = e / AMP_FRAME, j = e - k * AMP_FRAME;
    const float* fk = frame(k);
    float v = fk[j];
    if (j < 9 || (j >= 93 && j < 114)) {  // (vectors: root position, tan, norm, key bodies, velocity, angular velocity)
      const int b = j < 9 ? j - j % 3 : 93 + (j - 93) / 3 * 3, q = j - b;
      if (q < 2) {
        float x = fk[b], y = fk[b + 1];
        if (b == 0) { x -= px; y -= py; }
        v = q == 0 ? fmaf(h.c, x, h.s * y) : fmaf(h.c, y, -h.s * x);
      }
    }
    out[e] = v;
  }
}
}  // namespace
