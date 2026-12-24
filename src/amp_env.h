// MimicKit's AMP location task (amp_location_humanoid_env.yaml): buffers and entry points (C ABI).
// The humanoid is DeepMimic's (src/mimic_phys.h); the observation is in the root's heading frame (global_obs False), the
// discriminator sees 10 frames of the motion relative to the newest one, the task is to reach a target on the ground.
#pragma once
#include <cstdint>
#define AMP_OBS 142       // MimicKit's observation: the character's 140 and the target's 2
#define AMP_OBS_ROW 144   // our rows (whole float4s)
#define AMP_ACT 28
#define AMP_ACT_ROW 32    // mmp_ppo's action rows
#define AMP_FRAME 142     // one frame of the discriminator's observation
#define AMP_HIST 10       // its frames (num_disc_obs_steps)
#define AMP_DISC (AMP_FRAME * AMP_HIST)
#define AMP_TASK 8        // a world's task state: target x, y, time of the next target [s], ring head (int), root x, y before the step
struct AmpTables {        // tools/gen_amp_tables.py
  const float *frame, *state;  // (rows, 142), (rows, 88)
  const int *start, *count;    // a clip's first row, its instants
  const float* cdf;            // the clips' cumulative sampling weights
  int clips, sub;              // rows a control step
};
struct AmpTaskCfg {  // TaskLocationEnv's settings
  float tar_speed, change_min, change_max, dist_min, dist_max, dist_threshold, pos_scale, vel_scale, w_pos, w_vel, w_face;
  int ep_steps;  // 20 s at 30 Hz
  int fall;      // 1: a body other than the feet on the ground ends the episode (enable_early_termination)
};
struct AmpEnv {
  float *state, *action, *obs, *reward;
  uint8_t *done, *timeout;
  float* eval;   // (n, 4): the first episode's task return, length, finished, failed
  float* task;   // (n, AMP_TASK)
  float* hist;   // (n, AMP_HIST, AMP_FRAME): the last frames, world axes, a ring
  float* disc;   // (n, AMP_DISC): the transition's discriminator observation (before a reset)
  int* list;     // (n + 4): worlds for the full contact model (lod 3), their number, statistics
  unsigned* ctr; // calls of amp_demo (its draws)
  AmpTables tab;
  AmpTaskCfg cfg;
  int n;
  uint32_t seed;
};
extern "C" {
int amp_step(const AmpEnv* e, int lod, int eval, void* stream);                      // a control step and the disc observation
int amp_reset(const AmpEnv* e, unsigned seed, int stagger, int eval, void* stream);  // every world to a random instant of the motions
int amp_demo(const AmpEnv* e, float* out, int rows, void* stream);                   // rows demonstrations (rows, AMP_DISC)
int amp_observe(const AmpEnv* e, void* stream);                                      // (tests) obs, disc of the states as they are
}
