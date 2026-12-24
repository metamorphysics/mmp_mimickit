# mmp_mimickit: MimicKit's humanoid, trained 25–30x faster

An example of how to accelerate reinforcement learning from an existing repository: here
[MimicKit](https://github.com/xbpeng/MimicKit)'s DeepMimic spin kick (PPO) and its AMP location task (PPO with an adversarial
motion prior). The original repository stays the definition of the task and the judge of the result. Its physics, task,
policy, PPO and AMP discriminator are ported to CUDA kernels that run one whole training iteration as one CUDA graph; the
trained policy goes back as a checkpoint of the original and is scored by the original's own evaluation.

## Results
One RTX 5090, 2,000 iterations of 131,072 samples (MimicKit's 4,096 worlds x 32 steps; here 16,384 x 8). Returns: MimicKit's own
`test_model` in its unmodified Newton (MuJoCo-Warp) environment, 4,096 episodes. The original's times are its training
iterations measured on the same GPU (`tools/time_mimickit.py`: 352 ms for DeepMimic, 969.5 ms for AMP).

| Task | MimicKit (Newton + PyTorch) | This repository | Faster | Return in MimicKit: original → here |
| --- | ---: | ---: | ---: | ---: |
| DeepMimic spin kick (PPO) | 704 s | 25.5 s | 28x | 265.9 → 268.1 (no falls) |
| AMP location (PPO + discriminator) | 1,939 s | 69 s | 28x | 255.0 → 429–443 |
| AMP location, MimicKit's whole schedule (17,100 iterations) | 4.6 h | 11 min | 25x | 426.6 (after 8,000 iterations, 4.3 h) → 468.7 |

AMP step by step, each a complete run of 2,000 iterations scored by MimicKit (style: the reward MimicKit's pretrained
discriminator gives the motion, per step; higher is more like the motion data):

| Step | Training | Faster | Return | Style |
| --- | ---: | ---: | ---: | ---: |
| MimicKit, Newton and PyTorch | 1,939 s | | 255.0 | 2.39 |
| Port: one CUDA graph, MimicKit's networks, contacts and discriminator schedule (`--preset port`) | 346 s | 5.6x | 459.1 | 1.62 |
| + physics curriculum: no self-collisions or joint limits for the first 85 % | 283 s | 6.9x | 444.7 | 1.53 |
| + one discriminator epoch, its learning rate 1e-3 | 154 s | 12.6x | 434.0 | 1.96 |
| + growing networks: [256, 128] for 85 %, then [1024, 512] (the default) | 69 s | 28x | 434.5 (3 seeds) | 1.49 |
| the same for 17,100 iterations | 661 s | 25x | 468.7 | 2.55 |

## Quick start
Needs an NVIDIA GPU, the CUDA toolkit (12 or later), CMake 3.24+, Python with numpy, and for the tables and the evaluation
MimicKit with its data and its Python environment (Newton / MuJoCo-Warp, PyTorch).

    git clone --recurse-submodules https://github.com/metamorphysics/mmp_mimickit
    cd mmp_mimickit
    cmake -B build && cmake --build build --config Release -j

    # once, in MimicKit's environment (MimicKit next to this folder, or MIMICKIT_DIR=/path/to/MimicKit):
    python tools/gen_spinkick_tables.py     # the spin kick's reference motion  -> assets/spinkick_tables.npz
    python tools/gen_amp_tables.py          # the 56 locomotion clips of AMP     -> assets/amp_locomotion_tables.npz

    # training: numpy and ctypes only, no PyTorch
    python train_deepmimic.py               # 2,000 iterations -> runs/deepmimic.npz
    python train_amp.py                     # 2,000 iterations -> runs/amp.npz   (--iters 17100: MimicKit's whole schedule)

    # the original's verdict, in MimicKit's environment
    python tools/eval_deepmimic.py runs/deepmimic.npz
    python tools/eval_amp.py runs/amp.npz --style
    python tools/time_mimickit.py amp       # the original's training iteration on this GPU, for the comparison

## The workflow, for another repository
1. **Audit the original.** Read its live code, not its documentation: the physics settings, the order of observation, reward,
   termination and reset within a step, the observation's frames, the PPO and discriminator settings. Here: MimicKit's
   `_post_physics_step` order, heading-frame observations for AMP, a 10-frame discriminator history relative to its newest
   frame, a gradient penalty on agent and demonstration rows.
2. **Port the environment to CUDA**, one kernel a control step (`src/`), and test it against transitions recorded from the
   unmodified original (`tools/record_amp.py`, `tests/test_amp_task.py`): observations to 2e-5, rewards to 3e-8 in the median,
   episode ends identical.
3. **Train with mmp_ppo** (`third_party/bullet4/extras/mmp_ppo`, C/C++ API): rollout, returns and the update of an iteration
   are kernels on caller-given device buffers, so the whole iteration is captured as one CUDA graph (`src/*_train.cu`). The
   AMP discriminator is part of mmp_ppo; its gradients are tested against PyTorch autograd (`tests/test_amp_disc.py`).
4. **Let the original judge.** Export the policy as the original's checkpoint and use its own test (`tools/eval_*.py`). Time
   the original's iteration on the same GPU (`tools/time_mimickit.py`).
5. **Then make it fast, one lever at a time, each a complete run scored by the original:** many worlds with short rollouts (the
   same samples), BF16 GEMMs with fused epilogues, minibatches written in place during the rollout, a physics curriculum
   (self-collisions only for the last 15 %), a network curriculum ([256, 128] growing to the original's [1024, 512]) and,
   for AMP, fewer discriminator updates. The physics kernel is specialized for this humanoid (one GPU thread a limb).

## Where things are
| | |
|---|---|
| `train_deepmimic.py`, `train_amp.py` | the trainers (numpy, ctypes): recipes, curricula, saving |
| `src/mimic_phys.h`, `src/mimic_exact.h`, `src/mimic_state.h`, `src/model_tables.h` | the humanoid's physics: MuJoCo's equations (as MimicKit's Newton engine), 4 GPU threads a world |
| `src/mimic_*`, `src/reward.h` | the DeepMimic task and its trainer |
| `src/amp_*` | the AMP location task (observations, target, demonstrations, discriminator history) and its trainer |
| `third_party/bullet4/extras/mmp_ppo` | PPO and the AMP discriminator (submodule) |
| `tools/` | tables from MimicKit's data, evaluation and timing in MimicKit, recordings for the tests, foot slip |
| `tools/dump_mj_model.py`, `tools/gen_tables.py`, `assets/humanoid_newton.mjb` | the humanoid as MimicKit's Newton engine compiles it, and its constants for the physics kernel (`src/model_tables.h`) |
| `tools/video/` | path-traced videos (optional: needs `mujoco` and Metamorphysics' TDS path tracer) |
| `tests/` | parity with MimicKit (AMP task) and the discriminator against PyTorch autograd |

## Platforms
- **Linux with an NVIDIA GPU:** tested (CUDA 13.4, RTX 5090).
- **Windows with an NVIDIA GPU:** CMake and the Python side are written for it (`.dll`, `nvcuda.dll`), but it is not tested
  yet, and mmp_ppo's optional multi-GPU loader (`dlopen`) needs a Windows path first.
- **macOS:** not supported. The speed comes from CUDA, which macOS does not have.

## Read this before quoting the numbers
- **The original ran on Newton, not Isaac Gym** (not installed here). MimicKit's pretrained AMP model, trained in Isaac Gym,
  scores only 29.6 in Newton; `--style` uses it only as a judge of the motion.
- **The PPO recipe differs** (Adam with a decaying learning rate, more worlds with shorter rollouts). The samples are equal, the
  updates are not; our runs learn far more per sample.
- **Style is a judgement:** the reward MimicKit's pretrained discriminator gives the motion. The original's score moves with
  its progress on the task (1.56 at iteration 1,400, 2.39 at 2,000, 1.56 at 3,600, 2.18 at 8,000).
- **Foot slip:** our AMP policies slide their feet a little more than the original's (median 0.22 against 0.18 m/s on the
  ground, motion data 0.09). The same policy slides as much in MimicKit: it is the policy, not the physics.
- **One robot, two tasks.** Other clips and characters need their own port and runs.

## License
Apache-2.0. MimicKit (Apache-2.0) supplies the task definitions and the motion data, from which the tables are generated
locally; CUTLASS is BSD-3-Clause.
