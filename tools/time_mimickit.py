"""The UNMODIFIED MimicKit's training iteration (Newton / MuJoCo-Warp, 4,096 envs x 32 steps), split into rollout (policy,
simulation, task) and learning (returns, normalizers, PPO and, for AMP, the discriminator), on a trained policy's states.
Run in MimicKit's Python environment:

    python tools/time_mimickit.py deepmimic | amp [--model checkpoint.pt] [--split]

--split also times the policy and the simulation inside the rollout (it waits for the GPU around each call: the rollout gets
a little slower). Default checkpoints: MimicKit's own data/models.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mmp_abi

p = argparse.ArgumentParser(); p.add_argument("task", choices=("deepmimic", "amp")); p.add_argument("--model"); p.add_argument("--split", action="store_true"); a = p.parse_args()
model = os.path.abspath(a.model) if a.model else None
mmp_abi.use_mimickit()
import numpy as np, torch, warp as wp
wp.config.quiet = True
import envs.env_builder as eb, learning.agent_builder as ab, util.mp_util as mp_util
mp_util.init(0, 1, "cuda:0", 6011); torch.manual_seed(1234); np.random.seed(1234)
ENV, AG, MODEL = {"deepmimic": ("data/envs/deepmimic_humanoid_env.yaml", "data/agents/deepmimic_humanoid_ppo_agent.yaml", "data/models/deepmimic_humanoid_spinkick_model.pt"),
                  "amp": ("data/envs/amp_location_humanoid_env.yaml", "data/agents/amp_task_humanoid_agent.yaml", "data/models/amp_location_humanoid_model.pt")}[a.task]
env = eb.build_env(ENV, "data/engines/newton_engine.yaml", 4096, "cuda:0", False); agent = ab.build_agent(AG, env, "cuda:0")
agent.load(model or MODEL); agent._curr_obs, agent._curr_info = agent._reset_envs(); agent._init_train(); T = [0.0]; roll = agent._rollout_train


def timed(n): torch.cuda.synchronize(); t = time.perf_counter(); roll(n); torch.cuda.synchronize(); T[0] = time.perf_counter() - t


agent._rollout_train = timed; R = []; P = {"policy": 0.0, "physics": 0.0}


def part(name, f):
    def g(*x, **k): torch.cuda.synchronize(); t = time.perf_counter(); r = f(*x, **k); torch.cuda.synchronize(); P[name] += time.perf_counter() - t; return r
    return g


if a.split: agent._decide_action = part("policy", agent._decide_action); env._engine.step = part("physics", env._engine.step)
for i in range(40):
    if i == 10: P.update(policy=0.0, physics=0.0)
    t = time.perf_counter(); agent._train_iter(); torch.cuda.synchronize(); R.append((T[0], time.perf_counter() - t)); agent._sample_count = agent._update_sample_count(); agent._iter += 1
R = np.array(R[10:]); print(f"MIMICKIT {a.task} iteration {R[:, 1].mean() * 1e3:.1f} ms: rollout {R[:, 0].mean() * 1e3:.1f} ms, learning {(R[:, 1] - R[:, 0]).mean() * 1e3:.1f} ms ({len(R)} iterations)")
if a.split: x, y = (P[k] / len(R) * 1e3 for k in ("policy", "physics")); print(f"SPLIT of the rollout: physics {y:.1f} ms, policy {x:.1f} ms, task, resets and recording {R[:, 0].mean() * 1e3 - x - y:.1f} ms")
