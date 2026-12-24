"""Transitions of the UNMODIFIED MimicKit AMP location env (Newton / MuJoCo-Warp) for the parity tests (tests/test_amp_task.py):
states before and after each control step, actions, observations, discriminator observations, rewards, dones and targets.
Run in the mimickit env:

    python tools/record_amp.py ref/amp_trained.npz [--model data/models/amp_location_humanoid_model.pt | runs/x.npz] [--envs 256] [--steps 90]
"""
import argparse, collections, os, sys
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--model", default="data/models/amp_location_humanoid_model.pt"); p.add_argument("--std", type=float, default=0.05)
p.add_argument("--envs", type=int, default=256); p.add_argument("--steps", type=int, default=90); p.add_argument("--deterministic", action="store_true"); p.add_argument("--seed", type=int, default=7)
a = p.parse_args(); a.out = os.path.abspath(a.out)
if a.model.endswith(".npz"):  # a policy of train_amp.py as a MimicKit checkpoint
    import tempfile; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from tools.eval_amp import to_mimickit
    g = os.path.join(tempfile.mkdtemp(), "model.pt"); to_mimickit(os.path.abspath(a.model), g); a.model = g
else:
    a.model = os.path.abspath(a.model) if a.model and os.path.exists(a.model) else a.model
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir(); os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
import numpy as np, torch, warp as wp
wp.config.quiet = True
import envs.env_builder as eb, learning.agent_builder as ab, util.mp_util as mp_util
mp_util.init(0, 1, "cuda:0", 6001); torch.manual_seed(a.seed); np.random.seed(a.seed)
env = eb.build_env("data/envs/amp_location_humanoid_env.yaml", "data/engines/newton_engine.yaml", a.envs, "cuda:0", False)
agent = ab.build_agent("data/agents/amp_task_humanoid_agent.yaml", env, "cuda:0")
if a.model: agent.load(a.model)
agent.eval(); e = env._engine
def np_(x): return x.detach().cpu().numpy().copy()
def state(): return dict(root_pos=np_(e.get_root_pos(0)), root_rot=np_(e.get_root_rot(0)), root_vel=np_(e.get_root_vel(0)), root_ang_vel=np_(e.get_root_ang_vel(0)), dof_pos=np_(e.get_dof_pos(0)), dof_vel=np_(e.get_dof_vel(0)))
rec = collections.defaultdict(list)
with torch.no_grad():
    obs, info = env.reset()
    for t in range(a.steps):
        mean = agent._model.eval_actor(agent._obs_norm.normalize(obs)).mode
        act = agent._a_norm.unnormalize(mean if a.deterministic else mean + a.std * torch.randn_like(mean))
        for k, v in state().items(): rec["s_" + k].append(v)
        rec["obs"].append(np_(obs)); rec["action"].append(np_(act)); rec["time"].append(np_(env._time_buf))
        rec["tar"].append(np_(env._tar_pos)); rec["tar_change"].append(np_(env._tar_change_times))
        nobs, r, d, ninfo = env.step(act)
        for k, v in state().items(): rec["n_" + k].append(v)
        rec["n_obs"].append(np_(nobs)); rec["reward"].append(np_(r)); rec["done"].append(np_(d)); rec["disc_obs"].append(np_(ninfo["disc_obs"]))
        rec["n_tar"].append(np_(env._tar_pos)); rec["n_tar_change"].append(np_(env._tar_change_times)); rec["n_time"].append(np_(env._time_buf))
        rec["n_body_pos"].append(np_(e.get_body_pos(0))); rec["n_body_rot"].append(np_(e.get_body_rot(0))); rec["gforce"].append(np_(e.get_ground_contact_forces(0)))
        obs, info = agent._reset_done_envs(d)
np.savez_compressed(a.out, **{k: np.stack(v) for k, v in rec.items()}, a_low=env._action_space.low, a_high=env._action_space.high)
dn = np.stack(rec["done"]); print("done rate", (dn != 0).mean(), "fail", (dn == 1).mean(), "mean reward", np.stack(rec["reward"]).mean(), "->", a.out)
