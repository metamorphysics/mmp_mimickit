"""Column statistics of MimicKit's own demonstrations (AMPEnv.fetch_disc_obs_demo) for tests/test_amp_task.py (mimickit env).
    python tools/record_amp_demo.py ref/amp_demo_stats.npz [--n 262144]"""
import argparse, os, sys
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--n", type=int, default=262144); a = p.parse_args(); a.out = os.path.abspath(a.out)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir(); os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
import numpy as np, torch, warp as wp
wp.config.quiet = True
import envs.env_builder as eb, util.mp_util as mp_util
mp_util.init(0, 1, "cuda:0", 6002); torch.manual_seed(3)
env = eb.build_env("data/envs/amp_location_humanoid_env.yaml", "data/engines/newton_engine.yaml", 16, "cuda:0", False)
x = torch.cat([env.fetch_disc_obs_demo(16384) for _ in range(a.n // 16384)]).double()
np.savez(a.out, mean=x.mean(0).cpu().numpy(), std=x.std(0).cpu().numpy(), n=np.array(x.shape[0])); print("->", a.out, x.shape)
