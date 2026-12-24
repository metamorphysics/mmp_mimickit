"""Scores DeepMimic spin-kick policies in the UNMODIFIED MimicKit (deepmimic_humanoid_env.yaml, Newton / MuJoCo-Warp) with its
own test_model: the deterministic policy, every env finishing an episode. Run in MimicKit's Python environment:

    python tools/eval_deepmimic.py runs/deepmimic.npz [more.npz | model.pt ...] [--envs 4096]

An .npz of train_deepmimic.py becomes a MimicKit checkpoint (smaller networks padded with zero units: the same functions).
"""
import argparse, os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mmp_abi

MK = mmp_abi.mimickit_dir(); TEMPLATE = os.path.join(MK, "data", "models", "deepmimic_humanoid_spinkick_model.pt")


def to_mimickit(npz, path, widths=(1024, 512)):
    """Writes a checkpoint that MimicKit's PPO agent loads. mmp_ppo normalizes by std + 0.01, MimicKit by std."""
    import torch
    from train_deepmimic import load_npz, OBS, ACT
    actor, critic, z = load_npz(npz)
    sd = torch.load(TEMPLATE, map_location="cpu"); T = lambda x: torch.tensor(np.ascontiguousarray(x, np.float32))  # noqa: E731

    def pad(net, nout):  # a two-layer ReLU MLP inside MimicKit's fc_2layers_1024units
        assert len(net) == 3, "MimicKit's fc_2layers_1024units has two hidden layers"
        (W0, b0), (W1, b1), (W2, b2) = net; h0, h1 = W0.shape[1], W1.shape[1]; assert h0 <= widths[0] and h1 <= widths[1]
        A0, B0, A1, B1, A2 = np.zeros((OBS, widths[0])), np.zeros(widths[0]), np.zeros(widths), np.zeros(widths[1]), np.zeros((widths[1], nout))
        A0[:, :h0], B0[:h0], A1[:h0, :h1], B1[:h1], A2[:h1] = W0, b0, W1, b1, W2[:, :nout]
        return A0, B0, A1, B1, A2, b2[:nout]
    for pre, net, out, n in (("_actor_layers", actor, "_action_dist._mean_net", ACT), ("_critic_layers", critic, "_critic_out", 1)):
        A0, B0, A1, B1, A2, B2 = pad(net, n)
        for k, v in ((f"{pre}.0.weight", A0.T), (f"{pre}.0.bias", B0), (f"{pre}.2.weight", A1.T), (f"{pre}.2.bias", B1), (f"{out}.weight", A2.T), (f"{out}.bias", B2)):
            assert sd["_model." + k].shape == v.shape; sd["_model." + k] = T(v)
    norm = z["norm"]
    sd["_model._action_dist._logstd_net"] = torch.full((ACT,), float(np.log(float(z["std"]))))
    sd["_obs_norm._mean"], sd["_obs_norm._std"] = T(norm[0]), T(norm[2] + 0.01)
    sd["_obs_norm._count"] = torch.tensor([int(z["count"])]).to(sd["_obs_norm._count"].dtype)
    torch.save(sd, path)


def main():
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--envs", type=int, default=4096); p.add_argument("--seed", type=int, default=1234); a = p.parse_args()
    files = [os.path.abspath(f) for f in a.files]; tmp = tempfile.mkdtemp(); ck = []
    for f in files:
        if f.endswith(".npz"): g = os.path.join(tmp, os.path.basename(f)[:-4] + ".pt"); to_mimickit(f, g); ck.append(g)
        else: ck.append(f)
    mmp_abi.use_mimickit()
    import torch, warp as wp
    wp.config.quiet = True
    import envs.env_builder as eb, learning.agent_builder as ab, util.mp_util as mp_util
    mp_util.init(0, 1, "cuda:0", 6010); torch.manual_seed(a.seed); np.random.seed(a.seed)
    env = eb.build_env("data/envs/deepmimic_humanoid_env.yaml", "data/engines/newton_engine.yaml", a.envs, "cuda:0", False)
    agent = ab.build_agent("data/agents/deepmimic_humanoid_ppo_agent.yaml", env, "cuda:0")
    for f, g in zip(files, ck):
        agent.load(g); t = time.time(); i = agent.test_model(a.envs); t = time.time() - t
        print(f"MIMICKIT {os.path.basename(f)}: return {float(i['mean_return']):.2f} episode length {float(i['mean_ep_len']):.2f} episodes {int(i['num_eps'])} ({t:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
