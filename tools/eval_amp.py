"""Scores AMP policies in the UNMODIFIED MimicKit (amp_location_humanoid_env.yaml, Newton / MuJoCo-Warp), run in the mimickit env:

    python tools/eval_amp.py runs/amp.npz [more.npz | model.pt ...] [--envs 4096] [--style] [--engine newton]

- MimicKit's own AMPAgent.test_model: the deterministic policy, every env finishing an episode; the task return and length.
- --style: also one deterministic episode of every env with the motion judged by MimicKit's PRETRAINED discriminator
  (data/models/amp_location_humanoid_model.pt, trained 2.2 B samples): its mean reward per step, -log(1 - D) * 2 as in
  training. A policy that reaches the targets with unnatural motion scores low here.
An .npz of train_amp.py becomes a MimicKit checkpoint (smaller networks padded with zero units: the same functions).
"""
import argparse, os, sys, tempfile, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, ".."))
import mmp_abi; MK = mmp_abi.mimickit_dir(); TEMPLATE = os.path.join(MK, "data", "models", "amp_location_humanoid_model.pt")


def to_mimickit(npz, path):
    import torch
    from train_amp import load_npz, OBS, ACT, DISC
    actor, critic, disc, z = load_npz(npz)
    sd = torch.load(TEMPLATE, map_location="cpu"); T = lambda x: torch.tensor(np.ascontiguousarray(x, np.float32))  # noqa: E731

    def pad(net, nin, nout, widths=(1024, 512)):  # a two-layer ReLU MLP inside MimicKit's fc_2layers_1024units
        assert len(net) == 3, "MimicKit's fc_2layers_1024units has two hidden layers"
        (W0, b0), (W1, b1), (W2, b2) = net; h0, h1 = W0.shape[1], W1.shape[1]; assert h0 <= widths[0] and h1 <= widths[1]
        A0, B0, A1, B1, A2 = np.zeros((nin, widths[0])), np.zeros(widths[0]), np.zeros(widths), np.zeros(widths[1]), np.zeros((widths[1], nout))
        A0[:, :h0], B0[:h0], A1[:h0, :h1], B1[:h1], A2[:h1] = W0[:nin], b0, W1, b1, W2[:, :nout]
        return A0, B0, A1, B1, A2, b2[:nout]
    for pre, net, nin, out, nout in (("_actor_layers", actor, OBS, "_action_dist._mean_net", ACT), ("_critic_layers", critic, OBS, "_critic_out", 1), ("_disc_layers", disc, DISC, "_disc_logits", 1)):
        A0, B0, A1, B1, A2, B2 = pad(net, nin, nout)
        for k, v in ((f"{pre}.0.weight", A0.T), (f"{pre}.0.bias", B0), (f"{pre}.2.weight", A1.T), (f"{pre}.2.bias", B1), (f"{out}.weight", A2.T), (f"{out}.bias", B2)):
            assert sd["_model." + k].shape == v.shape, (k, sd["_model." + k].shape, v.shape); sd["_model." + k] = T(v)
    norm = z["norm"]  # mmp_ppo normalizes by std + 0.01, MimicKit by std
    sd["_model._action_dist._logstd_net"] = torch.full((ACT,), float(np.log(float(z["std"]))))
    sd["_obs_norm._mean"], sd["_obs_norm._std"] = T(norm[0][:OBS]), T(norm[2][:OBS] + 0.01)
    sd["_obs_norm._count"] = torch.tensor([int(z["count"])]).to(sd["_obs_norm._count"].dtype)
    sd["_disc_obs_norm._mean"], sd["_disc_obs_norm._std"] = T(z["disc_mean"]), T(z["disc_std"])
    sd["_disc_obs_norm._count"] = torch.tensor([int(z["disc_count"])]).to(sd["_disc_obs_norm._count"].dtype)
    torch.save(sd, path)


def main():
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--envs", type=int, default=4096); p.add_argument("--style", action="store_true")
    p.add_argument("--engine", default="newton"); p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--judges", nargs="*", default=[], help="more discriminators (checkpoints) that score the motion with --style"); a = p.parse_args()
    files = [os.path.abspath(f) for f in a.files]; tmp = tempfile.mkdtemp(); ck = []
    def pt(f):
        if not f.endswith(".npz"): return f
        g = os.path.join(tmp, os.path.basename(f)[:-4] + ".pt"); to_mimickit(f, g); return g
    ck = [pt(f) for f in files]; judge_files = [os.path.abspath(f) for f in a.judges]; judge_ck = [pt(f) for f in judge_files]
    os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
    import torch, warp as wp
    wp.config.quiet = True
    import envs.env_builder as eb, learning.agent_builder as ab, util.mp_util as mp_util
    mp_util.init(0, 1, "cuda:0", 6003); torch.manual_seed(a.seed); np.random.seed(a.seed); N = a.envs
    env = eb.build_env("data/envs/amp_location_humanoid_env.yaml", f"data/engines/{a.engine}_engine.yaml", N, "cuda:0", False)
    agent = ab.build_agent("data/agents/amp_task_humanoid_agent.yaml", env, "cuda:0")
    judge = ab.build_agent("data/agents/amp_task_humanoid_agent.yaml", env, "cuda:0") if a.style else None
    if judge: judge.load(TEMPLATE); judge.eval()
    others = []
    for f, g in zip(judge_files, judge_ck):
        j = ab.build_agent("data/agents/amp_task_humanoid_agent.yaml", env, "cuda:0"); j.load(g); j.eval(); others.append((os.path.basename(f), j))
    for f, g in zip(files, ck):
        agent.load(g); agent.eval(); t = time.time(); i = agent.test_model(N); t = time.time() - t
        line = f"MIMICKIT {os.path.basename(f)}: return {float(i['mean_return']):.2f} episode length {float(i['mean_ep_len']):.2f} episodes {int(i['num_eps'])} ({t:.1f} s)"
        if judge:  # one deterministic episode of every env; the reference discriminator's reward per step while it lasts
            with torch.no_grad():
                obs, info = env.reset(); live = torch.ones(N, dtype=torch.bool, device="cuda"); s_ref = torch.zeros(N, device="cuda"); s_own = torch.zeros(N, device="cuda")
                steps = torch.zeros(N, device="cuda"); ret = torch.zeros(N, device="cuda"); s_oth = [torch.zeros(N, device="cuda") for _ in others]
                for _ in range(600):
                    act, _ = agent._decide_action(obs, info) if False else (agent._a_norm.unnormalize(agent._model.eval_actor(agent._obs_norm.normalize(obs)).mode), None)
                    obs, r, d, info = env.step(act)
                    x = info["disc_obs"]
                    s_ref += torch.where(live, judge._calc_disc_rewards(judge._disc_obs_norm.normalize(x)), 0.0)
                    s_own += torch.where(live, agent._calc_disc_rewards(agent._disc_obs_norm.normalize(x)), 0.0)
                    for (_, j), acc in zip(others, s_oth): acc += torch.where(live, j._calc_disc_rewards(j._disc_obs_norm.normalize(x)), 0.0)
                    ret += torch.where(live, r, 0.0); steps += live.float(); live &= d == 0
                    obs, info = agent._reset_done_envs(d)
                line += f" | one episode each: return {ret.mean():.2f}, length {steps.mean():.1f}; style (pretrained discriminator's reward a step) {(s_ref / steps).mean():.3f}, own {(s_own / steps).mean():.3f}"
                line += "".join(f", {n} {(acc / steps).mean():.3f}" for (n, _), acc in zip(others, s_oth))
        print(line, flush=True)


if __name__ == "__main__":
    main()
