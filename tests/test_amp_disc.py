"""mmp_ppo's AMP discriminator (bullet4/extras/mmp_ppo, mmp_ppo_amp.cuh) against MimicKit's loss in PyTorch autograd:
  - the rollout's discriminator reward (returns): -log(max(1 - sigmoid(D(x)), 1e-4)) * reward_scale * disc_weight
  - one training step's gradient (BCE + gradient penalty on agent and demonstration rows + logit regularization), read off
    one SGD step with learning rate 1 (first step: no momentum yet), against torch.autograd.grad(create_graph=True)
BF16 activations and weights: the agreement is to about a percent.    python tests/test_amp_disc.py"""
import ctypes as C, os, sys, numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, ".."); sys.path.insert(0, root)
import mmp_abi as M

lib = M.lib()


class Dev:  # a raw device pointer as a torch tensor (zero copy)
    def __init__(self, p, shape): self.__cuda_array_interface__ = dict(shape=shape, typestr="<f4", data=(p, False), version=3)


def bf(x): return x.to(torch.bfloat16).float()


def run(hidden, D=1420, N=64, T=8, gp_agent=1, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    O, A = 16, 4
    obs, rew, done, tout, act = torch.randn(N, O, device="cuda", generator=g), torch.zeros(N, device="cuda"), torch.zeros(N, dtype=torch.uint8, device="cuda"), \
        torch.zeros(N, dtype=torch.uint8, device="cuda"), torch.zeros(N, 12, device="cuda")
    cfg = M.Cfg(N, T, O, 0, A, 2, M.H7(32, 32), 2, M.H7(32, 32), 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0.2, 0.99, 0.95, 1.0, 0.0, 1e-4, 1.0, 0.01, 0.05, 0.05, 10.0, 1e-5, 1e-2)
    h = lib.mmp_ppo_create_cfg(C.byref(cfg), 1, obs.data_ptr(), rew.data_ptr(), done.data_ptr(), tout.data_ptr(), act.data_ptr()); assert h
    a = lib.mmp_ppo_amp_default(); a.obs_dim = D; a.num_hidden = len(hidden); a.hidden = M.H7(*hidden); a.minibatches = 1; a.epochs = 1; a.optimizer = 1
    a.learning_rate = 1.0; a.weight_decay = 0.0; a.gp_agent = gp_agent; a.replay_size = 0
    disc = torch.zeros(N, D, device="cuda"); assert lib.mmp_ppo_set_amp(h, C.byref(a), disc.data_ptr())
    # the discriminator's parameters (padded input rows zero)
    n = lib.mmp_ppo_amp_num_params(h); off = (C.c_longlong * 32)(); L = lib.mmp_ppo_amp_layout(h, off); DP = (D + 7) // 8 * 8
    sizes = [DP] + list(hidden) + [1]; lay = M.Layout(off[:L], [sizes]); r = np.random.default_rng(seed); net = []
    for i in range(len(sizes) - 1):
        W = (r.uniform(-1, 1, (sizes[i], sizes[i + 1])) / np.sqrt(sizes[i]) * (np.sqrt(sizes[i]) if i == len(sizes) - 2 else 1)).astype(np.float32)
        if i == 0: W[D:] = 0
        net.append((W, r.uniform(-0.1, 0.1, sizes[i + 1]).astype(np.float32)))
    p0 = lay.flat([net], n); assert lib.mmp_ppo_amp_set_params(h, M.ptr(p0))
    # a rollout: random discriminator rows; demonstrations offset
    rows = []
    assert lib.mmp_ppo_begin_iter(h, None)
    for t in range(T):
        assert lib.mmp_ppo_act(h, t, None)
        x = 2.0 * torch.randn(N, D, device="cuda", generator=g); disc.copy_(x); rows.append(x.clone())
        assert lib.mmp_ppo_process(h, t, None)
    demo = torch.as_tensor(Dev(lib.mmp_ppo_amp_demo_ptr(h), (T * N, D)), device="cuda")
    dx = 1.5 * torch.randn(T * N, D, device="cuda", generator=g) + 0.5; demo.copy_(dx)
    assert lib.mmp_ppo_returns(h, None) and lib.mmp_ppo_update(h, None); torch.cuda.synchronize()
    stats = torch.as_tensor(Dev(lib.mmp_ppo_amp_stats_ptr(h), (16,)), device="cuda").clone()
    buf = np.zeros(T * N, np.float32); assert lib.mmp_ppo_read_buf(h, 5, buf.ctypes.data) > 0
    p1 = np.zeros(n, np.float32); assert lib.mmp_ppo_amp_get_params(h, M.ptr(p1)); lib.mmp_ppo_destroy(h)
    # ---- the reference: MimicKit's AMPAgent._compute_disc_loss and _calc_disc_rewards (normalizer: mean 0, std 1 at first)
    Ws = [(torch.tensor(W, device="cuda"), torch.tensor(b, device="cuda")) for W, b in net]
    pad = lambda x: torch.nn.functional.pad(bf(x.clamp(-10, 10)), (0, DP - D))
    def D_(x, params):
        for W, b in params[:-1]: x = torch.relu(x @ bf(W) + b)
        return (x @ params[-1][0] + params[-1][1]).squeeze(-1)
    xa = pad(torch.cat(rows))
    with torch.no_grad(): rd = -torch.log(torch.clamp(1 - torch.sigmoid(D_(xa, Ws)), min=1e-4)) * 2.0
    er = np.abs(buf - 0.5 * rd.cpu().numpy())
    params = [(W.clone().requires_grad_(), b.clone().requires_grad_()) for W, b in Ws]
    xag = torch.cat([xa, torch.zeros(T * N, DP, device="cuda")]).requires_grad_(); xd = pad(dx).requires_grad_()
    ya, yd = D_(xag, params), D_(xd, params)
    bce = torch.nn.BCEWithLogitsLoss()
    loss = 0.5 * (bce(ya, torch.zeros_like(ya)) + bce(yd, torch.ones_like(yd)))
    ga = torch.autograd.grad(ya, xag, torch.ones_like(ya), create_graph=True)[0].square().sum(-1)
    gd = torch.autograd.grad(yd, xd, torch.ones_like(yd), create_graph=True)[0].square().sum(-1)
    gp = 0.5 * (gd.mean() + (ga.mean() if gp_agent else 0.0))
    loss = loss + 5.0 * gp + 0.01 * params[-1][0].square().sum()
    grads = torch.autograd.grad(loss, [t for wb in params for t in wb])
    ours = M.Layout(off[:L], [sizes]).split(p0 - p1)[0]; ok = er.max() < 0.02 * max(1.0, float(rd.abs().max()))
    print(f"hidden {hidden}, gp_agent {gp_agent}: reward max error {er.max():.2e} (rewards up to {rd.max():.2f}); grad penalty {stats[1]:.4f} (torch {gp.item():.4f}),"
          f" agent acc {stats[2]:.3f} demo acc {stats[3]:.3f}")
    for i, (G, (gw, gb)) in enumerate(zip(ours, zip(grads[0::2], grads[1::2]))):
        for nm, x, y in (("W", G[0], gw), ("b", G[1], gb)):
            y = y.cpu().numpy(); rel = np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-12); cos = float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-20))
            print(f"  layer {i} {nm}: |ref| {np.linalg.norm(y):.3e}, relative error {rel:.2e}, cosine {cos:.5f}")
            ok &= rel < 0.05 or np.linalg.norm(y) < 1e-6
    return ok


if __name__ == "__main__":
    ok = run((64, 32)) & run((64, 32), gp_agent=0) & run((1024, 512)) & run((256, 128, 64))
    print("PASS" if ok else "FAIL")
