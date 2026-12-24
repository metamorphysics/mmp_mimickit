"""MimicKit's DeepMimic humanoid spin kick (deepmimic_humanoid_env.yaml, deepmimic_humanoid_ppo_agent.yaml) trained in one CUDA graph
an iteration: the humanoid physics and task of src/mimic_*, PPO of third_party/bullet4/extras/mmp_ppo. numpy and ctypes only.

    python train_deepmimic.py [name] [--iters 2000] [--seed 1] [--set key=value ...]     writes runs/<name>.npz
    python tools/eval_deepmimic.py runs/<name>.npz                                     its score in the unmodified MimicKit

The recipe: 16,384 worlds x 8 steps (MimicKit: 4,096 x 32, the same samples), Adam with a decaying learning rate, two epochs of
eight direct minibatches, BF16; [256, 128] networks and physics without self-collisions for the first 85 % of the iterations,
then MimicKit's [1024, 512] networks and its full contact model.
"""
import argparse, ctypes as C, json, os, time
import numpy as np
import mmp_abi as M

OBS, ACT = 464, 28
# MimicKit's reward (src/reward.h): weights, scales, root rotation / angular velocity factors, torque penalty, termination
REWARD = dict(w_pose=0.5, w_vel=0.1, w_root=0.15, w_rootv=0.1, w_key=0.15, s_pose=0.25, s_vel=0.01, s_root=5.0, s_rootv=1.0, s_key=10.0, rot=0.1, angvel=0.1, w_torque=0.0, max_dist=1.0, fall=1.0)
DEFAULT = dict(envs=16384, steps=8, iters=2000, seed=1, stagger=1, actor=(1024, 512), critic=(1024, 512), epochs=2, minibatches=8, lr=6e-4, min_lr=1e-5, max_lr=1e-3,
               adaptive=0, kl=0.01, critic_lr=0.0, clip=0.2, gamma=0.99, lam=0.95, vcoef=1.0, std=0.05, bounds=10.0, grad_norm=1.0, obs_clip=10.0, bf16=1,
               streams=3, gemm=3, small_frac=0.85, small=(256, 128), lod=2, final_lod=3)


def tables():
    p = os.path.join(M.ROOT, "assets", "spinkick_tables.npz")
    if not os.path.exists(p):
        raise SystemExit("assets/spinkick_tables.npz not found: python tools/gen_spinkick_tables.py (with MimicKit)")
    return dict(np.load(p))


class Trainer:
    """A PPO learner on the spin kick's worlds, its iteration as one CUDA graph."""

    def __init__(self, c, actor, critic, tab, seed):
        L = M.lib(); self.c = c; a, k = list(actor), list(critic)
        cfg = M.Cfg(c["envs"], c["steps"], OBS, 0, ACT, len(a), M.H7(*a), len(k), M.H7(*k), c["epochs"], c["minibatches"], 0, c["adaptive"], 1, c["gemm"], c["streams"], 1,
                    c["bf16"], 1, 0, c["clip"], c["gamma"], c["lam"], c["vcoef"], 0.0, c["lr"], c["grad_norm"], c["kl"], c["std"], c["std"] * 1.00001, c["obs_clip"],
                    c["min_lr"], c["max_lr"])
        f = lambda x: np.ascontiguousarray(x, np.float32).ctypes.data  # noqa: E731
        self._t = tab
        self.h = L.mt_create(C.byref(cfg), f(tab["state"]), f(tab["ref"]), f(tab["pos"]), f(tab["tar"]), int(tab["nbin"]), int(tab["nsub"]), f(tab["delta"]), seed,
                             f(np.array(list(REWARD.values()))))
        assert self.h, "mt_create failed"
        self.p = L.mt_ppo(self.h)
        cu = M.Cur(0, None, 32, 0, c["iters"], c["critic_lr"], c["bounds"], 2, None, 1.0)  # (linear decay, direct minibatches, MimicKit's action bound loss)
        assert L.mmp_ppo_set_curriculum(self.p, C.byref(cu))
        self.np = L.mmp_ppo_num_params(self.p); off = (C.c_longlong * 32)(); n = L.mmp_ppo_layout(self.p, off)
        self.lay = M.Layout(off[:n], [[OBS, *a, 2 * ACT], [OBS, *k, 1]])
        self.set_nets(*self.init_nets(seed))
        assert L.mt_reset(self.h, seed, c["stagger"], 0) == 0

    def init_nets(self, seed):  # MimicKit: torch's Linear weights, zero biases, the policy's means +-0.01; our std output: the fixed std
        r = np.random.default_rng(seed); nets = []
        for s, act in zip(self.lay.sizes, (True, False)):
            net = [((r.uniform(-1, 1, (s[i], s[i + 1])) / np.sqrt(s[i])).astype(np.float32), np.zeros(s[i + 1], np.float32)) for i in range(len(s) - 1)]
            if act: net[-1] = ((net[-1][0] * np.sqrt(s[-2]) * 0.01).astype(np.float32), net[-1][1])
            nets.append(net)
        nets[0][-1][0][:, ACT:] = 0; nets[0][-1][1][ACT:] = self.c["std"]
        return nets

    def set_nets(self, actor, critic): assert M.lib().mmp_ppo_set_params(self.p, M.ptr(self.lay.flat([actor, critic], self.np)))
    def nets(self): v = np.zeros(self.np, np.float32); assert M.lib().mmp_ppo_get_params(self.p, M.ptr(v)); return self.lay.split(v)
    def norm(self): n = np.zeros(3 * OBS, np.float32); c = C.c_double(); assert M.lib().mmp_ppo_get_norm(self.p, M.ptr(n), C.byref(c)); return n.reshape(3, OBS), c.value

    def continue_from(self, src):
        """Goes on where another trainer stopped, with the same or wider networks: the same functions, Adam's moments and step count
        (and so the learning-rate schedule), the normalizer, the worlds."""
        L = M.lib(); fresh = self.init_nets(self.c["seed"] + 1000)
        self.set_nets(*[M.widen(o, n, True) for o, n in zip(src.nets(), fresh)])
        m, v, s = np.zeros(src.np, np.float32), np.zeros(src.np, np.float32), np.zeros(2, np.float32); assert L.mmp_ppo_get_optim(src.p, M.ptr(m), M.ptr(v), M.ptr(s))
        Mm, Vv = (self.lay.flat([M.widen(o, n, False) for o, n in zip(src.lay.split(x), fresh)], self.np) for x in (m, v))
        assert L.mmp_ppo_set_optim(self.p, M.ptr(Mm), M.ptr(Vv), M.ptr(s))
        n, cnt = src.norm(); n = np.ascontiguousarray(n); assert L.mmp_ppo_set_norm(self.p, M.ptr(n), C.byref(C.c_double(cnt)))
        assert L.mt_copy_env(self.h, src.h)

    def eager(self, lod, n=1): assert M.lib().mt_eager(self.h, lod, n)
    def capture(self, lod, iters=1, kind=0): g = M.lib().mt_capture(self.h, kind, lod, iters); assert g >= 0; return g
    def run(self, g, n=1): assert M.lib().mt_run(self.h, g, n)
    def sync(self): assert M.lib().mt_sync(self.h)
    def log(self, cap=8192): b = np.zeros((cap, 24), np.float32); n = M.lib().mt_log(self.h, b.ctypes.data, cap); assert n >= 0; return b[:n]  # [16:19] episode return sum, count, length sum
    def reset(self, seed, stagger=None, eval=0): assert M.lib().mt_reset(self.h, seed, self.c["stagger"] if stagger is None else stagger, eval) == 0

    def evaluate(self, g, times, seed=12345):  # the deterministic first episode of every world (as MimicKit's test_model): return, length
        self.reset(seed, 0, 1); self.run(g, times); e = np.zeros((self.c["envs"], 4), np.float32); assert M.lib().mt_eval_read(self.h, e.ctypes.data); self.reset(seed + 1)
        return dict(ret=float(e[:, 0].mean()), length=float(e[:, 1].mean()), failed=float(e[:, 3].mean()))

    def save(self, path, **extra):
        (actor, critic), (norm, count) = self.nets(), self.norm()
        nets = {f"{c}{i}{x}": v for c, net in (("a", actor), ("c", critic)) for i, (W, b) in enumerate(net) for x, v in (("W", W), ("b", b))}
        np.savez(path, norm=norm, count=count, std=self.c["std"], **nets, **extra)


def load_npz(path):
    z = np.load(path); f = lambda c: [(z[f"{c}{i}W"], z[f"{c}{i}b"]) for i in range(9) if f"{c}{i}W" in z.files]  # noqa: E731
    return f("a"), f("c"), z


def train(c, name):
    t0 = time.perf_counter(); tab = tables(); total = c["iters"]; small = int(round(c["small_frac"] * total))
    plan = ([(small, c["small"], c["lod"])] if small else []) + ([(total - small, c["actor"], c["final_lod"])] if total > small else [])
    built = []
    for k, (n, net, lod) in enumerate(plan):
        t = Trainer(c, net, net, tab, c["seed"] + 100 * k)
        # the first iteration without a graph tunes the GEMMs: the first stage's is its first training iteration (its time counts as
        # setup); a later stage's runs on its own worlds, and continue_from replaces all it changed
        t.eager(lod)
        if k == 0: n -= 1
        built.append((t, n, t.capture(lod, 1), lod))
    for t, *_ in built: t.sync(); t.log()
    setup, wall, curve, prev = time.perf_counter() - t0, 0.0, [], None
    for t, n, g, lod in built:
        if prev is not None: t.continue_from(prev)
        start = time.perf_counter()
        for i in range(0, n, 100):
            t.run(g, min(100, n - i)); t.sync(); rows = t.log(); curve.append(rows)
            r = rows[:, 16].sum() / max(1.0, rows[:, 17].sum()); print(f"[{name}] iteration {sum(len(x) for x in curve) + 1:5d} {wall + time.perf_counter() - start:6.1f} s  train return {r:6.1f}", flush=True)
        wall += time.perf_counter() - start; prev = t
    last = built[-1][0]
    os.makedirs(os.path.join(M.ROOT, "runs"), exist_ok=True)
    last.save(os.path.join(M.ROOT, "runs", name + ".npz"), curve=np.concatenate(curve), config=json.dumps(c))
    ev = last.evaluate(last.capture(3, 100, 1), 3)
    return dict(name=name, wall=wall, setup=setup, iters=total, samples=total * c["envs"] * c["steps"], **ev)


def main():
    p = argparse.ArgumentParser(); p.add_argument("name", nargs="?", default="deepmimic"); p.add_argument("--iters", type=int); p.add_argument("--seed", type=int)
    p.add_argument("--set", nargs="*", default=[]); a = p.parse_args(); c = dict(DEFAULT)
    for it in a.set:
        k, v = it.split("=", 1); assert k in c, f"unknown setting {k}"; d = c[k]
        c[k] = tuple(int(x) for x in v.split(",")) if isinstance(d, tuple) else type(d)(float(v)) if isinstance(d, (int, float)) else v
    if a.iters: c["iters"] = a.iters
    if a.seed: c["seed"] = a.seed
    print("RESULT " + json.dumps(train(c, a.name)))


if __name__ == "__main__":
    main()
