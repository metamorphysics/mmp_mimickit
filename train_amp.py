"""MimicKit's AMP location task (amp_location_humanoid_env.yaml, amp_task_humanoid_agent.yaml) trained in one CUDA graph an
iteration: the humanoid physics and task of src/amp_*, PPO and the AMP discriminator of third_party/bullet4/extras/mmp_ppo.
numpy and ctypes only; nothing here runs inside the training loop.

    python train_amp.py [name] [--preset fast|port] [--iters 2000] [--seed 1] [--set key=value ...]     writes runs/<name>.npz
    python tools/eval_amp.py runs/<name>.npz --style                                                  its score in the unmodified MimicKit
"""
import argparse, ctypes as C, json, os, time
import numpy as np
import mmp_abi as M

HERE = M.ROOT

OBS, OBS_ROW, ACT, DISC = 142, 144, 28, 1420
# TaskLocationEnv (src/amp_env.h AmpTaskCfg): tar_speed, change_min, change_max, dist_min, dist_max, dist_threshold, pos_err_scale,
# vel_err_scale, pos_reward_w, vel_reward_w, face_reward_w; episode steps, fall
TASK = dict(tar_speed=1.0, change_min=5.0, change_max=10.0, dist_min=0.0, dist_max=10.0, dist_threshold=0.5, pos_scale=0.5, vel_scale=4.0, w_pos=0.5, w_vel=0.4, w_face=0.1)
DEFAULT = dict(
    envs=16384, steps=8, iters=2000, seed=1, stagger=1,
    # PPO: as train_deepmimic.py: Adam, 2 x 8 direct minibatches, BF16, MimicKit's fixed std
    actor=(1024, 512), critic=(1024, 512), epochs=2, minibatches=8, lr=6e-4, min_lr=1e-5, max_lr=1e-3, lr_decay=1, std=0.05, bounds=10.0, grad_norm=1.0,
    obs_clip=10.0, gamma=0.99, lam=0.95, vcoef=1.0, streams=3, gemm=3,
    # the discriminator: MimicKit's amp_task_humanoid_agent.yaml (16 minibatches of 2 x 4096 = 8192 rollout rows, 2 epochs, SGD)
    disc=(1024, 512), disc_mb=16, disc_epochs=2, disc_opt=1, disc_lr=2.5e-4, disc_wd=1e-4, gp=5.0, gp_agent=1, logit_reg=0.01, disc_scale=2.0, task_w=0.5,
    disc_w=0.5, replay=200000, replay_samples=1000, norm_samples=1e8,
    # curricula: the first `small_frac` of the iterations with the small networks and physics level `lod`, then the final ones
    small_frac=0.0, small_actor=(256, 128), small_disc=(256, 128), lod=3, final_lod=3,
    save_every=0,  # >0: a checkpoint runs/<name>_it<N>.npz every that many iterations
)
# "port": the networks and physics of the original throughout, MimicKit's discriminator schedule (2 epochs of 16 minibatches, SGD
# 2.5e-4). "fast" (the default): physics without self-collisions and [256, 128] networks (actor, critic, discriminator) for the
# first 85 % of the iterations, then MimicKit's [1024, 512] and full contacts; one discriminator epoch, its learning rate 1e-3.
PRESETS = dict(port={}, fast=dict(small_frac=0.85, lod=2, final_lod=3, disc_epochs=1, disc_lr=1e-3))
lib = M.lib


class TaskCfg(C.Structure):  # AmpTaskCfg
    _fields_ = [(k, C.c_float) for k in TASK] + [("ep_steps", C.c_int), ("fall", C.c_int)]


def tables():
    p = os.path.join(HERE, "assets", "amp_locomotion_tables.npz")
    if not os.path.exists(p):
        raise SystemExit("assets/amp_locomotion_tables.npz not found: python tools/gen_amp_tables.py (with MimicKit)")
    z = dict(np.load(p))
    cdf = np.cumsum(z["weight"].astype(np.float64)); cdf[-1] = 2.0  # (every draw in [0, 1) finds a clip)
    z["cdf"] = cdf.astype(np.float32)
    return z


widen = M.widen


class Stage:
    """A learner (PPO + discriminator) on the AMP worlds, its iteration as one CUDA graph."""

    def __init__(self, c, actor, disc, tab, seed):
        L = lib(); self.c, self.actor, self.disc = c, tuple(actor), tuple(disc)
        cfg = M.Cfg(c["envs"], c["steps"], OBS_ROW, 0, ACT, len(actor), M.H7(*actor), len(actor), M.H7(*actor), c["epochs"], c["minibatches"], 0, 0, 1, c["gemm"], c["streams"], 1, 1, 1, 0,
                    0.2, c["gamma"], c["lam"], c["vcoef"], 0.0, c["lr"], c["grad_norm"], 0.01, c["std"], c["std"] * 1.00001, c["obs_clip"], c["min_lr"], c["max_lr"])
        a = L.mmp_ppo_amp_default()
        a.num_hidden = len(disc); a.hidden = M.H7(*disc); a.minibatches = c["disc_mb"]; a.epochs = c["disc_epochs"]; a.optimizer = c["disc_opt"]
        a.learning_rate = c["disc_lr"]; a.weight_decay = c["disc_wd"]; a.grad_penalty = c["gp"]; a.gp_agent = c["gp_agent"]; a.logit_reg = c["logit_reg"]
        a.reward_scale = c["disc_scale"]; a.task_weight = c["task_w"]; a.disc_weight = c["disc_w"]; a.obs_clip = 10.0; a.norm_samples = c["norm_samples"]
        a.replay_size = c["replay"]; a.replay_samples = c["replay_samples"]
        f = lambda x, t=np.float32: np.ascontiguousarray(x, t).ctypes.data  # noqa: E731
        self._t = tab
        self.h = L.at_create(C.byref(cfg), C.byref(a), f(tab["frame"]), f(tab["state"]), len(tab["frame"]), f(tab["start"], np.int32), f(tab["count"], np.int32),
                             f(tab["cdf"]), len(tab["start"]), int(tab["sub"]), C.byref(TaskCfg(*TASK.values(), 600, 1)), seed)
        assert self.h, "at_create failed"
        self.p = L.at_ppo(self.h)
        cu = M.Cur(0, None, 32, 0, c["iters"] if c["lr_decay"] else 0, 0.0, c["bounds"], 2, None, 1.0)  # (direct minibatches; MimicKit's action bound loss)
        assert L.mmp_ppo_set_curriculum(self.p, C.byref(cu))
        self.np = L.mmp_ppo_num_params(self.p); off = (C.c_longlong * 32)(); n = L.mmp_ppo_layout(self.p, off)
        self.sa, self.sc = [OBS_ROW, *actor, 2 * ACT], [OBS_ROW, *actor, 1]; self.lay = M.Layout(off[:n], [self.sa, self.sc])
        self.nd = L.mmp_ppo_amp_num_params(self.p); off = (C.c_longlong * 32)(); n = L.mmp_ppo_amp_layout(self.p, off)
        self.sd = [1424, *disc, 1]; self.dlay = M.Layout(off[:n], [self.sd])
        self.set_nets(*self.init_nets(seed)); self.set_disc(self.init_disc(seed))
        self.iters = 0

    # ---- parameters: per network a list of (W (in, out), b)
    def init_nets(self, seed):  # MimicKit: torch's Linear weights, zero biases, the policy's means +-0.01; our std output: the fixed std
        r = np.random.default_rng(seed); nets = []
        for s, act in ((self.sa, True), (self.sc, False)):
            net = [((r.uniform(-1, 1, (s[i], s[i + 1])) / np.sqrt(OBS if i == 0 else s[i])).astype(np.float32), np.zeros(s[i + 1], np.float32)) for i in range(len(s) - 1)]
            if act: net[-1] = ((r.uniform(-0.01, 0.01, net[-1][0].shape)).astype(np.float32), net[-1][1])
            else: net[-1] = (net[-1][0], (r.uniform(-1, 1, 1) / np.sqrt(s[-2])).astype(np.float32) * 0)
            net[0][0][OBS:] = 0  # (the observation rows' padding)
            nets.append(net)
        nets[0][-1][0][:, ACT:] = 0; nets[0][-1][1][ACT:] = self.c["std"]
        return nets

    def init_disc(self, seed):  # MimicKit's AMPModel: torch's Linear weights, zero biases, logits U(-1, 1)
        r = np.random.default_rng(seed + 7); s = self.sd
        net = [((r.uniform(-1, 1, (s[i], s[i + 1])) / np.sqrt(DISC if i == 0 else s[i])).astype(np.float32), np.zeros(s[i + 1], np.float32)) for i in range(len(s) - 1)]
        net[-1] = (r.uniform(-1, 1, net[-1][0].shape).astype(np.float32), net[-1][1]); net[0][0][DISC:] = 0
        return net

    def set_nets(self, actor, critic): v = self.lay.flat([actor, critic], self.np); assert lib().mmp_ppo_set_params(self.p, M.ptr(v))
    def nets(self): v = np.zeros(self.np, np.float32); assert lib().mmp_ppo_get_params(self.p, M.ptr(v)); return self.lay.split(v)
    def set_disc(self, net): v = self.dlay.flat([net], self.nd); assert lib().mmp_ppo_amp_set_params(self.p, M.ptr(v))
    def disc_net(self): v = np.zeros(self.nd, np.float32); assert lib().mmp_ppo_amp_get_params(self.p, M.ptr(v)); return self.dlay.split(v)[0]

    def norm(self): n = np.zeros(3 * OBS_ROW, np.float32); c = C.c_double(); assert lib().mmp_ppo_get_norm(self.p, M.ptr(n), C.byref(c)); return n.reshape(3, OBS_ROW), c.value

    def disc_norm(self):
        m, s, c = np.zeros(DISC, np.float32), np.zeros(DISC, np.float32), C.c_double(); assert lib().mmp_ppo_amp_get_norm(self.p, M.ptr(m), M.ptr(s), C.byref(c)); return m, s, c.value

    def continue_from(self, src):
        """Goes on where another stage stopped, with the same or wider networks: the same functions, the optimizers' moments and
        step counts (and so the learning-rate schedule), the normalizers, the worlds, the replay buffer."""
        L = lib(); fresh = self.init_nets(self.c["seed"] + 1000)
        self.set_nets(*[widen(o, n, True) for o, n in zip(src.nets(), fresh)])
        m, v, s = np.zeros(src.np, np.float32), np.zeros(src.np, np.float32), np.zeros(2, np.float32); assert L.mmp_ppo_get_optim(src.p, M.ptr(m), M.ptr(v), M.ptr(s))
        M_, V_ = (self.lay.flat([widen(o, n, False) for o, n in zip(src.lay.split(x), fresh)], self.np) for x in (m, v)); assert L.mmp_ppo_set_optim(self.p, M.ptr(M_), M.ptr(V_), M.ptr(s))
        n, cnt = src.norm(); n = np.ascontiguousarray(n, np.float32); assert L.mmp_ppo_set_norm(self.p, M.ptr(n), C.byref(C.c_double(cnt)))
        dfresh = self.init_disc(self.c["seed"] + 1000); self.set_disc(widen(src.disc_net(), dfresh, True))
        dm, dv, ds = np.zeros(src.nd, np.float32), np.zeros(src.nd, np.float32), np.zeros(1, np.float32); assert L.mmp_ppo_amp_get_optim(src.p, M.ptr(dm), M.ptr(dv), M.ptr(ds))
        DM, DV = (self.dlay.flat([widen(src.dlay.split(x)[0], dfresh, False)], self.nd) for x in (dm, dv)); assert L.mmp_ppo_amp_set_optim(self.p, M.ptr(DM), M.ptr(DV), M.ptr(ds))
        assert L.at_copy_env(self.h, src.h); self.iters = src.iters

    # ---- running
    def eager(self, lod, n=1): assert lib().at_eager(self.h, lod, n); self.iters += n
    def capture(self, lod, iters=1, kind=0): g = lib().at_capture(self.h, kind, lod, iters); assert g >= 0; return g
    def run(self, g, n=1): assert lib().at_run(self.h, g, n)
    def sync(self): assert lib().at_sync(self.h)
    def log(self, cap=16384): b = np.zeros((cap, 40), np.float32); n = lib().at_log(self.h, b.ctypes.data, cap); assert n >= 0; return b[:n]
    def reset(self, seed, stagger=None, eval=0): assert lib().at_reset(self.h, seed, self.c["stagger"] if stagger is None else stagger, eval) == 0

    def evaluate(self, g, seed=12345):
        """The deterministic policy's first episode in every world (MimicKit's test_model): task return, length, failed.
        g: a graph of 100 deterministic steps. Then a fresh training reset."""
        self.reset(seed, 0, 1); self.run(g, 6); e = np.zeros((self.c["envs"], 4), np.float32); assert lib().at_eval_read(self.h, e.ctypes.data); self.reset(seed + 1)
        return dict(ret=float(e[:, 0].mean()), length=float(e[:, 1].mean()), failed=float(e[:, 3].mean()), finished=float(e[:, 2].mean()))

    def save(self, path, **extra):
        (actor, critic), (norm, count) = self.nets(), self.norm(); dm, ds, dc = self.disc_norm()
        nets = {f"{c}{i}{x}": v for c, net in (("a", actor), ("c", critic), ("d", self.disc_net())) for i, (W, b) in enumerate(net) for x, v in (("W", W), ("b", b))}
        np.savez(path, norm=norm, count=count, disc_mean=dm, disc_std=ds, disc_count=dc, std=self.c["std"], **nets, **extra)


def load_npz(path):
    z = np.load(path); f = lambda c: [(z[f"{c}{i}W"], z[f"{c}{i}b"]) for i in range(9) if f"{c}{i}W" in z.files]  # noqa: E731
    return f("a"), f("c"), f("d"), z


LOG = ["lr", "surrogate", "value_loss", "entropy", "adam_step", "std", "std_sum", "kl"] + [None] * 8 + ["ep_ret", "ep_cnt", "ep_len", None] + \
      ["disc_loss", "grad_penalty", "agent_acc", "demo_acc", "agent_logit", "demo_logit", None, "disc_rew_sum", "disc_rew_sq"]


def summarize(rows, c):
    """Per logged iteration: train return (task), episode length, the discriminator's statistics averaged over its steps."""
    steps = max(1, c["disc_mb"] * c["disc_epochs"]); n = c["envs"] * c["steps"]
    cnt = np.maximum(rows[:, 17], 1)
    return dict(train_return=rows[:, 16] / cnt, ep_len=rows[:, 18] / cnt, disc_loss=rows[:, 20] / steps, grad_penalty=rows[:, 21], agent_acc=rows[:, 22] / steps,
                demo_acc=rows[:, 23] / steps, agent_logit=rows[:, 24] / steps, demo_logit=rows[:, 25] / steps, disc_reward=rows[:, 27] / n, lr=rows[:, 0], vloss=rows[:, 2])


def train(c, name, quiet=False):
    t0 = time.perf_counter(); tab = tables(); total = c["iters"]; small = int(round(c["small_frac"] * total))
    stages = []
    if small > 0: stages.append(("small", small, c["small_actor"], c["small_disc"], c["lod"]))
    if total - small > 0: stages.append(("final", total - small, c["actor"], c["disc"], c["final_lod"]))
    built = []
    for k, (label, n, actor, disc, lod) in enumerate(stages):
        s = Stage(c, actor, disc, tab, c["seed"] + 100 * k); s.reset(c["seed"] + 17 * k)
        # the first iteration without a graph tunes the GEMMs: the first stage's is its first training iteration (its time
        # counts as setup), a later stage's runs on its own worlds and continue_from then replaces all it changed
        s.eager(lod)
        if k == 0: n -= 1
        g = s.capture(lod, 1); ge = s.capture(lod, 100, kind=1)
        built.append((s, n, g, ge, lod, label))
    for s, *_ in built: s.sync(); s.log()
    setup, wall, curve, done = time.perf_counter() - t0, 0.0, [], 0
    prev = None
    for s, n, g, ge, lod, label in built:
        if prev is not None:
            s.continue_from(prev)
        start = time.perf_counter()
        for i in range(0, n, 100):
            s.run(g, min(100, n - i)); s.sync()
            rows = s.log(); curve.append(rows); done = s.iters = done + len(rows)
            if c["save_every"] and done % c["save_every"] < 100 and done < total:  # (checkpoints: the policy at this point, with its curve)
                s.save(os.path.join(HERE, "runs", f"{name}_it{done // c['save_every'] * c['save_every']}.npz"), curve=np.concatenate(curve), config=json.dumps(c))
            if not quiet:
                m = summarize(rows, c)
                print(f"[{name}] {label} iter {done:5d} {wall + time.perf_counter() - start:7.1f} s  train return {m['train_return'][-20:].mean():7.2f}  ep len {m['ep_len'][-20:].mean():6.1f}  "
                      f"disc rew {m['disc_reward'][-1]:.3f} acc agent/demo {m['agent_acc'][-1]:.2f}/{m['demo_acc'][-1]:.2f} gp {m['grad_penalty'][-1]:.3f} lr {m['lr'][-1]:.2e}", flush=True)
        wall += time.perf_counter() - start; prev = s
    last, *_ = built[-1]
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    curve = np.concatenate(curve)
    last.save(os.path.join(HERE, "runs", name + ".npz"), curve=curve, config=json.dumps({k: v for k, v in c.items()}))
    ev = last.evaluate(built[-1][3])
    return dict(name=name, wall=wall, setup=setup, iters=total, samples=total * c["envs"] * c["steps"], **ev)


def parse_set(items, c):
    for it in items:
        k, v = it.split("=", 1); assert k in c, f"unknown setting {k}"
        d = c[k]; c[k] = tuple(int(x) for x in v.split(",")) if isinstance(d, tuple) else type(d)(float(v)) if isinstance(d, (int, float)) and not isinstance(d, bool) else v
    return c


def main():
    p = argparse.ArgumentParser(); p.add_argument("name", nargs="?", default="amp"); p.add_argument("--iters", type=int); p.add_argument("--seed", type=int)
    p.add_argument("--preset", default="fast", choices=list(PRESETS)); p.add_argument("--set", nargs="*", default=[]); a = p.parse_args()
    c = parse_set(a.set, {**DEFAULT, **PRESETS[a.preset]})
    if a.iters: c["iters"] = a.iters
    if a.seed: c["seed"] = a.seed
    r = train(c, a.name)
    print("RESULT " + json.dumps(r))


if __name__ == "__main__":
    main()
