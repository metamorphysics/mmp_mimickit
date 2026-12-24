"""AMP task parity against transitions recorded from the UNMODIFIED MimicKit AMP location env (tools/record_amp.py):
  1. observations of MimicKit's states after a step (heading frame, target)
  2. the discriminator's observation, its history rebuilt from MimicKit's last 10 states (windows without a reset)
  3. one whole control step from MimicKit's states and actions: reward, done, next observation (our physics, levels 2 and 3)
  4. demonstrations: the statistics of amp_demo against MimicKit's own fetch_disc_obs_demo (ref/amp_demo_stats.npz, optional)
    python tools/record_amp.py ref/amp_trained.npz; python tools/record_amp.py ref/amp_untrained.npz --model "" --std 0.3
    python tools/record_amp_demo.py ref/amp_demo_stats.npz      (MimicKit's environment), then: python tests/test_amp_task.py
"""
import ctypes as C, os, sys, numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, ".."); sys.path.insert(0, root)
import mmp_abi as M
RC = np.array([0, 0, 0.113195]); wxyz = [3, 0, 1, 2]; D_UP, D_LO, D_TIP = [14, 21, 6, 10], [17, 24, 9, 13], [18, 25, 3, None]
def rotv(q, v): u = q[..., 1:]; t = 2 * np.cross(u, v); return v + q[..., :1] * t + np.cross(u, t)
def qinv(q): return q * np.array([1, -1, -1, -1])
def qexp(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True); s = np.where(n > 1e-8, np.sin(n / 2) / np.maximum(n, 1e-8), 0.5); return np.concatenate([np.cos(n / 2), s * v], -1)
def pack(rp, rq, rv, rw, q, v):  # MimicKit's root (COM velocity, world angular velocity), dof positions and velocities -> our state (src/mimic_state.h)
    n = len(rp); s = np.zeros((n, 88)); rq = rq[:, wxyz]
    s[:, 0:3] = rp; s[:, 4:8] = rq; s[:, 8:11] = rv - np.cross(rw, rotv(rq, np.tile(RC, (n, 1)))); s[:, 12:15] = rotv(qinv(rq), rw)
    s[:, 16:20] = qexp(q[:, :3]); s[:, 20:23] = v[:, :3]
    for k in range(4):
        b = 24 + 16 * k; s[:, b:b+4] = qexp(q[:, D_UP[k]:D_UP[k]+3]); s[:, b+4:b+7] = v[:, D_UP[k]:D_UP[k]+3]; s[:, b+7] = q[:, D_LO[k]]; s[:, b+15] = v[:, D_LO[k]]
        s[:, b+8] = 1
        if k < 3: s[:, b+8:b+12] = qexp(q[:, D_TIP[k]:D_TIP[k]+3]); s[:, b+12:b+15] = v[:, D_TIP[k]:D_TIP[k]+3]
    return s.astype(np.float32)


class Tables(C.Structure):  # AmpTables (src/amp_env.h)
    _fields_ = [(k, C.c_void_p) for k in ("frame", "state", "start", "count", "cdf")] + [("clips", C.c_int), ("sub", C.c_int)]


class TaskCfg(C.Structure):  # AmpTaskCfg
    _fields_ = [(k, C.c_float) for k in ("tar_speed", "change_min", "change_max", "dist_min", "dist_max", "dist_threshold", "pos_scale", "vel_scale", "w_pos", "w_vel", "w_face")] + \
        [("ep_steps", C.c_int), ("fall", C.c_int)]


class AmpEnv(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in ("state", "action", "obs", "reward", "done", "timeout", "eval", "task", "hist", "disc", "list", "ctr")] + \
        [("tab", Tables), ("cfg", TaskCfg), ("n", C.c_int), ("seed", C.c_uint32)]


TASK = (1.0, 5.0, 10.0, 0.0, 10.0, 0.5, 0.5, 4.0, 0.5, 0.4, 0.1)  # TaskLocationEnv's defaults and amp_location_humanoid_env.yaml


class A:
    class Env:
        """An AmpEnv on torch buffers (tests only)."""
        def __init__(self, n, tab, seed=1):
            z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device="cuda")  # noqa: E731
            self.B = dict(state=z(n, 88), action=z(n, 32), obs=z(n, 144), reward=z(n), done=z(n, dt=torch.uint8), timeout=z(n, dt=torch.uint8), eval=z(n, 4), task=z(n, 8),
                          hist=z(n, 1420), disc=z(n, 1420), list=z(n + 4, dt=torch.int32), ctr=z(1, dt=torch.int32))
            cdf = np.cumsum(tab["weight"].astype(np.float64)); cdf[-1] = 2.0
            self.T = dict(frame=torch.tensor(tab["frame"]).cuda(), state=torch.tensor(tab["state"]).cuda(), start=torch.tensor(tab["start"]).cuda(), count=torch.tensor(tab["count"]).cuda(),
                          cdf=torch.tensor(cdf.astype(np.float32)).cuda())
            p = lambda x: x.data_ptr()  # noqa: E731
            self.e = AmpEnv(*[p(self.B[k]) for k in ("state", "action", "obs", "reward", "done", "timeout", "eval", "task", "hist", "disc", "list", "ctr")],
                            Tables(*[p(self.T[k]) for k in ("frame", "state", "start", "count", "cdf")], len(tab["start"]), int(tab["sub"])), TaskCfg(*TASK, 600, 1), n, seed)


lib = M.lib()
NAMES = [("root height", 0, 1), ("root rot", 1, 7), ("root vel", 7, 10), ("ang vel", 10, 13), ("joint rot", 13, 97), ("dof vel", 97, 125), ("key pos", 125, 140), ("target", 140, 142)]
FRAME = [("root pos", 0, 3), ("root rot", 3, 9), ("joint rot", 9, 93), ("key pos", 93, 108), ("root vel", 108, 111), ("ang vel", 111, 114), ("dof vel", 114, 142)]


def states(z, pre, idx):
    g = lambda k: z[("s_" if pre else "n_") + k].reshape(-1, *z["s_" + k].shape[2:])[idx].astype(np.float64)
    return pack(g("root_pos"), g("root_rot"), g("root_vel"), g("root_ang_vel"), g("dof_pos"), g("dof_vel"))


def main():
    ok = True
    tab = dict(np.load(os.path.join(root, "assets", "amp_locomotion_tables.npz")))
    for name in ("amp_trained", "amp_untrained"):
        z = np.load(os.path.join(root, "ref", name + ".npz")); T, n = z["reward"].shape
        flat = lambda k: z[k].reshape(T * n, *z[k].shape[2:])
        # ---- 1. observations of the states after the steps
        idx = np.arange(T * n); env = A.Env(len(idx), tab, seed=1)
        env.B["state"].copy_(torch.tensor(states(z, False, idx))); env.B["task"][:, :2] = torch.tensor(flat("n_tar")[:, :2])
        assert lib.amp_observe(C.byref(env.e), None) == 0; torch.cuda.synchronize()
        err = np.abs(env.B["obs"].cpu().numpy()[:, :142] - flat("n_obs"))
        print(f"[{name}] observation, max error: " + ", ".join(f"{a} {err[:, i:j].max():.1e}" for a, i, j in NAMES)); ok &= err.max() < 2e-3
        # ---- 2. the discriminator's observation: windows of 10 steps without a reset
        d = z["done"] != 0; t_ok = [(s, w) for s in range(9, T) for w in range(n) if not d[s - 9:s, w].any()]
        s_, w_ = np.array(t_ok).T; m = len(s_); env = A.Env(m, tab, seed=1)
        env.B["task"][:, 3] = torch.tensor(np.full(m, 9, np.int32)).view(torch.float32)
        for k in range(9, -1, -1):  # oldest first
            env.B["state"].copy_(torch.tensor(states(z, False, (s_ - k) * n + w_))); assert lib.amp_push(C.byref(env.e), None) == 0
        env.B["done"].zero_(); assert lib.amp_observe(C.byref(env.e), None) == 0; torch.cuda.synchronize()
        ours, src = env.B["disc"].cpu().numpy().reshape(m, 10, 142), flat("disc_obs")[s_ * n + w_].reshape(m, 10, 142)
        err = np.abs(ours - src)
        print(f"[{name}] disc obs ({m} windows), max error: " + ", ".join(f"{a} {err[..., i:j].max():.1e}" for a, i, j in FRAME)); ok &= err.max() < 2e-3
        # ---- 3. one control step from MimicKit's states and actions
        lo, hi = z["a_low"].astype(np.float64), z["a_high"].astype(np.float64)
        act = ((flat("action") - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)
        tar, tar1, tch, tch1 = flat("tar"), flat("n_tar"), flat("tar_change"), flat("n_tar_change")
        changes = np.abs(tar1 - tar).sum(1) > 0; dn = flat("done")
        for lod in (2, 3):
            env = A.Env(T * n, tab, seed=1); s = states(z, True, idx); I = s.view(np.int32); I[:, 11] = np.round(flat("time") * 30).astype(np.int32)
            env.B["state"].copy_(torch.tensor(s)); env.B["action"][:, :28] = torch.tensor(act)
            env.B["task"][:, 0:2] = torch.tensor(tar[:, :2]); env.B["task"][:, 2] = torch.tensor(tch); env.B["task"][:, 3] = torch.tensor(np.full(T * n, 9, np.int32)).view(torch.float32)
            assert lib.amp_step(C.byref(env.e), lod, 0, None) == 0; torch.cuda.synchronize()
            r, dd = env.B["reward"].cpu().numpy(), env.B["done"].cpu().numpy() != 0
            nt = env.B["task"].cpu().numpy()[:, :2]; ch_ours = np.abs(nt - tar[:, :2]).sum(1) > 0
            same = ~changes & ~dd & (dn == 0)  # (a new target is drawn differently; a reset gives other states)
            er = np.abs(r - flat("reward"))[same]; no = np.abs(env.B["obs"].cpu().numpy()[:, :142] - flat("n_obs"))[same].max(1)
            print(f"[{name}] lod {lod}: reward error p50 {np.percentile(er, 50):.1e} p99 {np.percentile(er, 99):.1e} max {er.max():.1e} | done agrees {np.mean(dd == (dn != 0)):.4f} "
                  f"(source {np.mean(dn != 0):.4f}, ours {np.mean(dd):.4f}) | new targets agree {np.mean(ch_ours[dn == 0] == changes[dn == 0]):.4f} | next obs error p50 {np.percentile(no, 50):.1e} p99 {np.percentile(no, 99):.1e}")
            ok &= np.percentile(er, 50) < 1e-3 and np.mean(dd == (dn != 0)) > 0.99
    # ---- 4. demonstrations: every column's mean and std against MimicKit's
    p = os.path.join(root, "ref", "amp_demo_stats.npz")
    if os.path.exists(p):
        q = np.load(p); env = A.Env(64, tab, seed=1); out = torch.zeros(q["n"].item(), 1420, device="cuda")
        assert lib.amp_demo(C.byref(env.e), C.c_void_p(out.data_ptr()), out.shape[0], None) == 0; torch.cuda.synchronize()
        mu, sd = out.mean(0).cpu().numpy(), out.std(0).cpu().numpy(); se = q["std"] / np.sqrt(q["n"]) + 1e-6
        zm = np.abs(mu - q["mean"]) / se; rs = np.abs(sd - q["std"]) / (q["std"] + 1e-3)
        print(f"demonstrations ({q['n']} rows): mean |z| {zm.mean():.2f}, max |z| {zm.max():.1f}, std relative error median {np.median(rs):.3f} max {rs.max():.3f}")
        ok &= np.median(zm) < 2.0
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
