"""One deterministic 20 s episode of an AMP location policy (train_amp.py) in our simulator with the full contact model (lod 3):
body poses and the target at every control step, for tools/video/render.py (path tracer).  (env mmp)
    python tools/video/rollout_amp.py runs/amp.npz out.npz [--pick best|median|N] [--seed 7]
Of the first 64 worlds it keeps the best (or median, or world N) of those that do not fall."""
import argparse, ctypes as C, os, sys, numpy as np, mujoco
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, "..", ".."); sys.path.insert(0, root)
import train_amp as A

p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("out"); p.add_argument("--pick", default="best"); p.add_argument("--seed", type=int, default=7); a = p.parse_args()
cu = A.M.cuda_driver()
def fetch(ptr, arr, off=0): assert cu.cuMemcpyDtoH_v2(C.c_void_p(arr.ctypes.data), C.c_uint64(ptr + off), C.c_size_t(arr.nbytes)) == 0; return arr
actor, critic, disc, z = A.load_npz(a.run)
c = dict(A.DEFAULT); c.update(envs=4096, disc_mb=8, replay=1000)
s = A.Stage(c, [W.shape[1] for W, _ in actor[:-1]], [W.shape[1] for W, _ in disc[:-1]], A.tables(), 1)
s.set_nets(actor, critic); n = np.ascontiguousarray(z["norm"], np.float32); assert A.lib().mmp_ppo_set_norm(s.p, A.M.ptr(n), C.byref(C.c_double(float(z["count"]))))
env = C.cast(A.lib().at_env(s.h), C.POINTER(C.c_uint64))
state, task = env[0], env[7]  # (AmpEnv: state, action, obs, reward, done, timeout, eval, task, ...)
g = s.capture(3, 1, kind=1); s.reset(a.seed, 0, 1); s.sync()
K = 64; S, Tk = [fetch(state, np.zeros((K, 88), np.float32))], [fetch(task, np.zeros((K, 8), np.float32))]
for t in range(600):
    s.run(g); s.sync(); S.append(fetch(state, np.zeros((K, 88), np.float32))); Tk.append(fetch(task, np.zeros((K, 8), np.float32)))
e = np.zeros((4096, 4), np.float32); assert A.lib().at_eval_read(s.h, e.ctypes.data)
ok = np.flatnonzero((e[:K, 3] == 0) & (e[:K, 1] >= 600)); assert len(ok), "every candidate fell"
w = int(ok[np.argmax(e[ok, 0])]) if a.pick == "best" else int(ok[np.argsort(e[ok, 0])[len(ok) // 2]]) if a.pick == "median" else int(a.pick)
print(f"world {w}: return {e[w, 0]:.1f}, length {e[w, 1]:.0f} | mean of 4096: {e[:, 0].mean():.1f}, falls {e[:, 3].mean():.3f}")
S = np.stack(S)[:, w].astype(np.float64)[:600]; tar = np.stack(Tk)[:, w, :2].astype(np.float64)[:600]
# forward kinematics with the model's own body offsets (as tools/video/rollout_deepmimic.py)
m = mujoco.MjModel.from_binary_path(os.path.join(root, "assets", "humanoid_newton.mjb"))
def mul(p, q): r = np.zeros(4); mujoco.mju_mulQuat(r, np.asarray(p, float), np.asarray(q, float)); return r
def rot(q, v): r = np.zeros(3); mujoco.mju_rotVecQuat(r, np.asarray(v, float), np.asarray(q, float)); return r
lane = lambda k: 24 + 16 * k; one = np.array([1.0, 0, 0, 0]); F = len(S); P, Q = np.zeros((F, m.nbody, 3)), np.zeros((F, m.nbody, 4)); Q[..., 0] = 1
UP, LO, TIP = {10: 0, 13: 1, 4: 2, 7: 3}, {11: 0, 14: 1, 5: 2, 8: 3}, {12: 0, 15: 1, 3: 2}
for f in range(F):
    x = S[f]; P[f, 1], Q[f, 1] = x[:3], x[4:8] / np.linalg.norm(x[4:8])
    for b in range(2, m.nbody):
        if b == 2: j = x[16:20]
        elif b in UP: j = x[lane(UP[b]):][:4]
        elif b in TIP: j = x[lane(TIP[b]) + 8:][:4]
        elif b in LO: h = x[lane(LO[b]) + 7] / 2; j = np.r_[np.cos(h), np.sin(h) * m.jnt_axis[m.body_jntadr[b]]]
        else: j = one
        pb = m.body_parentid[b]; P[f, b] = P[f, pb] + rot(Q[f, pb], m.body_pos[b]); Q[f, b] = mul(mul(Q[f, pb], m.body_quat[b]), j)
np.savez(a.out, pos=P, quat=Q, state=S, target=tar, ret=e[w, 0])
