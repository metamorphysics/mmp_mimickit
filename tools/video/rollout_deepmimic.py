"""One deterministic episode of a spin-kick policy (train_deepmimic.py) in our simulator with the full contact model (lod 3):
body poses at every control step, for tools/video/render.py. Of 4096 episodes it keeps the one that starts closest to the
clip's first frame.
    python tools/video/rollout_deepmimic.py runs/deepmimic.npz out.npz"""
import ctypes as C, os, sys
import numpy as np, mujoco
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, "..", ".."); sys.path.insert(0, root)
import train_deepmimic as R, mmp_abi as M

cu = M.cuda_driver()
def fetch(ptr, a, off=0): assert cu.cuMemcpyDtoH_v2(C.c_void_p(a.ctypes.data), C.c_uint64(ptr + off), C.c_size_t(a.nbytes)) == 0; return a


actor, critic, z = R.load_npz(sys.argv[1]); c = dict(R.DEFAULT); c.update(envs=4096)
T = R.Trainer(c, [W.shape[1] for W, _ in actor[:-1]], [W.shape[1] for W, _ in critic[:-1]], R.tables(), 1); T.set_nets(actor, critic)
n = np.ascontiguousarray(z["norm"], np.float32); assert M.lib().mmp_ppo_set_norm(T.p, M.ptr(n), C.byref(C.c_double(float(z["count"]))))
g = T.capture(3, 1, 1); state = C.cast(M.lib().mt_env(T.h), C.POINTER(C.c_uint64))[0]; T.reset(12345, 0, 1); T.sync()
s = fetch(state, np.zeros((4096, 88), np.float32)); nsub, nbin = int(T._t["nsub"]), int(T._t["nbin"]); ph = s.view(np.int32)[:, 3]; w = int(np.minimum(ph, nbin - ph).argmin())
S = [s[w].copy()]
for t in range(299): T.run(g); T.sync(); S.append(fetch(state, np.zeros(88, np.float32), w * 352))
T.run(g); e = np.zeros((4096, 4), np.float32); assert M.lib().mt_eval_read(T.h, e.ctypes.data); S = np.stack(S).astype(np.float64)
print(f"world {w} starts {ph[w] / nsub / 60:.4f} s into the clip; return {e[w, 0]:.1f} length {e[w, 1]:.0f} | mean of 4096: {e[:, 0].mean():.1f}")
# forward kinematics with the model's own body offsets
m = mujoco.MjModel.from_binary_path(os.path.join(root, "assets", "humanoid_newton.mjb"))
def mul(p, q): r = np.zeros(4); mujoco.mju_mulQuat(r, np.asarray(p, float), np.asarray(q, float)); return r
def rot(q, v): r = np.zeros(3); mujoco.mju_rotVecQuat(r, np.asarray(v, float), np.asarray(q, float)); return r
lane = lambda k: 24 + 16 * k; one = np.array([1.0, 0, 0, 0]); P, Q = np.zeros((300, m.nbody, 3)), np.zeros((300, m.nbody, 4)); Q[..., 0] = 1  # noqa: E731
UP, LO, TIP = {10: 0, 13: 1, 4: 2, 7: 3}, {11: 0, 14: 1, 5: 2, 8: 3}, {12: 0, 15: 1, 3: 2}
for f in range(300):
    x = S[f]; P[f, 1], Q[f, 1] = x[:3], x[4:8] / np.linalg.norm(x[4:8])
    for b in range(2, m.nbody):
        if b == 2: j = x[16:20]
        elif b in UP: j = x[lane(UP[b]):][:4]
        elif b in TIP: j = x[lane(TIP[b]) + 8:][:4]
        elif b in LO: h = x[lane(LO[b]) + 7] / 2; j = np.r_[np.cos(h), np.sin(h) * m.jnt_axis[m.body_jntadr[b]]]
        else: j = one
        pb = m.body_parentid[b]; P[f, b] = P[f, pb] + rot(Q[f, pb], m.body_pos[b]); Q[f, b] = mul(mul(Q[f, pb], m.body_quat[b]), j)
np.savez(sys.argv[2], pos=P, quat=Q, state=S, ret=e[w, 0])
