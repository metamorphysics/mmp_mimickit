"""The AMP motion dataset as tables, sampled with MimicKit's own MotionLib and forward kinematics (run in the mimickit env).

    python tools/gen_amp_tables.py [--sub 8]          writes assets/amp_locomotion_tables.npz

A clip is sampled every 1 / (30 sub) s, with 9 control steps before its start (MotionLib's own wrap or clamp), so that the
discriminator's 10 frames of any instant are rows of the table: instant j of clip c is row start[c] + 9 sub + j, and the frame
k control steps before it is k sub rows earlier. Per row:
  frame (142): a frame of MimicKit's discriminator observation in world axes, its order: root position (absolute) | root
               rotation tan, norm | 14 joints' tan-norms | 5 key bodies - root | root velocity | root angular velocity | 28 dof
               velocities. The observation is this relative to the newest frame (src/amp_task.h, k_disc_obs).
  state (88):  the reset state in src/mimic_state.h's layout (MimicKit's reference state initialization)
Clips: start (first row), count (instants j: [0, count)), weight (MimicKit's sampling weights, normalized).
"""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir(); here = os.path.dirname(os.path.abspath(__file__))
DT, HIST = 1.0 / 30.0, 10  # MimicKit's control step, num_disc_obs_steps


def tables(sub=8, dataset="data/datasets/dataset_humanoid_locomotion.yaml", device="cpu"):
    cwd = os.getcwd(); os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
    import anim.mjcf_char_model as mj, anim.motion_lib as ml, util.torch_util as tu
    km = mj.MJCFCharModel(device); km.load("data/assets/humanoid/humanoid.xml")
    lib = ml.MotionLib(dataset, km, device); os.chdir(cwd)
    names = km.get_body_names(); key = [names.index(x) for x in ("head", "right_hand", "left_hand", "right_foot", "left_foot")]
    L = lib.get_motion_lengths().numpy().astype(np.float64); w = lib.get_motion_weights().numpy().astype(np.float64)
    pre, step = (HIST - 1) * sub, DT / sub
    count = np.maximum(1, np.ceil(L / step - 1e-6).astype(np.int64))  # instants j step apart in [0, L)
    rows = pre + count; start = np.concatenate([[0], np.cumsum(rows)[:-1]])
    ids = np.concatenate([np.full(r, c) for c, r in enumerate(rows)]); jj = np.concatenate([np.arange(r) for r in rows])
    t = (jj - pre) * step  # (negative: before the clip's start)
    ids_t, t_t = torch.tensor(ids), torch.tensor(t, dtype=torch.float32)
    rp, rq, rv, rw, jq, dv = lib.calc_motion_frame(ids_t, t_t)
    bp, _ = km.forward_kinematics(rp, rq, jq); q = lib.joint_rot_to_dof(jq); n = len(ids)
    tn = lambda x: tu.quat_to_tan_norm(x).numpy()
    frame = np.concatenate([rp.numpy(), tn(rq), tn(jq).reshape(n, -1), (bp[:, key] - rp[:, None]).numpy().reshape(n, -1), rv.numpy(), rw.numpy(), dv.numpy()], 1)
    assert frame.shape[1] == 142, frame.shape
    # the reset state (as tools/gen_motion.py): our root velocity is the anchor's; MimicKit's root velocity is the COM's
    wx = lambda x: x.numpy()[..., [3, 0, 1, 2]]; rqw, jqw = wx(rq), wx(jq); rp_, rv_, rw_, dv_, q_ = (x.numpy() for x in (rp, rv, rw, dv, q))
    def rot(q, v): u = q[:, 1:]; c = 2 * np.cross(u, v); return v + q[:, :1] * c + np.cross(u, c)
    inv = lambda q: q * np.array([1, -1, -1, -1]); com = np.tile([0, 0, 0.113194943], (n, 1))
    JU, JT = [8, 11, 2, 5], [10, 13, 1, None]; DU, DL, DT_ = [14, 21, 6, 10], [17, 24, 9, 13], [18, 25, 3, None]
    st = np.zeros((n, 88)); one = np.array([1., 0, 0, 0])
    st[:, 0:3], st[:, 4:8], st[:, 8:11], st[:, 12:15], st[:, 16:20], st[:, 20:23] = rp_, rqw, rv_ - np.cross(rw_, rot(rqw, com)), rot(inv(rqw), rw_), jqw[:, 0], dv_[:, :3]
    for k in range(4):
        st[:, 24 + 16 * k:40 + 16 * k] = np.concatenate([jqw[:, JU[k]], dv_[:, DU[k]:DU[k] + 3], q_[:, DL[k]:DL[k] + 1], jqw[:, JT[k]] if k < 3 else np.tile(one, (n, 1)),
                                                        dv_[:, DT_[k]:DT_[k] + 3] if k < 3 else np.zeros((n, 3)), dv_[:, DL[k]:DL[k] + 1]], 1)
    f = lambda x: np.ascontiguousarray(x, np.float32)
    return dict(frame=f(frame), state=f(st), start=start.astype(np.int32), count=count.astype(np.int32), weight=f(w / w.sum()), sub=sub, hist=HIST,
                length=f(L), loop=lib._motion_loop_modes.numpy().astype(np.int32), files=np.array(lib._motion_files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--sub", type=int, default=8); p.add_argument("--out", default=os.path.join(here, "..", "assets", "amp_locomotion_tables.npz")); a = p.parse_args()
    d = tables(a.sub); np.savez(a.out, **d)
    print({k: (v.shape if hasattr(v, "shape") and v.shape else v) for k, v in d.items() if k != "files"}, "->", os.path.abspath(a.out))
