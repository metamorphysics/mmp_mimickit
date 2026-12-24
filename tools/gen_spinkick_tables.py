"""The spin kick (DeepMimic) as tables for train_deepmimic.py, run with MimicKit (its env). The reference motion as tables, sampled with MimicKit's own MotionLib and forward kinematics (exact at every bin).

A control step is 2 motion frames, so an env keeps its position inside a frame for its whole life: bin = frame * nsub + sub,
sub fixed. fracs[sub] is that position (default: nsub evenly spaced ones). Per bin:
  state (88): the reset state, src/mimic_state.h's layout
  ref  (120): trunk: root pos.|quat|COM vel.|ang vel.|abdomen quat|abdomen vel. (24), torso pos.|head pos.|-|- (16),
              lane k at 40 + 20 k: q1 | w1, th | q3 | w3, thd | upper pos. — and lower / end positions in pos (below)
  pos (24):   lane k: lower pos. (3), end pos. (3): foot or hand
  tar (108):  the target observation of this instant: root pos, root tan-norm, 14 joints' tan-norms, 5 key positions - root
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir(); here = os.path.dirname(os.path.abspath(__file__))
def tables(fracs, device="cpu"):
    cwd = os.getcwd(); os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
    import anim.mjcf_char_model as mj, anim.motion_lib as ml, util.torch_util as tu
    km = mj.MJCFCharModel(device); km.load("data/assets/humanoid/humanoid.xml")
    lib = ml.MotionLib("data/motions/humanoid/humanoid_spinkick.pkl", km, device); os.chdir(cwd)
    L = float(lib.get_motion_lengths()[0]); nf = int(lib._motion_num_frames[0]) - 1; fps = nf / L; ns = len(fracs)
    fr = (np.arange(nf)[:, None] + np.asarray(fracs, np.float64)[None]).ravel(); n = len(fr)
    # MotionLib's formulas at (frame, blend) directly: no rounding of the phase
    i0 = torch.tensor(np.floor(fr).astype(np.int64)); b = torch.tensor((fr - np.floor(fr)).astype(np.float32)); i1 = i0 + 1; bu = b[:, None]
    rp = (1 - bu) * lib._frame_root_pos[i0] + bu * lib._frame_root_pos[i1]; rq = tu.slerp(lib._frame_root_rot[i0], lib._frame_root_rot[i1], b)
    jq = tu.slerp(lib._frame_joint_rot[i0], lib._frame_joint_rot[i1], bu); rv, rw, dv = lib._frame_root_vel[i0], lib._frame_root_ang_vel[i0], lib._frame_dof_vel[i0]
    q = lib.joint_rot_to_dof(jq); bp, _ = km.forward_kinematics(rp, rq, jq); tn = lambda x: tu.quat_to_tan_norm(x).numpy()
    names = km.get_body_names(); assert names[:4] == ["pelvis", "torso", "head", "right_upper_arm"], names
    key = [names.index(x) for x in ("head", "right_hand", "left_hand", "right_foot", "left_foot")]
    wx = lambda x: x.numpy()[..., [3, 0, 1, 2]]; rqw, jqw = wx(rq), wx(jq); rp, rv, rw, dv, q, bp = (x.numpy() for x in (rp, rv, rw, dv, q, bp))
    def rot(q, v): u = q[:, 1:]; t = 2 * np.cross(u, v); return v + q[:, :1] * t + np.cross(u, t)
    inv = lambda q: q * np.array([1, -1, -1, -1]); com = np.tile([0, 0, 0.113194943], (n, 1))
    JU, JL, JT = [8, 11, 2, 5], [9, 12, 3, 6], [10, 13, 1, None]; DU, DL, DT = [14, 21, 6, 10], [17, 24, 9, 13], [18, 25, 3, None]; BE = [11, 14, 5, 8]
    st, ref, pos = np.zeros((n, 88)), np.zeros((n, 120)), np.zeros((n, 24)); one = np.array([1., 0, 0, 0])
    st[:, 0:3], st[:, 4:8], st[:, 8:11], st[:, 12:15], st[:, 16:20], st[:, 20:23] = rp, rqw, rv - np.cross(rw, rot(rqw, com)), rot(inv(rqw), rw), jqw[:, 0], dv[:, :3]
    ref[:, 0:3], ref[:, 4:8], ref[:, 8:11], ref[:, 12:15], ref[:, 16:20], ref[:, 20:23], ref[:, 24:27], ref[:, 28:31] = rp, rqw, rv, rw, jqw[:, 0], dv[:, :3], bp[:, 1], bp[:, 2]
    for k in range(4):
        lane = np.concatenate([jqw[:, JU[k]], dv[:, DU[k]:DU[k]+3], q[:, DL[k]:DL[k]+1], jqw[:, JT[k]] if k < 3 else np.tile(one, (n, 1)), dv[:, DT[k]:DT[k]+3] if k < 3 else np.zeros((n, 3)), dv[:, DL[k]:DL[k]+1]], 1)
        st[:, 24+16*k:40+16*k] = lane; ref[:, 40+20*k:56+20*k] = lane; ref[:, 56+20*k:59+20*k] = bp[:, JU[k]+1]
        pos[:, 6*k:6*k+3], pos[:, 6*k+3:6*k+6] = bp[:, JL[k]+1], bp[:, BE[k]]
    tar = np.concatenate([rp, tn(rq), tn(jq).reshape(n, -1), (bp[:, key] - rp[:, None]).reshape(n, -1)], 1); assert tar.shape[1] == 108
    f = lambda x: np.ascontiguousarray(x, np.float32)
    return dict(state=f(st), ref=f(ref), pos=f(pos), tar=f(tar), nsub=ns, nbin=n, delta=f(lib._motion_wrap_delta[0].numpy()), length=L, fps=fps)
if __name__ == "__main__":
    ns = 64; t = tables((np.arange(ns) + 0.5) / ns); np.savez(os.path.join(here, "..", "assets", "spinkick_tables.npz"), **t)
    print({k: (v.shape if hasattr(v, "shape") and v.shape else v) for k, v in t.items()}, "wrap delta", t["delta"])
