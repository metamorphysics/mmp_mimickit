"""The motion data's body positions and rotations at 30 Hz (MimicKit's MotionLib and forward kinematics), in the layout of
tools/record_amp.py's recordings (frames, clips, bodies; done marks a clip's end), for tools/foot_slip.py --mimickit. (mimickit env)
    python tools/record_amp_demo_feet.py ref/demo_feet.npz"""
import os, sys, numpy as np, torch
out = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir(); os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
import anim.mjcf_char_model as mj, anim.motion_lib as ml
km = mj.MJCFCharModel("cpu"); km.load("data/assets/humanoid/humanoid.xml"); lib = ml.MotionLib("data/datasets/dataset_humanoid_locomotion.yaml", km, "cpu")
L = lib.get_motion_lengths().numpy(); F = int(np.floor(L.max() * 30)) + 1; n = len(L)
P, Q, D = np.zeros((F, n, 15, 3), np.float32), np.zeros((F, n, 15, 4), np.float32), np.ones((F, n), np.int32)
for c in range(n):
    t = torch.arange(int(np.floor(L[c] * 30)) + 1, dtype=torch.float32) / 30.0
    rp, rq, _, _, jq, _ = lib.calc_motion_frame(torch.full((len(t),), c), t); bp, bq = km.forward_kinematics(rp, rq, jq)
    P[:len(t), c], Q[:len(t), c], D[:len(t) - 1, c] = bp.numpy(), bq.numpy(), 0
np.savez(out, n_body_pos=P, n_body_rot=Q, done=D); print("->", out, P.shape)
