"""Foot slip: the horizontal speed of a foot while it is on the ground (its sole within 2 cm of the floor, from the foot box's
lowest corner). For a recorded rollout (tools/record_amp_ours.py: pos, quat of every body at 30 Hz), MimicKit's recordings
(tools/record_amp.py --bodies: body positions and rotations) and the motion data (the tables, 240 Hz).
    python tools/foot_slip.py [rollout.npz ...] [--mimickit rec.npz ...] [--demo]      (env mmp)"""
import argparse, os, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, "..")
FOOT_POS, FOOT_HALF = np.array([0.045, 0.0, -0.0225]), np.array([0.0885, 0.045, 0.0275])  # the foot box in the foot's frame
CORNERS = FOOT_POS + FOOT_HALF * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def rotm(q):  # (..., 4) wxyz -> (..., 3, 3)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def slip(p, q, hz, contact=0.02):
    """p (frames, 3) foot body positions, q (frames, 4) wxyz: in frames where the foot touches (its lowest corner within
    `contact` of the floor, then and before), the horizontal speed (m/s) of that lowest corner: a foot that rolls over an
    edge or a corner without slipping has none."""
    R = rotm(q); c = p[:, None] + np.einsum("fij,kj->fki", R, CORNERS); k = c[..., 2].argmin(1); low = c[np.arange(len(c)), k, 2]
    i = np.arange(len(c) - 1); d = c[i + 1, k[i], :2] - c[i, k[i], :2]; v = np.linalg.norm(d, axis=1) * hz
    on = (low[1:] < contact) & (low[:-1] < contact)
    return v[on], on.mean()


def report(name, speeds, frac):
    s = np.concatenate(speeds); f = float(np.mean(frac))
    print(f"{name:40s} on the ground {100 * f:5.1f} % of the time; sole speed there: median {np.median(s):.3f} m/s, mean {s.mean():.3f}, "
          f"p90 {np.percentile(s, 90):.3f}; time faster than 0.1 m/s {100 * (s > 0.1).mean():5.1f} %, faster than 0.3 m/s {100 * (s > 0.3).mean():5.1f} %")


def main():
    a = argparse.ArgumentParser(); a.add_argument("rollouts", nargs="*"); a.add_argument("--mimickit", nargs="*", default=[]); a.add_argument("--demo", action="store_true"); a = a.parse_args()
    FEET = (11, 14)  # body indices in the model (right_foot, left_foot); MimicKit's body order: 11, 14 too (pelvis 0 there, world 0 here: see below)
    for f in a.rollouts:
        z = np.load(f); sp, fr = [], []
        for b in (12, 15):  # (humanoid_newton.mjb: world 0, pelvis 1, ..., right_foot 12, left_foot 15)
            s, o = slip(z["pos"][:, b], z["quat"][:, b], 30.0); sp.append(s); fr.append(o)
        report(os.path.basename(f), sp, fr)
    for f in a.mimickit:  # (MimicKit recordings, tools/record_amp.py; or the motion data, tools/record_amp_demo_feet.py: one clip a column)
        z = np.load(f); bp, br = z["n_body_pos"], z["n_body_rot"]; dn = z["done"] != 0; sp, fr = [], []
        for w in range(bp.shape[1]):
            seg = np.split(np.arange(bp.shape[0]), np.flatnonzero(dn[:, w]) + 1)
            for idx in seg:
                if len(idx) < 3: continue
                for b in FEET:
                    s, o = slip(bp[idx, w, b], br[idx, w, b][..., [3, 0, 1, 2]], 30.0); sp.append(s); fr.append(o)
        report(os.path.basename(f) + " (MimicKit)", sp, fr)
    if a.demo:  # the motion data: key bodies' positions in the tables (feet: keys 3, 4), rotations not stored -> the sole's centre
        t = np.load(os.path.join(root, "assets", "amp_locomotion_tables.npz")); F = t["frame"]; sub = int(t["sub"]); pre = 9 * sub; sp, fr = [], []
        for c in range(len(t["start"])):
            rows = F[t["start"][c] + pre:t["start"][c] + pre + t["count"][c]]
            for k in (3, 4):
                p = rows[:, :3] + rows[:, 93 + 3 * k:96 + 3 * k]; v = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * 30.0 * sub
                on = (p[1:, 2] < 0.07) & (p[:-1, 2] < 0.07); sp.append(v[on]); fr.append(on.mean())
        report("motion data (foot origin below 7 cm)", sp, fr)


if __name__ == "__main__":
    main()
