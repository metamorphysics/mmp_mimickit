"""Path traces a rollout recorded by tools/video/rollout_deepmimic.py (or tools/video/rollout_amp.py: with MimicKit's red target marker and a
smoothed camera) with TDS' headless CUDA path tracer (pytinypathtracer) on blue marble, with the camera of MimicKit's recorder:
python tools/video/render.py ours.npz out.npz|out.mp4 [frames, e.g. 0,12,24]  (env mmp; .mp4: H.264 at 30 fps, SIZE=WxH)"""
import os, sys, time, numpy as np, mujoco
try:  # TDS' path tracer from Metamorphysics (github.com/bulletphysics/metamorphysics): installed, or its build folder in $METAMORPHYSICS_BUILD
    from metamorphysics import pytinypathtracer as p
except ImportError:
    if not os.environ.get("METAMORPHYSICS_BUILD"): raise SystemExit("needs Metamorphysics' path tracer: install metamorphysics or set METAMORPHYSICS_BUILD to its build folder")
    sys.path.insert(0, os.environ["METAMORPHYSICS_BUILD"]); from metamorphysics import pytinypathtracer as p
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, "..", ".."); m = mujoco.MjModel.from_binary_path(os.path.join(root, "assets", "humanoid_newton.mjb"))
W, H = (int(x) for x in os.environ.get("SIZE", "960x1080").split("x")); SUB = 8  # SUB: path traced frames per video frame (temporal samples of a still pose)
z = np.load(sys.argv[1]); pos, quat = z["pos"], z["quat"]; pick = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(len(pos))
def rotm(q): r = np.zeros(9); mujoco.mju_quat2Mat(r, np.asarray(q, float)); return r.reshape(3, 3)
# Bullet4's marble floor: examples/browser/b4_marble_texture.h (512, seed 42), and the tint, period and coat of addMarbleFloor
def marble(): return np.fromfile(os.path.join(here, "bullet4_marble_512.rgb"), np.uint8).reshape(512, 512, 3)
def capsule(r, h, nu=48, nv=16):  # along z; h = 0: a sphere
    t = np.linspace(0, np.pi / 2, nv); rings = [(np.sin(a), np.cos(a), h) for a in t] + [(np.sin(a), np.cos(a), -h) for a in np.linspace(np.pi / 2, np.pi, nv)]; u = np.linspace(0, 2 * np.pi, nu + 1); V, I = [], []
    for s, c, o in rings: n = np.stack([s * np.cos(u), s * np.sin(u), np.full_like(u, c)], 1); V.append(np.concatenate([n * r + [0, 0, o], np.ones((nu + 1, 1)), n, np.zeros((nu + 1, 2))], 1))
    for i in range(len(rings) - 1):
        for j in range(nu): a, b = i * (nu + 1) + j, (i + 1) * (nu + 1) + j; I += [a, b, a + 1, a + 1, b, b + 1]
    return np.concatenate(V), I
def box(half, bev=0.008, n=6):  # a box with rounded edges: a sphere of radius bev at each corner, hulled along the cube sphere
    V, I = [], []; half = np.asarray(half) - bev; g = np.concatenate([-1 + 0 * np.arange(1), np.linspace(-1, 1, n)[1:-1] * 0, [1]]); t = np.tan(np.linspace(-np.pi / 4, np.pi / 4, 2 * n)); L = len(t)
    for ax in range(3):
        for sg in (-1, 1):
            o = len(V); a, b = (ax + 1) % 3, (ax + 2) % 3
            for i in range(L):
                for j in range(L):
                    d = np.zeros(3); d[ax] = sg; d[a], d[b] = t[i], t[j]; c = np.where(np.arange(3) == ax, sg, np.sign(d)) * half; k = d / np.linalg.norm(d); V.append(np.r_[c + bev * k, 1, k, 0, 0])
            for i in range(L - 1):
                for j in range(L - 1): q = [o + i * L + j, o + (i + 1) * L + j, o + i * L + j + 1, o + (i + 1) * L + j + 1]; I += [q[0], q[1], q[2], q[2], q[1], q[3]] if sg > 0 else [q[0], q[2], q[1], q[2], q[3], q[1]]
    return np.array(V), I
app = p.TinyHeadlessApp(W, H, cuda_device=0); r = app.renderer; v3 = lambda a: p.TinyVector3f(*[float(x) for x in a])
def shape(V, I, tex=-1): return r.register_shape(np.ascontiguousarray(V, np.float32).ravel(), np.asarray(I, np.int32), tex, True)
def inst(s, col): return r.register_graphics_instance(s, v3([0, 0, 0]), p.TinyQuaternionf(0, 0, 0, 1), v3(col), v3([1, 1, 1]), 1.0, True)
tex = marble(); t = r.register_texture(tex.ravel(), tex.shape[1], tex.shape[0], False); B, C = 200.0, 16.0  # (a face of Bullet4's cube spans a quarter of the texture: 2 m checks)
floor = shape(np.array([[x, y, 0, 1, 0, 0, 1, x / C, y / C] for x, y in ((-B, -B), (B, -B), (B, B), (-B, B))]), [0, 1, 2, 0, 2, 3], t); r.set_shape_coat(floor, 0.22, 0.015, 0.65); inst(floor, (0.76, 0.80, 0.86))
METAL = (0.60, 0.62, 0.65); ids, geoms = [], []
for g in range(1, m.ngeom):
    ty, sz = m.geom_type[g], m.geom_size[g]; V, I = capsule(sz[0], sz[1] if ty == 3 else 0.0) if ty in (2, 3) else box(sz[:3])
    s = shape(V, I); r.set_shape_material(s, p.MATERIAL_METAL, 0.10); ids.append(inst(s, METAL)); geoms.append((m.geom_bodyid[g], m.geom_pos[g].copy(), m.geom_quat[g].copy()))
tgt = z["target"] if "target" in z.files else None  # (AMP location: MimicKit's marker, a sphere of 0.1 m on a pole of 2 m)
if tgt is not None:
    for V, I in (capsule(0.1, 0.0), box([0.025, 0.025, 1.0])):
        s_ = shape(V, I); ids.append(inst(s_, (0.8, 0.02, 0.02)))
ids = np.array(ids, np.int32); pt = r.path_tracer
root_xy = pos[:, 1, :2].copy()
if tgt is not None:  # a camera that follows the walking character smoothly (an exponential average of the root, both directions)
    a_ = float(os.environ.get("SMOOTH", "0.94")); cx = root_xy.copy()
    for i in range(1, len(cx)): cx[i] = a_ * cx[i - 1] + (1 - a_) * root_xy[i]
    for i in range(len(cx) - 2, -1, -1): cx[i] = a_ * cx[i + 1] + (1 - a_) * cx[i]
    root_xy = cx
MP4 = sys.argv[2].endswith(".mp4")
if MP4:
    import subprocess
    ff = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", sys.argv[2]], stdin=subprocess.PIPE)
pt.set_default_lights()
cam = p.TinyCamera(); cam.set_camera_up_axis(2); off = np.array([-3.5, -3.5, 1.0]); out = []; t0 = time.time()
def look(eye, at):  # column-major view and projection with ViewerGL's 45 degree vertical field of view
    f = at - eye; f /= np.linalg.norm(f); s = np.cross(f, [0, 0, 1.0]); s /= np.linalg.norm(s); u = np.cross(s, f); V = np.eye(4); V[0, :3], V[1, :3], V[2, :3] = s, u, -f; V[:3, 3] = -V[:3, :3] @ eye
    n, fa, c = 0.05, 200.0, 1 / np.tan(np.radians(22.5)); P = np.zeros((4, 4)); P[0, 0], P[1, 1], P[2, 2], P[2, 3], P[3, 2] = c * H / W, c, (fa + n) / (n - fa), 2 * fa * n / (n - fa), -1; return V, P
r.set_camera(cam); r.update_camera(2)
for q, f in enumerate(pick):
    X, O = [], []
    for b, gp, gq in geoms: x = quat[f, b]; o = np.zeros(4); mujoco.mju_mulQuat(o, x, gq); X.append(pos[f, b] + rotm(x) @ gp); O.append(o[[1, 2, 3, 0]])
    if tgt is not None: X += [[tgt[f, 0], tgt[f, 1], 0.0], [tgt[f, 0], tgt[f, 1], 1.0]]; O += [[0, 0, 0, 1.0]] * 2
    r.write_instance_transforms_to_cpu(ids, np.array(X, np.float32), np.array(O, np.float32)); r.write_transforms(); at = np.array([root_xy[f, 0], root_xy[f, 1], 1.0]); V, P = look(at + off, at)
    r.view_matrix = V.T.ravel().astype(np.float32).tolist(); r.projection_matrix = P.T.ravel().astype(np.float32).tolist()
    for _ in range(SUB if q else 4 * SUB): r.render_scene()
    img = pt.read_pixels()[..., :3]
    if pt.last_error: raise SystemExit(pt.last_error)
    if MP4: ff.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes()); out.append(None)
    else: out.append(img.copy())
if MP4: ff.stdin.close(); ff.wait(); print(f"{len(out)} frames in {time.time() - t0:.1f} s -> {sys.argv[2]}")
else: np.savez(sys.argv[2], frames=np.stack(out)); print(f"{len(out)} frames in {time.time() - t0:.1f} s")
