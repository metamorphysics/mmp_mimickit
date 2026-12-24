"""The C side of this repository from Python (ctypes and numpy only): the library built by CMake (src/ and the mmp_ppo learner
of third_party/bullet4), mirrors of mmp_ppo.h's structs, flat parameter layouts, and where MimicKit is."""
import ctypes as C, glob, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
H7 = C.c_int * 7


def library_path():
    """build/ (or build/Release, build/Debug with multi-config generators): libmmp_mimickit.so, or mmp_mimickit.dll on Windows."""
    name = "mmp_mimickit.dll" if os.name == "nt" else "libmmp_mimickit.so"
    hits = [p for d in ("build", os.path.join("build", "Release"), os.path.join("build", "RelWithDebInfo")) for p in glob.glob(os.path.join(ROOT, d, name))]
    if not hits:
        raise SystemExit(f"{name} not found: cmake -B build && cmake --build build --config Release")
    return hits[0]


def cuda_driver():
    """The CUDA driver (for copying device buffers to the host in tools)."""
    return C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


def mimickit_dir():
    """MimicKit (github.com/xbpeng/MimicKit, with its data): $MIMICKIT_DIR, else a MimicKit folder next to this repository."""
    d = os.environ.get("MIMICKIT_DIR") or os.path.join(ROOT, "..", "MimicKit")
    if not os.path.isdir(os.path.join(d, "mimickit")):
        raise SystemExit("MimicKit not found: set MIMICKIT_DIR to a MimicKit checkout with its data (github.com/xbpeng/MimicKit)")
    return os.path.abspath(d)


def use_mimickit():
    """Imports MimicKit's modules as MimicKit's own run.py does (from inside its folder); returns its folder."""
    d = mimickit_dir()
    os.chdir(d)
    sys.path.insert(0, os.path.join(d, "mimickit"))
    return d


class Cfg(C.Structure):  # MmpPpoConfig
    _fields_ = [(k, C.c_int) for k in ("num_envs", "num_steps_per_env", "obs_actor_dim", "obs_critic_dim", "act_dim", "num_actor_hidden")] + \
        [("actor_hidden", H7), ("num_critic_hidden", C.c_int), ("critic_hidden", H7)] + \
        [(k, C.c_int) for k in ("epochs", "minibatches", "clipped_value", "adaptive_lr", "tf32", "gemm_api", "streams", "epi", "bf16", "obs_norm_mode", "std_mode")] + \
        [(k, C.c_float) for k in ("clip_param", "gamma", "lam", "value_loss_coef", "entropy_coef", "learning_rate", "max_grad_norm", "desired_kl", "std_min", "std_max",
                                  "obs_clip", "min_lr", "max_lr")]


class Cur(C.Structure):  # MmpPpoCurriculum
    _fields_ = [("imitation_mode", C.c_int), ("labels", C.c_void_p), ("labels_stride", C.c_int), ("critic_warmup_iters", C.c_int), ("lr_decay_iters", C.c_int),
                ("critic_lr", C.c_float), ("bounds_coef", C.c_float), ("ordered_minibatches", C.c_int), ("value_moments", C.c_void_p), ("bounds_limit", C.c_float)]


class AmpCfg(C.Structure):  # MmpPpoAmpConfig
    _fields_ = [("obs_dim", C.c_int), ("num_hidden", C.c_int), ("hidden", H7), ("minibatches", C.c_int), ("epochs", C.c_int), ("optimizer", C.c_int),
                ("learning_rate", C.c_float), ("weight_decay", C.c_float), ("grad_penalty", C.c_float), ("gp_agent", C.c_int), ("logit_reg", C.c_float),
                ("reward_scale", C.c_float), ("task_weight", C.c_float), ("disc_weight", C.c_float), ("obs_clip", C.c_float), ("norm_samples", C.c_double),
                ("replay_size", C.c_int), ("replay_samples", C.c_int)]


_lib = None


def lib():
    """The library, its mmp_ppo_* (learner), mt_* (DeepMimic trainer), at_* (AMP trainer) and amp_* (AMP task) entry points declared."""
    global _lib
    if _lib is None:
        L = C.CDLL(library_path()); P, I = C.c_void_p, C.c_int
        for f, r, a in (("mmp_ppo_destroy", None, [P]), ("mmp_ppo_set_curriculum", I, [P, P]), ("mmp_ppo_set_mode", I, [P, I, I]), ("mmp_ppo_num_params", I, [P]),
                        ("mmp_ppo_layout", I, [P, P]), ("mmp_ppo_set_params", I, [P, P]), ("mmp_ppo_get_params", I, [P, P]), ("mmp_ppo_get_optim", I, [P, P, P, P]),
                        ("mmp_ppo_set_optim", I, [P, P, P, P]), ("mmp_ppo_get_norm", I, [P, P, P]), ("mmp_ppo_set_norm", I, [P, P, P]), ("mmp_ppo_stats_ptr", P, [P]),
                        ("mmp_ppo_ep_ptr", P, [P]), ("mmp_ppo_begin_iter", I, [P, P]), ("mmp_ppo_act", I, [P, I, P]), ("mmp_ppo_process", I, [P, I, P]),
                        ("mmp_ppo_returns", I, [P, P]), ("mmp_ppo_update", I, [P, P]), ("mmp_ppo_read_buf", C.c_longlong, [P, I, P]), ("mmp_ppo_plans", I, [P, P, I]),
                        ("mmp_ppo_create_cfg", P, [P, C.c_ulonglong, P, P, P, P, P]),
                        ("mmp_ppo_amp_default", AmpCfg, []), ("mmp_ppo_set_amp", I, [P, P, P]), ("mmp_ppo_amp_demo_ptr", P, [P]), ("mmp_ppo_amp_stats_ptr", P, [P]),
                        ("mmp_ppo_amp_num_params", I, [P]), ("mmp_ppo_amp_layout", I, [P, P]), ("mmp_ppo_amp_get_params", I, [P, P]), ("mmp_ppo_amp_set_params", I, [P, P]),
                        ("mmp_ppo_amp_get_optim", I, [P, P, P, P]), ("mmp_ppo_amp_set_optim", I, [P, P, P, P]), ("mmp_ppo_amp_get_norm", I, [P, P, P, P]),
                        ("mmp_ppo_amp_set_norm", I, [P, P, P, P]), ("mmp_ppo_amp_copy_data", I, [P, P]),
                        # the DeepMimic trainer (src/mimic_train.cu)
                        ("mt_create", P, [P] * 5 + [I, I, P, C.c_uint, P]), ("mt_destroy", None, [P]), ("mt_listed", I, [P, P]), ("mt_copy_env", I, [P, P]),
                        ("mt_ppo", P, [P]), ("mt_env", P, [P]), ("mt_reset", I, [P, C.c_uint, I, I]), ("mt_eager", I, [P, I, I]), ("mt_capture", I, [P, I, I, I]),
                        ("mt_run", I, [P, I, I]), ("mt_sync", I, [P]), ("mt_log", I, [P, P, I]), ("mt_eval_read", I, [P, P]),
                        # the AMP trainer (src/amp_train.cu) and task (src/amp_step.cu)
                        ("at_create", P, [P, P, P, P, I, P, P, P, I, I, P, C.c_uint]), ("at_destroy", None, [P]), ("at_ppo", P, [P]), ("at_env", P, [P]),
                        ("at_reset", I, [P, C.c_uint, I, I]), ("at_eager", I, [P, I, I]), ("at_capture", I, [P, I, I, I]), ("at_nodes", I, [P, I]), ("at_run", I, [P, I, I]),
                        ("at_sync", I, [P]), ("at_log", I, [P, P, I]), ("at_listed", I, [P, P]), ("at_copy_env", I, [P, P]), ("at_eval_read", I, [P, P]),
                        ("amp_step", I, [P, I, I, P]), ("amp_reset", I, [P, C.c_uint, I, I, P]), ("amp_demo", I, [P, P, I, P]), ("amp_observe", I, [P, P]), ("amp_push", I, [P, P])):
            if hasattr(L, f):
                g = getattr(L, f); g.restype, g.argtypes = r, a
        _lib = L
    return _lib


def ptr(a): return a.ctypes.data_as(C.c_void_p)


class Layout:
    """A flat parameter array of MLPs: per layer W (in, out) and b at the given offsets."""
    def __init__(self, offsets, sizes):  # sizes: per network its layer widths
        self.off, self.sizes = list(offsets), sizes

    def split(self, v):
        out, q = [], 0
        for s in self.sizes:
            net = []
            for i in range(len(s) - 1):
                o, b = self.off[q], self.off[q + 1]
                net.append((v[o:o + s[i] * s[i + 1]].reshape(s[i], s[i + 1]).copy(), v[b:b + s[i + 1]].copy())); q += 2
            out.append(net)
        return out

    def flat(self, nets, n):
        v, q = np.zeros(n, np.float32), 0
        for net in nets:
            for W, b in net:
                v[self.off[q]:self.off[q] + W.size] = W.ravel(); v[self.off[q + 1]:self.off[q + 1] + b.size] = b; q += 2
        return v


def widen(old, new, weights):
    """An MLP (or its optimizer's moments) inside a wider one: new units keep their own incoming and get zero outgoing weights,
    so a ReLU MLP computes the same function (the network curriculum)."""
    out = []
    for (W, b), (Wn, bn) in zip(old, new):
        X, y = (Wn.copy(), bn.copy()) if weights else (np.zeros_like(Wn), np.zeros_like(bn)); r, c = W.shape
        if weights: X[r:, :c] = 0
        X[:r, :c] = W; y[:c] = b; out.append((X, y))
    return out
