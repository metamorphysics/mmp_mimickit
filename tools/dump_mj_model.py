"""Compile MimicKit's Newton scene (1 world) and save the MuJoCo model that SolverMuJoCo really steps."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import mmp_abi; MK = mmp_abi.mimickit_dir()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
os.chdir(MK); sys.path.insert(0, os.path.join(MK, "mimickit"))
import numpy as np, yaml, torch, warp as wp
import engines.newton_engine as ne
import envs.env_builder as eb
env = eb.build_env("data/envs/deepmimic_humanoid_env.yaml", "data/engines/newton_engine.yaml", 1, "cuda:0", False)
import mujoco
s = env._engine._solver
os.makedirs(OUT, exist_ok=True)
m = s.mj_model
mujoco.mj_saveModel(m, os.path.join(OUT, "humanoid_newton.mjb"))
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("nq nv nu nbody ngeom njnt nexclude npair", m.nq, m.nv, m.nu, m.nbody, m.ngeom, m.njnt, m.nexclude, m.npair)
o = m.opt
print("opt: dt", o.timestep, "integrator", o.integrator, "cone", o.cone, "impratio", o.impratio, "iters", o.iterations, "ls", o.ls_iterations, "tol", o.tolerance, "ls_tol", o.ls_tolerance, "disable", o.disableflags, "enable", o.enableflags, "solver", o.solver, "gravity", o.gravity)
mo = s.mjw_model.opt
for k in ("timestep","integrator","cone","impratio","impratio_invsqrt","iterations","ls_iterations","tolerance","ls_tolerance","disableflags","enableflags","solver","ls_parallel","jacobian"):
    if hasattr(mo, k):
        v = getattr(mo, k); print("  mjw opt", k, v.numpy() if hasattr(v, "numpy") else v)
for b in range(m.nbody):
    print("body", b, mujoco.mj_id2name(m, 1, b), "parent", m.body_parentid[b], "pos", m.body_pos[b], "quat", m.body_quat[b], "mass %.4f" % m.body_mass[b], "ipos", m.body_ipos[b], "iquat", m.body_iquat[b], "I", m.body_inertia[b], "invw", m.body_invweight0[b])
for j in range(m.njnt):
    a, n = m.jnt_dofadr[j], {0: 6, 1: 3}.get(int(m.jnt_type[j]), 1)
    print("jnt", j, mujoco.mj_id2name(m, 3, j), "type", m.jnt_type[j], "body", m.jnt_bodyid[j], "axis", m.jnt_axis[j], "lim", m.jnt_limited[j], m.jnt_range[j], "stiff", m.jnt_stiffness[j], "actfrc", m.jnt_actfrclimited[j], m.jnt_actfrcrange[j], "solref", m.jnt_solref[j], "solimp", m.jnt_solimp[j], "margin", m.jnt_margin[j], "arm", m.dof_armature[a:a+n], "damp", m.dof_damping[a:a+n], "fric", m.dof_frictionloss[a:a+n], "invw", m.dof_invweight0[a:a+n])
for a in range(m.nu):
    print("act", a, "trntype", m.actuator_trntype[a], "trnid", m.actuator_trnid[a], "dyn", m.actuator_dyntype[a], "gain", m.actuator_gaintype[a], m.actuator_gainprm[a, :3], "bias", m.actuator_biastype[a], m.actuator_biasprm[a, :3], "gear", m.actuator_gear[a], "ctrl", m.actuator_ctrllimited[a], m.actuator_ctrlrange[a], "force", m.actuator_forcelimited[a], m.actuator_forcerange[a])
for g in range(m.ngeom):
    print("geom", g, mujoco.mj_id2name(m, 5, g), "type", m.geom_type[g], "body", m.geom_bodyid[g], "size", m.geom_size[g], "pos", m.geom_pos[g], "quat", m.geom_quat[g], "con", m.geom_contype[g], m.geom_conaffinity[g], "condim", m.geom_condim[g], "prio", m.geom_priority[g], "fric", m.geom_friction[g], "solref", m.geom_solref[g], "solimp", m.geom_solimp[g], "mix", m.geom_solmix[g], "margin", m.geom_margin[g], "gap", m.geom_gap[g])
for i in range(m.nexclude):
    sig = m.exclude_signature[i]; print("exclude", sig >> 16, sig & 0xffff)
mm = s.mjw_model
nx = mm.nxn_geom_pair.numpy() if hasattr(mm, "nxn_geom_pair") else None
if nx is not None: print("nxn pairs", len(nx)); print(nx.tolist())
print("engine lims", env._engine.get_obj_dof_limits(0, 0)); print("gains", env._engine.get_obj_pd_gains(0, 0)); print("eff", env._engine.get_obj_torque_limits(0, 0))
print("action low", env._action_space.low, "\naction high", env._action_space.high)
ml = env._motion_lib
print("motion len", ml._motion_lengths, "frames", ml._motion_num_frames, "fps", ml._motion_fps, "loop", ml._motion_loop_modes, "wrap", ml._motion_wrap_delta)
print("obs", env.get_obs_space().shape, "gravity", env._engine.get_gravity(), "body names", env._engine.get_obj_body_names(0))
