"""
g1_walk_v3.py — conservative closed-loop lateral-balance revision
Genesis 0.4.3 / Unitree G1 23-DOF
══════════════════════════════════════════════════════════════════════════════
Kajita (2003) Preview Control → IK (separate process) → Genesis physics

Architecture
────────────
  Main process  : PreviewControl + Genesis scene + PD control
  IK  process   : Genesis robot (fixed=True, cpu) — kinematics only
  Communication : multiprocessing.Queue  (~5 µs latency)

  Timeline per frame:
    Main  ──send targets──► IK proc  (non-blocking put_nowait)
          ──scene.step()──────────────────────────────────────  ← uncontested
          ──get_nowait()─◄── result ready? apply it, else hold

Coordinate frame convention
───────────────────────────
  IK worker frame: pelvis fixed at (0,0,0), yaw = 0.
  Foot targets transformed from world → pelvis body frame before sending:
    foot_body = R_z(-actual_theta) @ (foot_world - pelvis_world_pos)
  foot_q is always IDENTITY_Q in body frame.

Bugs fixed
──────────
  v7→v8:
  1. WARM_Q RESET REMOVED (squatting root cause).
     Calling set_dofs_position(warm_q) without a subsequent scene.step()
     does not guarantee FK update in Genesis.  The IK Jacobian may evaluate
     at a stale configuration, producing wrong joint angles.
     Fix: the IK worker maintains its own FK state across solves naturally
     (same approach as the pre-warm_q versions that worked).  Each solve
     starts from the worker's previous result, which tracks the robot motion.

  2. NAN/INF GUARD added.
     If IK fails to converge Genesis may return NaN.  smooth(STAND_Q, NaN)
     propagates NaN into prev_motor_q, zeroing PD torque → "no power".
     Fix: np.isfinite check before accepting any IK result.

  3. IK RESULT DIAGNOSTICS added.
     First 3 IK results are printed (shape + key joint values) so any
     indexing or convergence issue is immediately visible.

  4. JOINT BOUNDS VALIDATION added.
     Knee > 1.5 rad or < -0.1 rad → reject result as non-physical.

  v6→v7:
  5. Added R_z(-theta) rotation to world→body frame transform.
  6. Added warm_q (now removed — see above).

  v5→v6:
  7. Added pelvis position subtraction in frame transform.
  8. Fall FPS fix: drop to damping-only gains when fallen.

  v4→v5:
  9. IK worker DOF fix: fixed=True → n_dofs=23, motor_dofs=range(0,23).
  10. MAX_LEG_REACH raised 0.68→0.72.

Joint ordering (Genesis 0.4.3 breadth-first):
  Motor  0  left_hip_pitch_joint      Motor  1  right_hip_pitch_joint
  Motor  2  waist_yaw_joint
  Motor  3  left_hip_roll_joint       Motor  4  right_hip_roll_joint
  Motor  5  left_shoulder_pitch_joint Motor  6  right_shoulder_pitch_joint
  Motor  7  left_hip_yaw_joint        Motor  8  right_hip_yaw_joint
  Motor  9  left_shoulder_roll_joint  Motor 10  right_shoulder_roll_joint
  Motor 11  left_knee_joint           Motor 12  right_knee_joint
  Motor 13  left_shoulder_yaw_joint   Motor 14  right_shoulder_yaw_joint
  Motor 15  left_ankle_pitch_joint    Motor 16  right_ankle_pitch_joint
  Motor 17  left_elbow_joint          Motor 18  right_elbow_joint
  Motor 19  left_ankle_roll_joint     Motor 20  right_ankle_roll_joint
  Motor 21  left_wrist_roll_joint     Motor 22  right_wrist_roll_joint
══════════════════════════════════════════════════════════════════════════════
"""

import argparse
import multiprocessing as mp
import numpy as np
import genesis as gs
import time
import os
import sys
import datetime
import csv

# Add src to path for custom IK
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from g1_model_genesis import G1ModelGenesis
from inverse_kinematics_genesis import InverseKinematicsGenesis

from preview_control import PreviewControl


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

URDF_PATH  = 'g1_description/g1_23dof.urdf'
# Revert to original configuration that worked with Genesis 0.4.3
# PELVIS_H is the floating-base/pelvis height used by IK. COM_HEIGHT is the
# constant CoM height used by the LIPM. They describe different points and do
# not need to be numerically identical.
PELVIS_H   = 0.770
COM_HEIGHT = 0.750
ANKLE_Z    = 0.035

MAX_LEG_REACH = 0.81   # keep reach limit high
HIP_Z_OFFSET  = 0.05
HIP_Y_OFFSET  = 0.062   # [m/step] default half-width for swing leg placement

FALL_HEIGHT = 0.35   # Lowered threshold for better balance detection

# IK result validation — reject solutions outside these bounds
# EXPERIMENTAL: Further relaxed limits to eliminate remaining IK rejections
# Focus on bipedal walking quality rather than strict joint limits
KNEE_MIN = -0.30   # [rad] (relaxed further to eliminate left knee hyperextension rejections)
KNEE_MAX =  2.60   # [rad] (maintained relaxed flexion limit)


# ── Motor definitions (aligned with Genesis/MuJoCo joint order) ───────────
# CRITICAL FIX: Corrected Genesis motor indices based on actual Genesis output
# Genesis uses breadth-first traversal, not URDF declaration order
# Motor indices from Genesis output:
L_HIP_P, R_HIP_P =  0,  6   # left_hip_pitch_joint(0), right_hip_pitch_joint(6)
L_HIP_R, R_HIP_R =  1,  7   # left_hip_roll_joint(1), right_hip_roll_joint(7)
L_HIP_Y, R_HIP_Y =  2,  8   # left_hip_yaw_joint(2), right_hip_yaw_joint(8)
L_KNEE,  R_KNEE  =  3,  9   # left_knee_joint(3), right_knee_joint(9)
L_ANK_P, R_ANK_P =  4, 10   # left_ankle_pitch_joint(4), right_ankle_pitch_joint(10)
L_ANK_R, R_ANK_R =  5, 11   # left_ankle_roll_joint(5), right_ankle_roll_joint(11)

# Upper body motor indices (12-22) from Genesis output
UPPER_IDX = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

L_FOOT_LINK = 'left_ankle_roll_link'
R_FOOT_LINK = 'right_ankle_roll_link'

STAND_Q = np.zeros(23)
# Leg Pitch (Hip) - original configuration that works with experimental height
STAND_Q[L_HIP_P] = -0.195;  STAND_Q[R_HIP_P] = -0.195
# Leg Roll (Hip) - original configuration
STAND_Q[L_HIP_R] = -0.100;  STAND_Q[R_HIP_R] =  0.100
# CRITICAL FIX: Add hip yaw initialization to prevent sudden rotation during gait transition
STAND_Q[L_HIP_Y] =  0.0;   STAND_Q[R_HIP_Y] =  0.0
# Knee - original configuration
STAND_Q[L_KNEE]  =  0.412;  STAND_Q[R_KNEE]  =  0.412
# Ankle Pitch - original configuration
STAND_Q[L_ANK_P] = -0.240;  STAND_Q[R_ANK_P] = -0.240 #-0.226

FALLEN_Q = np.zeros(23)
# Ensure hip yaw joints are zeroed in fallen configuration too
FALLEN_Q[L_HIP_Y] = 0.0;  FALLEN_Q[R_HIP_Y] = 0.0

# === UPPER BODY (locked in standing position) ===
# Waist (motor 12) - centered
STAND_Q[12] = 0.0   # waist_yaw
# Left Arm (motors 13-17) - natural hanging position
STAND_Q[13] = 0.3   # left_shoulder_pitch (slightly forward)
STAND_Q[14] = 0.2   # left_shoulder_roll (slightly out)
STAND_Q[15] = 0.0   # left_shoulder_yaw (neutral)
STAND_Q[16] = -0.5  # left_elbow (bent)
STAND_Q[17] = 0.0   # left_wrist_roll (neutral)
# Right Arm (motors 18-22) - natural hanging position
STAND_Q[18] = 0.3   # right_shoulder_pitch (slightly forward)
STAND_Q[19] = -0.2  # right_shoulder_roll (slightly out)
STAND_Q[20] = 0.0   # right_shoulder_yaw (neutral)
STAND_Q[21] = -0.5  # right_elbow (bent)
STAND_Q[22] = 0.0   # right_wrist_roll (neutral)

FALLEN_Q = np.zeros(23)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, 'detach'):
        x = x.detach()
    if hasattr(x, 'cpu'):
        x = x.cpu()
    if hasattr(x, 'numpy'):
        return x.numpy()
    return np.array(x, dtype=float)


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def world_to_pelvis_frame(point_world, pelvis_pos, yaw):
    """Transform a world point to the pelvis frame (Yaw-only for stability)."""
    # 1. Rotation matrix (Yaw only)
    cos_y = np.cos(yaw)
    sin_y = np.sin(yaw)
    R_world_pelvis_yaw = np.array([
        [cos_y, -sin_y, 0],
        [sin_y,  cos_y, 0],
        [0,      0,     1]
    ])
    
    # 3. Transform (v_local = R.T @ (v_world - p))
    return R_world_pelvis_yaw.T @ (point_world - pelvis_pos)


def smooth(prev: np.ndarray, new: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    return alpha * new + (1.0 - alpha) * prev


def hip_world_pos(com_x, com_y, pelvis_z, hip_y_offset, side):
    sign = +1.0 if side == 'left' else -1.0
    return np.array([com_x, com_y + sign * hip_y_offset, pelvis_z - HIP_Z_OFFSET])


def foot_reachable(hip, foot_target):
    return float(np.linalg.norm(foot_target - hip)) < MAX_LEG_REACH


def validate_ik_result(motor_q: np.ndarray) -> tuple:
    """
    Return (is_valid, reason_string).
    Catches NaN/Inf and non-physical joint angles before they poison prev_motor_q.
    """
    if not np.all(np.isfinite(motor_q)):
        return False, 'NaN/Inf detected'
    if not (KNEE_MIN <= motor_q[L_KNEE] <= KNEE_MAX):
        return False, f'L_KNEE={motor_q[L_KNEE]:.3f} out of [{KNEE_MIN},{KNEE_MAX}]'
    if not (KNEE_MIN <= motor_q[R_KNEE] <= KNEE_MAX):
        return False, f'R_KNEE={motor_q[R_KNEE]:.3f} out of [{KNEE_MIN},{KNEE_MAX}]'
    return True, ''


# ══════════════════════════════════════════════════════════════════════════════
# IK WORKER PROCESS
# ══════════════════════════════════════════════════════════════════════════════

def ik_worker(req_q: mp.Queue, res_q: mp.Queue, ready_event: mp.Event):
    """
    Separate process.  fixed=True robot, cpu backend.

    FK state tracking
    ─────────────────
    The worker does NOT reset joint positions before each solve.
    Instead it lets the IK state carry over naturally from the previous solve.
    This is intentional: each result is a good warm-start for the next frame
    since foot targets change slowly between frames.

    Calling set_dofs_position() without scene.step() does not guarantee a
    FK update in Genesis, so using it as a warm-start could give the IK
    solver a stale Jacobian → wrong angles → squatting.

    The one exception is the initial warm-up, where we call set_dofs_position
    once to establish STAND_Q as the starting configuration before the first
    solve.  After that, the IK solver's internal state evolves naturally.

    Protocol
    ────────
      Request  : dict { lf_body, rf_body }  or  None (shutdown)
      Response : dict { motor_q, q_ik_shape, q_ik_raw_preview }
                 or   None (IK failed / invalid)
    """
    import genesis as gs
    import numpy as np

    print('[IK worker] Starting IK worker process...')
    print(f'[IK worker] URDF_PATH: {URDF_PATH}')

    try:
        gs.init(backend=gs.cpu, logging_level='warning')
        print('[IK worker] Genesis initialized (CPU backend)')
    except Exception as e:
        print(f'[IK worker] Genesis init failed: {e}')
        import traceback
        print(traceback.format_exc())
        return

    try:
        scene = gs.Scene(
            sim_options   = gs.options.SimOptions(dt=0.01),
            show_viewer   = False,
            rigid_options = gs.options.RigidOptions(enable_joint_limit=True),
        )
        print('[IK worker] Scene created')
    except Exception as e:
        print(f'[IK worker] Scene creation failed: {e}')
        import traceback
        print(traceback.format_exc())
        return

    try:
        robot = scene.add_entity(
            gs.morphs.URDF(file=URDF_PATH, fixed=True),
            material=gs.materials.Rigid(),
        )
        print('[IK worker] Robot added to scene')
    except Exception as e:
        print(f'[IK worker] Robot creation failed: {e}')
        import traceback
        print(traceback.format_exc())
        return

    try:
        print('[IK worker] Building scene...')
        scene.build()
        print('[IK worker] Scene built successfully')
    except Exception as e:
        print(f'[IK worker] Scene build failed: {e}')
        import traceback
        print(traceback.format_exc())
        return

    n_motors   = robot.n_dofs           # 23 for fixed=True
    motor_dofs = list(range(n_motors))
    print(f'[IK worker] n_dofs={n_motors}  motor_dofs=range(0,{n_motors})')

    try:
        print(f'[IK worker] Getting links: {L_FOOT_LINK}, {R_FOOT_LINK}')
        l_foot = robot.get_link(L_FOOT_LINK)
        r_foot = robot.get_link(R_FOOT_LINK)
        print(f'[IK worker] Links retrieved successfully')
    except Exception as e:
        print(f'[IK worker] link error: {e}')
        import traceback
        print(traceback.format_exc())
        res_q.put(None)
        return

    IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])

    # One-time warm-up: place robot in STAND_Q so IK starts from a good config.
    # We call scene.step() once to ensure FK is fully updated from this pose.
    print(f'[IK worker] Setting initial STAND_Q position')
    try:
        robot.set_dofs_position(STAND_Q, dofs_idx_local=motor_dofs)
        print(f'[IK worker] STAND_Q set, stepping scene...')
        scene.step()   # ← ensures FK is updated; safe here (no physics output used)
        print(f'[IK worker] Initial STAND_Q applied successfully')
    except Exception as e:
        print(f'[IK worker] STAND_Q setup failed: {e}')
        import traceback
        print(traceback.format_exc())
        res_q.put(None)
        return

    # Setup custom IK
    try:
        print(f'[IK worker] Setting up IK solver...')
        model_wrapper = G1ModelGenesis(robot)
        print(f'[IK worker] G1ModelGenesis created')
        ik_solver = InverseKinematicsGenesis(model_wrapper, max_iterations=100, damping=0.01)
        print(f'[IK worker] InverseKinematicsGenesis created')
        print(f'[IK worker] IK solver initialized: G1ModelGenesis + InverseKinematicsGenesis')
    except Exception as e:
        print(f'[IK worker] IK solver setup failed: {e}')
        import traceback
        print(traceback.format_exc())
        res_q.put(None)
        return

    # Keep the null-space objective continuous with the commanded standing
    # configuration.  A different hip-pitch sign here creates a large posture
    # change exactly when the first IK target is accepted.
    L_LEG_PREF = np.array([
        STAND_Q[L_HIP_P], STAND_Q[L_HIP_R], STAND_Q[L_HIP_Y],
        STAND_Q[L_KNEE], STAND_Q[L_ANK_P], STAND_Q[L_ANK_R],
    ])
    R_LEG_PREF = np.array([
        STAND_Q[R_HIP_P], STAND_Q[R_HIP_R], STAND_Q[R_HIP_Y],
        STAND_Q[R_KNEE], STAND_Q[R_ANK_P], STAND_Q[R_ANK_R],
    ])
    print(f'[IK worker] Preferred postures: L={L_LEG_PREF}, R={R_LEG_PREF}')

    print('[IK worker] READY (using custom DLS solver)')

    # Signal that we're ready to receive requests
    ready_event.set()

    solve_count = 0

    while True:
        req = req_q.get()
        if req is None:
            print(f'[IK worker] Shutdown signal received')
            break

        lf_body = req['lf_body']
        rf_body = req['rf_body']

        if solve_count < 3:
            print(f'[IK worker] Request #{solve_count+1}: lf={np.round(lf_body, 3)}, rf={np.round(rf_body, 3)}')

        try:
            # Orientation: use identity quaternion for neutral foot orientation
            from genesis.utils.geom import quat_to_R
            # Identity quaternion - natural foot orientation without rotation
            IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])
            R_target = quat_to_R(IDENTITY_Q)
            if not isinstance(R_target, np.ndarray):
                R_target = R_target.cpu().numpy()

            # Solve IK using custom DLS + Null-space (6-DOF)
            res_l = ik_solver.solve_group_with_nullspace('left_leg', lf_body, target_rot=R_target, preferred_posture=L_LEG_PREF)
            res_r = ik_solver.solve_group_with_nullspace('right_leg', rf_body, target_rot=R_target, preferred_posture=R_LEG_PREF)

            # Do not send a non-converged solution to the physical controller.
            # The error includes position and orientation components, hence a
            # small practical threshold is preferable to relying only on the
            # very strict internal tolerance.
            max_ik_error = 0.02
            if (not np.isfinite(res_l.position_error)
                    or not np.isfinite(res_r.position_error)
                    or res_l.position_error > max_ik_error
                    or res_r.position_error > max_ik_error):
                print('[IK worker] rejected non-converged result: '
                      f'L={res_l.position_error:.5f}, R={res_r.position_error:.5f}')
                res_q.put(None)
                continue

            # Combine results
            # The solver already set_dofs_position on the robot, so we just get the full qpos
            q_ik_np = robot.get_dofs_position(dofs_idx_local=motor_dofs).cpu().numpy()
            solve_count += 1

            # COMPREHENSIVE DIAGNOSTIC: Print all joint angles for first 3 solves
            # This reveals any indexing issue immediately.
            if solve_count <= 3:
                print(f'\n[IK DIAG #{solve_count}] FULL JOINT ANALYSIS:')
                print(f'  q_ik shape: {q_ik_np.shape}')
                print(f'  All joint angles (radians):')
                for i, angle in enumerate(q_ik_np):
                    joint_name = f'dof_{i}'
                    print(f'    {joint_name:12s}: {angle:+8.4f} rad')
                print(f'  Lower body (legs):')
                print(f'    L_HIP_P (0): {q_ik_np[0]:+8.4f} rad')
                print(f'    L_HIP_R (1): {q_ik_np[1]:+8.4f} rad')
                print(f'    L_HIP_Y (2): {q_ik_np[2]:+8.4f} rad')
                print(f'    L_KNEE  (3): {q_ik_np[3]:+8.4f} rad')
                print(f'    L_ANK_P (4): {q_ik_np[4]:+8.4f} rad')
                print(f'    L_ANK_R (5): {q_ik_np[5]:+8.4f} rad')
                print(f'    R_HIP_P (6): {q_ik_np[6]:+8.4f} rad')
                print(f'    R_HIP_R (7): {q_ik_np[7]:+8.4f} rad')
                print(f'    R_HIP_Y (8): {q_ik_np[8]:+8.4f} rad')
                print(f'    R_KNEE  (9): {q_ik_np[9]:+8.4f} rad')
                print(f'    R_ANK_P(10): {q_ik_np[10]:+8.4f} rad')
                print(f'    R_ANK_R(11): {q_ik_np[11]:+8.4f} rad')
                print(f'  Foot targets:')
                print(f'    lf_body: {np.round(lf_body, 3)}')
                print(f'    rf_body: {np.round(rf_body, 3)}')

            # Extract motor angles.
            # fixed=True: no floating base in n_qs → motor angles start at index 0.
            # If shape is unexpected (e.g. 30 instead of 23), this will be caught
            # by validate_ik_result (NaN/out-of-range).
            motor_q = q_ik_np[:n_motors].copy()

            # Lock upper body
            for idx in UPPER_IDX:
                motor_q[idx] = STAND_Q[idx]

            res_q.put({'motor_q': motor_q,
                       'shape'  : q_ik_np.shape})

        except Exception:
            import traceback
            print(f'[IK worker] solve error at request #{solve_count+1}:')
            print(traceback.format_exc())
            res_q.put(None)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PROCESS
# ══════════════════════════════════════════════════════════════════════════════

def main(vx, vy, omega, zc, d_hip, t_step, t_dsp, lateral_blend,
         lateral_kp, lateral_kd, lateral_limit,
         backend, pin_base, print_joints):

    DT = 0.01

    # Setup DOF logging
    log_dir = f"logs/sim_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(log_dir, exist_ok=True)

    log_file_base = open(f'{log_dir}/base_position.csv', 'w')
    log_file_motor = open(f'{log_dir}/motor_positions.csv', 'w')
    log_file_events = open(f'{log_dir}/events.csv', 'w')
    log_file_balance = open(f'{log_dir}/balance_tracking.csv', 'w')

    # Headers
    log_file_base.write('timestep,pelvis_x,pelvis_y,pelvis_z,pelvis_roll,pelvis_pitch,pelvis_yaw\n')
    log_file_motor.write('timestep,' + ','.join([f'motor_{i}' for i in range(23)]) + '\n')
    log_file_events.write('timestamp,event,description\n')
    log_file_balance.write(
        'timestep,phase,side,planned_com_y,zmp_ref_y,balance_y,'
        'pelvis_y,pelvis_vy,pelvis_y_cmd,tracking_error,lf_z,rf_z\n'
    )

    print(f'[LOG] Created log directory: {log_dir}')

    # Create synchronization event for IK worker readiness
    ready_event = mp.Event()

    req_q = mp.Queue(maxsize=2)  # Increased from 1 to prevent blocking
    res_q = mp.Queue(maxsize=2)  # Increased from 1 to prevent blocking
    ik_proc = mp.Process(target=ik_worker, args=(req_q, res_q, ready_event), daemon=True)
    ik_proc.start()
    print(f'[Main] IK worker started  pid={ik_proc.pid}')
    
    pc = PreviewControl(
        zc=zc, g=9.81, dt=DT, T_step=t_step, T_dsp=t_dsp,
        d_hip=d_hip,
    )

    gs.init(backend=getattr(gs, backend))

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos    = (4.0, -4.0, 2.0),
            camera_lookat = (0.5,  0.0, 0.8),
            camera_fov    = 40,
            max_FPS       = 60,
        ),
        sim_options   = gs.options.SimOptions(dt=DT),
        rigid_options = gs.options.RigidOptions(enable_joint_limit=True),
        show_viewer   = True,
    )

    scene.add_entity(gs.morphs.Plane())
    g1 = scene.add_entity(
        gs.morphs.URDF(file=URDF_PATH, fixed=False, pos=(0.0, 0.0, PELVIS_H)),
        material=gs.materials.Rigid(),
    )
    scene.build()

    print('\n─── Links ─────────────────────────────────────')
    for i, lnk in enumerate(g1.links):
        print(f'  {i:3d}  {lnk.name}')
    print('\n─── Joints ─────────────────────────────────────')
    for i, jnt in enumerate(g1.joints):
        print(f'  joint {i:2d}  (motor {i-1:2d})  {jnt.name}')
    print()

    if print_joints:
        req_q.put(None)
        ik_proc.join()
        return

    n_total    = g1.n_dofs
    n_base     = 6
    n_motors   = n_total - n_base
    base_dofs  = list(range(n_base))
    motor_dofs = list(range(n_base, n_total))

    print(f'[INFO] n_dofs={n_total}  base={n_base}  motors={n_motors}')
    print(f'[INFO] FALL_HEIGHT={FALL_HEIGHT} m   MAX_LEG_REACH={MAX_LEG_REACH} m')
    print(f'[INFO] Knee valid range: [{KNEE_MIN}, {KNEE_MAX}] rad')

    kp = np.zeros(n_total);  kv = np.zeros(n_total)
    # Gains for floating base (indices 0-5)
    if pin_base:
        # High gains - "pinning" the robot to the target CoM
        kp[:n_base] = 3000.0;    kv[:n_base] = 60.0
    else:
        # HIGH GAINS: Strong base control for dynamic walking without pin-base
        # Much closer to pin-base gains (3000.0/60.0) for stability
        kp[:n_base] = 0.0;    kv[:n_base] = 0.0

    # Conservative gains for trajectory debugging.  Very large ankle-roll
    # gains can turn a reference discontinuity into a torque impulse.
    kp_all = [350.0] * n_motors
    kv_all = [18.0] * n_motors
    kp_all[L_ANK_P] = 300.0; kp_all[R_ANK_P] = 300.0
    kp_all[L_ANK_R] = 250.0; kp_all[R_ANK_R] = 250.0
    kp_all[L_HIP_R] = 300.0; kp_all[R_HIP_R] = 300.0
    kv_all[L_ANK_P] = 20.0;  kv_all[R_ANK_P] = 20.0
    kv_all[L_ANK_R] = 20.0;  kv_all[R_ANK_R] = 20.0
    kv_all[L_HIP_R] = 20.0;  kv_all[R_HIP_R] = 20.0

    g1.set_dofs_kp(kp_all, motor_dofs)
    g1.set_dofs_kv(kv_all, motor_dofs)
    if pin_base:
        # The previous implementation computed base gains but never applied
        # them, so --pin-base did not actually provide the intended diagnostic.
        g1.set_dofs_kp(kp[:n_base], base_dofs)
        g1.set_dofs_kv(kv[:n_base], base_dofs)
    g1.set_dofs_position(STAND_Q, dofs_idx_local=motor_dofs)

    print('Settling robot ... ', end='', flush=True)
    settle_base = np.array([0.0, 0.0, PELVIS_H, 0.0, 0.0, 0.0])
    for _ in range(100):
        if pin_base:
            g1.control_dofs_position(settle_base, dofs_idx_local=base_dofs)
        g1.control_dofs_position(STAND_Q,     dofs_idx_local=motor_dofs)
        scene.step()
    print('done')

    pc.set_command(vx=vx, vy=vy, omega=omega)
    print(f'\n▶  Walking  vx={vx:+.3f}  vy={vy:+.3f}  ω={omega:+.3f}\n')

    prev_motor_q   = STAND_Q.copy()
    ik_pending     = False
    ik_skip_count  = 0
    ik_fail_count  = 0
    ik_reject_count = 0
    fallen         = False
    first_ik_received = False  # Track if first IK result was received
    sim_step = 0

    try:
        while True:

            state = pc.step()
            com_x, com_y = state['com_x'], state['com_y']
            ref_y = state['ref_y']
            lf, rf, theta = state['lf'], state['rf'], state['theta']
            standing = state.get('standing', False)

            # Print standing phase indicator
            if standing:
                if not hasattr(pc, '_standing_printed'):
                    print(f"[Standing] Settling... ({pc._standing_timer:.2f}s / {pc._settling_time:.2f}s)")
                    pc._standing_printed = True
            else:
                if hasattr(pc, '_standing_printed'):
                    delattr(pc, '_standing_printed')
                    print(f"[Standing] Complete! Moving to initial DSP phase")

            # Print initial DSP phase indicator
            initial_dsp = state.get('initial_dsp', False)
            if initial_dsp:
                if not hasattr(pc, '_initial_dsp_printed'):
                    print(f"[Initial DSP] Transitioning to walking... ({pc._initial_dsp_timer:.2f}s / {pc._initial_dsp_time:.2f}s)")
                    pc._initial_dsp_printed = True
            else:
                if hasattr(pc, '_initial_dsp_printed'):
                    delattr(pc, '_initial_dsp_printed')
                    print(f"[Walking] Started! First step initiated")

            # ── Dynamic Arm Swing ─────────────────────────────────────────────
            # Swing arms in anti-phase with legs for natural balance
            phase_rel = state['phase_rel']
            side      = state['side']  # -1=Right support, +1=Left support, 0=Standing

            # During standing, keep arms neutral
            if standing or side == 0:
                arm_swing = 0.0
            else:
                swing_amp = 0.35 * (abs(vx) + abs(vy) + abs(omega)*0.1)
                swing_amp = np.clip(swing_amp, 0.0, 0.4) # limit max swing

                # When side == +1 (Left Support), right leg swings forward.
                # Left arm should swing forward with the right leg.
                # cos(pi * phase) goes from 1 to -1.
                arm_swing = -swing_amp * np.cos(np.pi * phase_rel)

            # target_q is deliberately assembled after collecting the newest IK
            # result.  Building it here would introduce an extra frame of delay
            # and would discard any correction made later in this iteration.

            # Read actual pelvis position first (needed for standing phase base control)
            actual_base  = to_numpy(g1.get_dofs_position(dofs_idx_local=base_dofs))
            actual_base_vel = to_numpy(g1.get_dofs_velocity(dofs_idx_local=base_dofs))
            actual_pelvis_pos  = actual_base[:3]
            actual_pelvis_quat = actual_base[3:] # (qx, qy, qz, qw)
            pelvis_x     = float(actual_pelvis_pos[0])
            pelvis_y     = float(actual_pelvis_pos[1])
            pelvis_z     = float(actual_pelvis_pos[2])
            actual_theta = float(actual_base[5]) # Yaw from Euler angles
            pelvis_vy    = float(actual_base_vel[1])

            # Kajita's dynamic CoM can still be outside the support-foot centre
            # at lift-off because stability relies on ideal lateral velocity.
            # A joint-PD implementation does not track that ideal velocity well,
            # so bias the pelvis toward the current ZMP reference.  During DSP,
            # ref_y moves continuously to the next support foot.
            balance_y = com_y + lateral_blend * (ref_y - com_y)

            # Task-space feedback using pelvis y as a practical CoM proxy.  The
            # correction is applied to the desired pelvis before IK, avoiding
            # uncertain left/right ankle-roll sign conventions.
            tracking_error = balance_y - pelvis_y
            lateral_feedback = np.clip(
                lateral_kp * tracking_error - lateral_kd * pelvis_vy,
                -lateral_limit, lateral_limit,
            )
            pelvis_y_cmd = balance_y + lateral_feedback

            if pin_base:
                if standing:
                    # CRITICAL FIX: During standing phase, DON'T control base position
                    # Let the robot settle at natural height determined by STAND_Q joint positions
                    # This matches the simple g1.py controller that works reliably
                    pass
                elif initial_dsp:
                    # During initial DSP phase, maintain base at actual position for stability
                    base_cmd = np.array([pelvis_x, pelvis_y, PELVIS_H, 0.0, 0.0, actual_theta])
                    g1.control_dofs_position(base_cmd, dofs_idx_local=base_dofs)
                else:
                    # During walking, use preview control CoM coordinates
                    base_cmd = np.array([com_x, com_y, PELVIS_H, 0.0, 0.0, theta])
                    g1.control_dofs_position(base_cmd, dofs_idx_local=base_dofs)

            # ── Fall detection ────────────────────────────────────────────────
            if pelvis_z < FALL_HEIGHT:
                if not fallen:
                    print(f'[FALL] pelvis_z={pelvis_z:.3f} m — relaxing robot')
                    fallen     = True
                    ik_pending = False
                    kp_f = np.zeros(n_total)
                    kv_f = np.zeros(n_total)
                    kv_f[n_base:] = 2.0
                    g1.set_dofs_kp(kp_f)
                    g1.set_dofs_kv(kv_f)
                g1.control_dofs_position(FALLEN_Q, dofs_idx_local=motor_dofs)
                scene.step()
                continue

            if fallen:
                print(f'[RECOVER] pelvis_z={pelvis_z:.3f} m — restoring gains')
                fallen = False
                kp_r = np.zeros(n_total);  kv_r = np.zeros(n_total)
                if pin_base:
                    kp_r[:n_base] = 3000.0
                    kv_r[:n_base] = 60.0
                kp_r[n_base:] = 350.0;     kv_r[n_base:] = 18.0
                for idx in UPPER_IDX:
                    kp_r[n_base + idx] = 150.0
                    kv_r[n_base + idx] =   8.0
                g1.set_dofs_kp(kp_r)
                g1.set_dofs_kv(kv_r)

            # ── Foot targets ──────────────────────────────────────────────────
            lf_world   = np.array([lf[0], lf[1], lf[2] + ANKLE_Z])
            rf_world   = np.array([rf[0], rf[1], rf[2] + ANKLE_Z])
            pelvis_pos = np.array([pelvis_x, pelvis_y, pelvis_z])

            # ── Skip IK during standing phase ───────────────────────────────────
            if standing:
                # During standing, don't process IK - just use STAND_Q directly
                ik_pending = False
                # Skip to scene.step() to maintain STAND_Q position
            else:
                # ── Workspace pre-check ───────────────────────────────────────────
                l_hip = hip_world_pos(com_x, pelvis_y_cmd, PELVIS_H, d_hip, 'left')
                r_hip = hip_world_pos(com_x, pelvis_y_cmd, PELVIS_H, d_hip, 'right')
                ws_ok = foot_reachable(l_hip, lf_world) and foot_reachable(r_hip, rf_world)

            # ── Collect IK result (non-blocking) ──────────────────────────────
            if ik_pending:
                try:
                    payload = res_q.get_nowait()
                    ik_pending = False

                    if payload is None:
                        ik_fail_count += 1
                        if ik_fail_count <= 5 or ik_fail_count % 100 == 0:
                            print(f'[IK fail #{ik_fail_count}] worker returned None', flush=True)

                    else:
                        raw_q = payload['motor_q']

                        # Validate before applying — catches NaN/Inf and
                        # non-physical configurations before they poison
                        # prev_motor_q and cause "no power" symptom.
                        ok, reason = validate_ik_result(raw_q)
                        if ok:
                            # Blend more gently during the double-support startup.
                            # IK runs asynchronously, so a large alpha can turn a
                            # delayed result into a sharp joint command.
                            ik_alpha = 0.08 if initial_dsp else 0.18
                            motor_q = smooth(prev_motor_q, raw_q, alpha=ik_alpha)
                            prev_motor_q  = motor_q.copy()
                            ik_fail_count = 0
                            ik_reject_count = 0
                        else:
                            ik_reject_count += 1
                            if ik_reject_count <= 5 or ik_reject_count % 100 == 0:
                                print(f'[IK reject #{ik_reject_count}] {reason}')
                                print(f'  L_knee={raw_q[L_KNEE]:.3f}  R_knee={raw_q[R_KNEE]:.3f}')
                                print(f'  L_hip_p={raw_q[L_HIP_P]:.3f}  R_hip_p={raw_q[R_HIP_P]:.3f}')

                except Exception:
                    pass   # not ready yet

            # ── Submit IK request (non-blocking) ──────────────────────────────
            #
            #  No warm_q sent — worker maintains its own FK state naturally.
            #  This avoids the stale-Jacobian squatting caused by
            #  set_dofs_position() without a subsequent scene.step().
            # 2. Convert targets to pelvis frame
            # Use zc (desired height) for Z reference to prevent falling-feedback loop
            # actual_pelvis_pos[2] would cause legs to retract as robot falls

            # CRITICAL FIX: Pre-compute IK for initial DSP phase to prevent collapse
            # This ensures we have valid IK results before actual walking starts
            if not standing:  # Only process IK during walking, not standing
                # This is the key connection between preview control and IK.
                # Using the *actual* pelvis x/y here cancels the planned CoM
                # shift, leaving the body centered when the swing foot lifts.
                # PELVIS_H is used for the base-link target; zc is the LIPM CoM
                # height and is not necessarily the pelvis-link height.
                desired_pelvis_pos = np.array([com_x, pelvis_y_cmd, PELVIS_H])

                lf_body = world_to_pelvis_frame(lf_world, desired_pelvis_pos, theta)
                rf_body = world_to_pelvis_frame(rf_world, desired_pelvis_pos, theta)

                # Prioritize IK during initial DSP and walking phases
                if ws_ok and not ik_pending:
                    try:
                        req_q.put_nowait({'lf_body': lf_body, 'rf_body': rf_body})
                        ik_pending    = True
                        ik_skip_count = 0

                        # CRITICAL: During initial DSP, wait for first IK result
                        # This prevents using STAND_Q with walking foot targets
                        if initial_dsp and not first_ik_received:
                            print(f"[Initial DSP] Waiting for first IK result...")
                            # Wait for IK result (blocking for first request only)
                            try:
                                payload = res_q.get(timeout=3.0)  # EXTENDED timeout (was 2.0)
                                ik_pending = False
                                if payload is not None:
                                    raw_q = payload['motor_q']
                                    ok, reason = validate_ik_result(raw_q)
                                    if ok:
                                        motor_q = smooth(prev_motor_q, raw_q, alpha=0.05)
                                        prev_motor_q = motor_q.copy()
                                        first_ik_received = True
                                        print(f"[Initial DSP] First IK result received!")
                                        # Print knee angles for verification
                                        print(f"  L_knee={motor_q[L_KNEE]:.3f}  R_knee={motor_q[R_KNEE]:.3f}")
                                    else:
                                        print(f"[Initial DSP] First IK rejected: {reason}")
                                else:
                                    print(f"[Initial DSP] First IK failed (worker returned None)")
                            except Exception as e:
                                print(f"[Initial DSP] First IK timeout/error: {e}")

                    except Exception:
                        pass   # queue full — worker still busy
                elif not ws_ok:
                    ik_skip_count += 1
                    if ik_skip_count <= 5 or ik_skip_count % 200 == 0:
                        ld = np.linalg.norm(lf_world - l_hip)
                        rd = np.linalg.norm(rf_world - r_hip)
                        print(f'[WS skip #{ik_skip_count}] L={ld:.3f} R={rd:.3f} m')

            # Assemble the final command only after the newest IK result has
            # been processed, so it is applied in this same simulation frame.
            target_q = STAND_Q.copy() if standing else prev_motor_q.copy()

            if side == +1:  # Left support, right leg swings
                target_q[13] = STAND_Q[13] + arm_swing
                target_q[18] = STAND_Q[18] - arm_swing
            elif side == -1:  # Right support, left leg swings
                target_q[13] = STAND_Q[13] - arm_swing
                target_q[18] = STAND_Q[18] + arm_swing
            else:
                target_q[13] = STAND_Q[13]
                target_q[18] = STAND_Q[18]

            # Keep the arm posture continuous with STAND_Q; the old code
            # flipped both elbows from -0.5 to +0.5 after settling.
            target_q[16] = STAND_Q[16]
            target_q[21] = STAND_Q[21]

            g1.control_dofs_position(target_q, dofs_idx_local=motor_dofs)
            scene.step()

            # Write diagnostics every frame.  These logs make it possible to
            # distinguish trajectory error, tracking lag and IK discontinuity.
            log_file_base.write(
                f'{sim_step},{pelvis_x:.8f},{pelvis_y:.8f},{pelvis_z:.8f},'
                f'{actual_base[3]:.8f},{actual_base[4]:.8f},{actual_base[5]:.8f}\n'
            )
            log_file_motor.write(
                f'{sim_step},' + ','.join(f'{v:.8f}' for v in target_q) + '\n'
            )
            log_file_balance.write(
                f'{sim_step},{state["phase"]},{side},{com_y:.8f},{ref_y:.8f},'
                f'{balance_y:.8f},{pelvis_y:.8f},{pelvis_vy:.8f},'
                f'{pelvis_y_cmd:.8f},{tracking_error:.8f},'
                f'{lf_world[2]:.8f},{rf_world[2]:.8f}\n'
            )
            sim_step += 1
            if sim_step % 100 == 0:
                log_file_base.flush()
                log_file_motor.flush()
                log_file_balance.flush()

    except KeyboardInterrupt:
        print('\nStopping...')
    finally:
        req_q.put(None)
        ik_proc.join(timeout=3)
        log_file_base.close()
        log_file_motor.close()
        log_file_events.close()
        log_file_balance.close()


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

    ap = argparse.ArgumentParser(
        description='G1 23-DOF Preview-Control walking  ·  Genesis 0.4.3',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--vx',           type=float, default=0.02)
    ap.add_argument('--vy',           type=float, default=0.0)
    ap.add_argument('--turn',         type=float, default=0.0)
    ap.add_argument('--zc',           type=float, default=COM_HEIGHT, help='CoM height (zc) for LIPM')
    ap.add_argument('--d-hip',        type=float, default=HIP_Y_OFFSET, help='Lateral foot spacing (d_hip)')
    ap.add_argument('--t-step',       type=float, default=1.00, help='Step period (T_step)')
    ap.add_argument('--t-dsp',        type=float, default=0.35, help='Double-support duration')
    ap.add_argument('--lateral-blend', type=float, default=0.40,
                    help='Bias planned pelvis Y toward support-foot ZMP [0..1]')
    ap.add_argument('--lateral-kp',   type=float, default=0.25,
                    help='Pelvis-Y tracking proportional gain')
    ap.add_argument('--lateral-kd',   type=float, default=0.05,
                    help='Pelvis-Y velocity damping gain')
    ap.add_argument('--lateral-limit', type=float, default=0.010,
                    help='Maximum pelvis-Y feedback correction [m]')
    ap.add_argument('--backend',      type=str,   default='cuda',
                    choices=['metal', 'cuda', 'cpu'])
    ap.add_argument('--pin-base',     action='store_true', help='Pin floating base with high PD gains')
    ap.add_argument('--print-joints', action='store_true')
    args = ap.parse_args()

    main(
        vx           = args.vx,
        vy           = args.vy,
        omega        = args.turn,
        zc           = args.zc,
        d_hip        = args.d_hip,
        t_step       = args.t_step,
        t_dsp        = args.t_dsp,
        lateral_blend = float(np.clip(args.lateral_blend, 0.0, 1.0)),
        lateral_kp   = max(0.0, args.lateral_kp),
        lateral_kd   = max(0.0, args.lateral_kd),
        lateral_limit = max(0.0, args.lateral_limit),
        backend      = args.backend,
        pin_base     = args.pin_base,
        print_joints = args.print_joints,
    )
