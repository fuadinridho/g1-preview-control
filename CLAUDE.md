# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains a bipedal walking controller for the Unitree G1 humanoid robot using **Preview Control** (Kajita 2003) for gait planning and **Genesis Physics** for simulation. The system implements a hierarchical control architecture:

1. **Preview Control** - Generates Center of Mass (CoM) trajectories and footstep planning using Linear Inverted Pendulum Model (LIPM)
2. **Inverse Kinematics (IK)** - Custom Damped Least Squares (DLS) solver with null-space optimization for joint-level control
3. **Genesis Physics** - Rigid body dynamics simulation with PD controllers for motor joints
4. **Multiprocessing Architecture** - IK runs in separate process for performance, communicating via queues

The main entry point is `g1_walk.py` which coordinates walking simulation with real-time visualization.

## Core Architecture

### Control Pipeline (per frame)
```
PreviewControl.step() → [CoM, foot_targets]
                      ↓
Frame transform (world→pelvis)
                      ↓
IK worker (separate process) → [joint_angles]
                      ↓
PD controller → motor torques
                      ↓
Genesis physics step
```

### Key Design Patterns

**Multiprocessing IK:** The IK solver runs in a separate process (`ik_worker`) to avoid blocking physics simulation. Communication uses non-blocking queues with ~5µs latency. The worker maintains its own FK state across solves for warm-starting.

**Frame Transform Convention:** Foot targets are transformed from world coordinates to pelvis body frame before sending to IK: `foot_body = R_z(-actual_theta) @ (foot_world - pelvis_world_pos)`. This prevents coordinate drift and keeps IK in a stable frame.

**Validation Pipeline:** IK results pass through multiple checks before being applied:
1. NaN/Inf detection
2. Joint bounds validation (knee: -0.1 to 2.2 rad)
3. Conservative smoothing (α=0.4) to prevent jerks
Rejected results keep previous motor positions, preventing "no power" failures.

## File Structure

### Core Control Files
- `preview_control.py` - Preview control implementation (Kajita 2003). Contains `PreviewControl` class for CoM trajectory generation and footstep planning.
- `g1_walk.py` - Main walking controller. Integrates preview control, IK, and Genesis physics. Contains `ik_worker()` process and `main()` control loop.
- `g1.py` - Simple standing controller (PD control only, no walking)

### Custom IK Implementation
- `src/g1_model_genesis.py` - Robot model wrapper for Genesis. Handles kinematics and Jacobian computations with joint group definitions.
- `src/inverse_kinematics_genesis.py` - DLS IK solver with null-space optimization. Supports 3-DOF (position) and 6-DOF (position+rotation) IK.

### Robot Description
- `g1_description/g1_23dof.urdf` - Primary URDF used (23 degrees of freedom: 6 per leg × 2, waist, 5 per arm × 2). Contains joint definitions, limits, and mesh references.

## Running Simulations

### Basic Walking
```bash
python g1_walk.py --vx 0.1 --vy 0.0 --turn 0.0
```
Key parameters:
- `--vx`: Forward velocity (m/s), default 0.1
- `--vy`: Lateral velocity (m/s), default 0.0
- `--turn`: Turning rate (rad/s), default 0.0
- `--pin-base`: Pin floating base with high PD gains (debugging mode)
- `--backend`: Graphics backend (metal/cuda/cpu), default metal

### Visualization Only (Preview Control)
```bash
python preview_control.py --static --t-sim 12
```
Generates 2D/3D trajectory plots showing CoM, ZMP, and foot positions during walking.

### Joint Debugging
```bash
python g1_walk.py --print-joints
```
Prints joint/link mappings for debugging URDF indexing issues.

## Important Constants

**Physical Parameters:**
- `PELVIS_H = 0.770` m - Pelvis height for initialization
- `COM_HEIGHT = 0.720` m - CoM height for LIPM
- `ANKLE_Z = 0.035` m - Ankle vertical offset from sole
- `MAX_LEG_REACH = 0.81` m - Workspace limit for IK

**Gait Parameters:**
- `T_step = 0.45` s - Step period
- `T_dsp = 0.05` s - Double support phase duration
- `d_hip = 0.062` m - Lateral hip offset (default half foot spacing)

**Joint Indexing (Genesis breadth-first order):**
- Leg joints: `0,1 (hip_pitch)`, `3,4 (hip_roll)`, `7,8 (hip_yaw)`, `11,12 (knee)`, `15,16 (ankle_pitch)`, `19,20 (ankle_roll)`
- Upper body: `2 (waist)`, `5,6 (shoulder_pitch)`, `9,10 (shoulder_roll)`, `13,14 (shoulder_yaw)`, `17,18 (elbow)`, `21,22 (wrist)`

## Common Issues

**IK "No Power" Symptom:** If robot appears to lose torque, check for:
- NaN values in IK results (add `np.isfinite` checks)
- Knee angles exceeding physical bounds (should be 0.3-1.5 rad during walking)
- Stale FK state in IK worker (ensure `scene.step()` after `set_dofs_position`)

**Squatting Behavior:** Caused by inconsistent warm-starting between IK solves. The worker should maintain FK state naturally rather than resetting positions each solve.

**Coordinate Frame Drift:** Ensure world→pelvis transform uses pelvis position AND yaw. Missing rotation component causes foot targets to drift as robot turns.

## Testing and Validation

The codebase includes extensive validation built into the main loop:
- `validate_ik_result()` - Checks joint angles before applying
- `foot_reachable()` - Pre-validates workspace limits before IK requests
- Fall detection at `FALL_HEIGHT = 0.40` m
- IK diagnostics for first 3 solves to catch indexing issues early

When modifying IK or control parameters, monitor:
1. IK failure/reject counts (printed every 100 failures)
2. Joint angle ranges (knees should stay within bounds)
3. CoM height drift (should stay near `COM_HEIGHT`)
4. Frame rate consistency (target 60 FPS)
