# G1 Preview Control Walking Controller

A bipedal walking controller for the Unitree G1 humanoid robot using **Preview Control** (Kajita 2003) for gait planning and **Genesis Physics** for simulation.

## Overview

This project implements a hierarchical control architecture for humanoid robot walking:

1. **Preview Control** - Generates Center of Mass (CoM) trajectories and footstep planning using Linear Inverted Pendulum Model (LIPM)
2. **Inverse Kinematics (IK)** - Custom Damped Least Squares (DLS) solver with null-space optimization for joint-level control
3. **Genesis Physics** - Rigid body dynamics simulation with PD controllers for motor joints
4. **Multiprocessing Architecture** - IK runs in separate process for performance, communicating via queues

## Requirements

### Python Version
- **Python 3.8+** (Recommended: Python 3.9 or 3.10)

### Core Dependencies

**Genesis Physics Simulator**
- **Genesis 0.4.3** (Required - specifically tested with this version)
- Installation: `pip install genesis-world==0.4.3`

**Python Packages**
- `numpy>=1.20.0` - Numerical computations and array operations
- `scipy>=1.7.0` - Linear algebra operations for preview control
- `matplotlib>=3.4.0` - Visualization and trajectory plotting

### Installation

1. **Create a conda environment** (recommended):
```bash
conda create -n Genesis python=3.9
conda activate Genesis
```

2. **Install Genesis Physics**:
```bash
pip install genesis-world==0.4.3
```

3. **Install other dependencies**:
```bash
pip install numpy scipy matplotlib
```

## Project Structure

```
g1_preview_control/
├── g1_walk.py                    # Main walking controller (primary entry point)
├── preview_control.py            # Preview control implementation
├── g1.py                        # Simple standing controller
├── g1_description/
│   └── g1_23dof.urdf           # Robot URDF file (23 DOF)
└── src/
    ├── g1_model_genesis.py      # Robot model wrapper
    └── inverse_kinematics_genesis.py  # Custom IK solver
```

## Usage

### Basic Walking Command

```bash
python g1_walk.py --backend cuda --vx 0.15 --t-step 1.00 --t-dsp 0.35 --lateral-blend 0.25 --lateral-kp 0.50 --lateral-kd 0.05 --lateral-limit 0.005 --pin-base
```

### Command Parameters

**Velocity Commands:**
- `--vx` : Forward velocity in m/s (default: 0.02)
- `--vy` : Lateral velocity in m/s (default: 0.0)
- `--turn` : Turning rate in rad/s (default: 0.0)

**Gait Parameters:**
- `--t-step` : Step period in seconds (default: 1.00)
- `--t-dsp` : Double support phase duration in seconds (default: 0.35)
- `--d-hip` : Lateral hip offset/foot spacing in meters (default: 0.062)

**Balance Control:**
- `--lateral-blend` : Bias pelvis toward support-foot ZMP [0-1] (default: 0.40)
- `--lateral-kp` : Pelvis-Y tracking proportional gain (default: 0.25)
- `--lateral-kd` : Pelvis-Y velocity damping gain (default: 0.05)
- `--lateral-limit` : Maximum pelvis-Y feedback correction in meters (default: 0.010)

**Technical Parameters:**
- `--zc` : CoM height for LIPM in meters (default: 0.750)
- `--backend` : Graphics backend - choices: metal, cuda, cpu (default: cuda)
- `--pin-base` : Pin floating base with high PD gains (debugging mode)
- `--print-joints` : Print joint/link mappings and exit

### Example Commands

**Slow forward walking:**
```bash
python g1_walk.py --vx 0.1 --backend cuda
```

**Fast walking with stability adjustments:**
```bash
python g1_walk.py --backend cuda --vx 0.15 --t-step 1.00 --t-dsp 0.35 --lateral-blend 0.25 --lateral-kp 0.50 --lateral-kd 0.05 --lateral-limit 0.005 --pin-base
```

**Lateral walking:**
```bash
python g1_walk.py --vy 0.1 --backend cuda
```

**Turning in place:**
```bash
python g1_walk.py --turn 0.3 --backend cuda
```

**Debugging with pinned base:**
```bash
python g1_walk.py --vx 0.1 --pin-base --backend cuda
```

**Visualization only (Preview Control):**
```bash
python preview_control.py --static --t-sim 12
```

## Control Architecture

### Per-Frame Pipeline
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

### Key Features

**Multiprocessing IK**
- IK solver runs in separate process (`ik_worker`) for performance
- Non-blocking queue communication with ~5µs latency
- Worker maintains FK state across solves for warm-starting

**Frame Transform Convention**
- Foot targets transformed from world coordinates to pelvis body frame
- Uses position AND yaw: `foot_body = R_z(-actual_theta) @ (foot_world - pelvis_world_pos)`
- Prevents coordinate drift and keeps IK in stable frame

**Validation Pipeline**
- NaN/Inf detection
- Joint bounds validation (knees: -0.3 to 2.6 rad)
- Conservative smoothing (α=0.4) to prevent jerks
- Rejected results keep previous motor positions

## Important Constants

**Physical Parameters:**
- Pelvis height (`PELVIS_H`): 0.770 m
- CoM height (`COM_HEIGHT`): 0.750 m
- Ankle offset (`ANKLE_Z`): 0.035 m
- Maximum leg reach (`MAX_LEG_REACH`): 0.81 m

**Gait Parameters:**
- Step period (`T_step`): 0.45-1.00 s
- Double support phase (`T_dsp`): 0.05-0.35 s
- Lateral hip offset (`d_hip`): 0.062 m

## Troubleshooting

**Common Issues:**

1. **"No Power" Symptom:** Robot appears to lose torque
   - Check for NaN values in IK results
   - Verify knee angles are within physical bounds
   - Ensure FK state in IK worker is updating properly

2. **Squatting Behavior:** Robot slowly crouches during walking
   - Caused by inconsistent warm-starting between IK solves
   - Worker should maintain FK state naturally rather than resetting

3. **Coordinate Frame Drift:** Foot targets drift as robot turns
   - Ensure world→pelvis transform uses pelvis position AND yaw
   - Missing rotation component causes drift

4. **Installation Issues:** Genesis installation fails
   - Ensure you're using Python 3.8+
   - Try installing in a fresh conda environment
   - Verify CUDA availability if using `--backend cuda`

## Performance Monitoring

When modifying parameters, monitor:
- IK failure/reject counts (printed every 100 failures)
- Joint angle ranges (knees should stay within bounds)
- CoM height drift (should stay near `COM_HEIGHT`)
- Frame rate consistency (target 60 FPS)

## Logging

The system automatically creates detailed logs in the `logs/` directory:
- `base_position.csv` - Pelvis position and orientation
- `motor_positions.csv` - All joint angles over time
- `balance_tracking.csv` - Balance control metrics
- `events.csv` - Important events during simulation

## Technical Details

**Joint Ordering (Genesis breadth-first):**
- Legs: `0,1 (hip_pitch)`, `3,4 (hip_roll)`, `7,8 (hip_yaw)`, `11,12 (knee)`, `15,16 (ankle_pitch)`, `19,20 (ankle_roll)`
- Upper body: `2 (waist)`, `5,6 (shoulder_pitch)`, `9,10 (shoulder_roll)`, `13,14 (shoulder_yaw)`, `17,18 (elbow)`, `21,22 (wrist)`

## Citation

This implementation is based on:
- **Kajita et al. (2003)** - "Biped walking pattern generation based on real-time preview control"
- **Genesis Physics Simulator** - Modern rigid body dynamics simulation

## License

Please refer to the Genesis Physics license and Unitree G1 robot description license terms.