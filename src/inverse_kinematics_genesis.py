"""
Inverse Kinematics for Genesis G1 Robot
Damped Least Squares (DLS) + Null-space Optimization
"""

import numpy as np
from dataclasses import dataclass

@dataclass
class IKResult:
    success: bool
    joint_positions: np.ndarray
    position_error: float
    iterations: int

class InverseKinematicsGenesis:
    def __init__(self, model_wrapper, max_iterations=50, tolerance=1e-4, damping=0.015, step_size=0.5):
        self.robot = model_wrapper
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping = damping
        self.step_size = step_size

    def solve_group_with_nullspace(self, group: str, target_pos: np.ndarray, target_rot: np.ndarray = None, preferred_posture: np.ndarray = None, gain_nullspace=0.1):
        """
        Solve IK with secondary objective (null-space optimization).
        Supports 3-DOF (position only) or 6-DOF (position + rotation) IK.
        """
        # Get DOF indices and limits
        indices = self.robot.joint_groups[group]['dof_indices']
        lower, upper = self.robot.get_joint_limits(group)
        n_dofs = len(indices)
        
        # Initial joint positions
        q = self.robot.get_joint_positions(group)
        
        # Determine effector name
        side = group.split('_')[0]
        effector = f"{side}_foot" if "leg" in group else f"{side}_hand"
        link_name = self.robot.END_EFFECTORS[effector]
        
        error = 1.0
        it = 0
        
        while error > self.tolerance and it < self.max_iterations:
            # 1. Forward Kinematics
            pos, rot = self.robot.get_end_effector_pose(effector)
            
            # 2. Compute Task Error
            delta_p = target_pos - pos
            
            if target_rot is not None:
                # 6-DOF IK
                # Rotational error (angular velocity vector)
                R_err = target_rot @ rot.T
                delta_r = np.array([
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1]
                ]) * 0.5
                delta_x = np.concatenate([delta_p, delta_r])
                error = np.linalg.norm(delta_x)
                
                # Full 6-DOF Jacobian
                jacp, jacr = self.robot.get_jacobian(link_name, dofs_idx_local=indices)
                jac = np.vstack([jacp, jacr])
                I_task = np.eye(6)
            else:
                # 3-DOF IK
                delta_x = delta_p
                error = np.linalg.norm(delta_p)
                jac, _ = self.robot.get_jacobian(link_name, dofs_idx_local=indices)
                I_task = np.eye(3)
            
            # 4. Damped Least Squares Pseudo-inverse
            # J# = J^T * (J * J^T + λ^2 * I)^-1
            JJT = jac @ jac.T
            regularized = JJT + (self.damping**2) * I_task
            # Solve the linear system instead of explicitly forming an inverse.
            J_pseudo = np.linalg.solve(regularized, jac).T
            
            # 5. Null-space secondary objective
            dq_task = J_pseudo @ delta_x
            
            dq = dq_task
            if preferred_posture is not None:
                dq_null = gain_nullspace * (preferred_posture - q)
                I_null = np.eye(n_dofs)
                dq_null_proj = (I_null - J_pseudo @ jac) @ dq_null
                dq += dq_null_proj
                
            # Guard the iterative solver from a single large step near a
            # singular configuration.  The bound is per IK iteration.
            if not np.all(np.isfinite(dq)):
                error = np.inf
                break
            dq = np.clip(dq, -0.12, 0.12)

            # 6. Update Joints
            q += self.step_size * dq
            
            # 7. Joint Limits
            q = np.clip(q, lower, upper)

            # Apply to robot for next iteration's FK
            self.robot.set_joint_positions(group, q)
            self.robot.robot.scene.step()
            it += 1
            
        return IKResult(
            success=(error < self.tolerance),
            joint_positions=q,
            position_error=error,
            iterations=it
        )
