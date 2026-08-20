"""
Unitree G1 Robot Model Wrapper for Genesis
Handles kinematics and Jacobian computations.
"""

import numpy as np
import genesis as gs

class G1ModelGenesis:
    # Joint group definitions (23 DOF version)
    JOINT_GROUPS = {
        'left_leg': [
            'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
            'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint'
        ],
        'right_leg': [
            'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
            'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint'
        ],
        'waist': ['waist_yaw_joint'],
        'left_arm': [
            'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 
            'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint'
        ],
        'right_arm': [
            'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 
            'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint'
        ]
    }

    END_EFFECTORS = {
        'left_foot': 'left_ankle_roll_link',
        'right_foot': 'right_ankle_roll_link',
        'left_hand': 'left_wrist_roll_link',
        'right_hand': 'right_wrist_roll_link'
    }

    def __init__(self, robot_entity):
        """
        Args:
            robot_entity: Genesis entity (gs.Entity)
        """
        self.robot = robot_entity
        self._build_joint_maps()

    def _build_joint_maps(self):
        """Map joint names to Genesis DOF indices."""
        self.joint_name_to_id = {}
        for i, jnt in enumerate(self.robot.joints):
            self.joint_name_to_id[jnt.name] = i

        self.joint_groups = {}
        for group_name, joint_names in self.JOINT_GROUPS.items():
            dof_indices = []
            for name in joint_names:
                try:
                    jnt = self.robot.get_joint(name)
                    # jnt.dof_start is the absolute index of the first DOF of this joint.
                    # In a fixed=True robot in IK worker, this starts at 0.
                    dof_indices.append(jnt.dof_start)
                except Exception:
                    print(f'[G1ModelGenesis] Warning: joint {name} not found')
            
            self.joint_groups[group_name] = {
                'joint_names': joint_names,
                'dof_indices': dof_indices
            }

    def get_joint_positions(self, group: str) -> np.ndarray:
        indices = self.joint_groups[group]['dof_indices']
        return self.robot.get_dofs_position(dofs_idx_local=indices).cpu().numpy()

    def set_joint_positions(self, group: str, positions: np.ndarray):
        indices = self.joint_groups[group]['dof_indices']
        self.robot.set_dofs_position(positions, dofs_idx_local=indices)

    def get_end_effector_pose(self, effector: str):
        link_name = self.END_EFFECTORS[effector]
        link = self.robot.get_link(link_name)
        # Genesis link.get_pos() returns world pos
        pos = link.get_pos().cpu().numpy()
        mat = link.get_quat().cpu().numpy() # quat for now, convert if needed
        # Reference project uses rotation matrix (3x3)
        from genesis.utils.geom import quat_to_R
        rot_mat = quat_to_R(link.get_quat()).cpu().numpy()
        return pos, rot_mat

    def get_jacobian(self, link_name: str, dofs_idx_local=None):
        """
        Returns:
            jacp: Position Jacobian (3 x n_dofs)
            jacr: Rotation Jacobian (3 x n_dofs)
        """
        link = self.robot.get_link(link_name)
        # Genesis get_jacobian returns (6, n_dofs)
        full_jac = self.robot.get_jacobian(link).cpu().numpy()
        if dofs_idx_local is not None:
            full_jac = full_jac[:, dofs_idx_local]
        return full_jac[:3, :], full_jac[3:, :]

    def get_group_jacobian(self, group: str):
        effector = f"{group.split('_')[0]}_{'foot' if 'leg' in group else 'hand'}"
        link_name = self.END_EFFECTORS[effector]
        indices = self.joint_groups[group]['dof_indices']
        return self.get_jacobian(link_name, dofs_idx_local=indices)

    def get_joint_limits(self, group: str):
        indices = self.joint_groups[group]['dof_indices']
        # Extract from robot.joints range
        lower = []
        upper = []
        for idx in indices:
            # joint index = motor index + 1
            jnt = self.robot.joints[idx] # +1 because Genesis joints[0] is the floating base
            lower.append(jnt.dofs_limit[0, 0])
            upper.append(jnt.dofs_limit[0, 1])
        return np.array(lower), np.array(upper)
