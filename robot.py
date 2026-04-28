"""
robot.py - 4-Link Planar Robot Arm Model

Defines the kinematics (forward and inverse) for a planar robot
with 4 revolute joints.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class RobotConfig:
    """Configuration for a 4-link planar robot arm."""
    link_lengths: List[float] = field(default_factory=lambda: [2.0, 1.5, 1.0, 0.5])
    joint_limits: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (-np.pi, np.pi),
            (-np.pi, np.pi),
            (-np.pi, np.pi),
            (-np.pi, np.pi),
        ]
    )
    base_position: Tuple[float, float] = (0.0, 0.0)


class PlanarRobot4Link:
    """
    A 4-link planar robot arm with revolute joints.

    The robot operates in 2D space. Each joint angle is measured
    relative to the previous link (local frame).
    """

    def __init__(self, config: Optional[RobotConfig] = None):
        self.config = config or RobotConfig()
        self.link_lengths = np.array(self.config.link_lengths)
        self.joint_limits = self.config.joint_limits
        self.base = np.array(self.config.base_position)
        self.n_links = 4

        # Current joint angles (radians)
        self.joint_angles = np.zeros(self.n_links)

    @property
    def max_reach(self) -> float:
        """Maximum reachable distance from the base."""
        return float(np.sum(self.link_lengths))

    def forward_kinematics(self, angles: np.ndarray) -> List[np.ndarray]:
        """
        Compute forward kinematics.

        Parameters
        ----------
        angles : np.ndarray
            Joint angles in radians (shape: (4,)).

        Returns
        -------
        List[np.ndarray]
            Positions of each joint and the end-effector.
            positions[0] = base, positions[-1] = end-effector.
        """
        positions = [self.base.copy()]
        cumulative_angle = 0.0

        for i in range(self.n_links):
            cumulative_angle += angles[i]
            x = positions[-1][0] + self.link_lengths[i] * np.cos(cumulative_angle)
            y = positions[-1][1] + self.link_lengths[i] * np.sin(cumulative_angle)
            positions.append(np.array([x, y]))

        return positions

    def end_effector_position(self, angles: np.ndarray) -> np.ndarray:
        """Get only the end-effector position."""
        positions = self.forward_kinematics(angles)
        return positions[-1]

    def jacobian(self, angles: np.ndarray) -> np.ndarray:
        """
        Compute the Jacobian matrix for the 4-link arm.

        For a planar robot, the Jacobian maps joint velocities
        to end-effector velocity (dx/dt, dy/dt).

        Parameters
        ----------
        angles : np.ndarray
            Current joint angles (shape: (4,)).

        Returns
        -------
        np.ndarray
            Jacobian matrix (shape: (2, 4)).
        """
        J = np.zeros((2, self.n_links))
        cumulative_angle = 0.0

        for i in range(self.n_links):
            # Sum of angles from joint i to end
            angle_sum = np.sum(angles[:i + 1])
            # Partial derivative contribution
            for j in range(i, self.n_links):
                angle_to_j = np.sum(angles[:j + 1])
                # Already handled below
                pass

        # Correct Jacobian computation
        J = np.zeros((2, self.n_links))
        for i in range(self.n_links):
            for j in range(i, self.n_links):
                angle_sum = np.sum(angles[:j + 1])
                J[0, i] -= self.link_lengths[j] * np.sin(angle_sum)
                J[1, i] += self.link_lengths[j] * np.cos(angle_sum)

        return J

    def clamp_angles(self, angles: np.ndarray) -> np.ndarray:
        """Clamp joint angles to their limits."""
        clamped = angles.copy()
        for i in range(self.n_links):
            lo, hi = self.joint_limits[i]
            clamped[i] = np.clip(clamped[i], lo, hi)
        return clamped

    def is_reachable(self, target: np.ndarray) -> bool:
        """Check if a target position is within the workspace."""
        dist = np.linalg.norm(target - self.base)
        min_reach = abs(self.link_lengths[0] - np.sum(self.link_lengths[1:]))
        return min_reach <= dist <= self.max_reach
