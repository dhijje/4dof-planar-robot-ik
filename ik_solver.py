"""
ik_solver.py - Inverse Kinematics Solver

Implements Jacobian-based iterative IK for the 4-link planar robot arm.
Uses the damped least-squares (Levenberg-Marquardt) method for numerical
stability near singularities.
"""

import numpy as np
from typing import Tuple, Optional
from robot import PlanarRobot4Link


class IKSolver:
    """
    Iterative inverse kinematics solver using the
    Damped Least-Squares (DLS) method.

    The DLS method adds a damping factor to the Jacobian pseudo-inverse,
    preventing numerical instability near singular configurations.

        Δθ = Jᵀ (J Jᵀ + λ² I)⁻¹ e

    where:
        J  = Jacobian matrix
        e  = position error vector
        λ  = damping factor
    """

    def __init__(
        self,
        robot: PlanarRobot4Link,
        max_iterations: int = 1000,
        tolerance: float = 1e-4,
        damping: float = 0.1,
        step_scale: float = 1.0,
    ):
        self.robot = robot
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping = damping
        self.step_scale = step_scale

    def solve(
        self,
        target: np.ndarray,
        initial_angles: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool, list]:
        """
        Solve inverse kinematics for a target position.

        Parameters
        ----------
        target : np.ndarray
            Desired end-effector position [x, y].
        initial_angles : np.ndarray, optional
            Starting joint angles. Defaults to zeros.

        Returns
        -------
        angles : np.ndarray
            Solution joint angles.
        success : bool
            Whether the solver converged.
        trajectory : list
            List of joint angle arrays at each iteration
            (for animation / debugging).
        """
        if not self.robot.is_reachable(target):
            # Scale target to max reach if unreachable
            direction = target - self.robot.base
            dist = np.linalg.norm(direction)
            if dist > 0:
                target = self.robot.base + direction / dist * self.robot.max_reach * 0.95

        angles = (
            initial_angles.copy()
            if initial_angles is not None
            else np.zeros(self.robot.n_links)
        )

        trajectory = [angles.copy()]

        for i in range(self.max_iterations):
            # Current end-effector position
            ee = self.robot.end_effector_position(angles)
            error = target - ee

            # Check convergence
            if np.linalg.norm(error) < self.tolerance:
                return angles, True, trajectory

            # Jacobian
            J = self.robot.jacobian(angles)

            # Damped least-squares step
            JJt = J @ J.T
            damped = JJt + (self.damping ** 2) * np.eye(2)
            delta = J.T @ np.linalg.solve(damped, error)

            # Apply step
            angles += self.step_scale * delta

            # Clamp to joint limits
            angles = self.robot.clamp_angles(angles)

            trajectory.append(angles.copy())

        # Did not converge within max_iterations
        return angles, False, trajectory


def solve_trajectory(
    robot: PlanarRobot4Link,
    targets: list,
    solver: Optional[IKSolver] = None,
) -> list:
    """
    Solve IK for a sequence of target positions.

    Each solve uses the previous solution as the initial guess,
    promoting smooth joint-space trajectories.

    Parameters
    ----------
    robot : PlanarRobot4Link
        The robot model.
    targets : list of np.ndarray
        Target positions [[x1,y1], [x2,y2], ...].
    solver : IKSolver, optional
        Solver instance. Created with defaults if omitted.

    Returns
    -------
    results : list of dict
        Each entry contains 'angles', 'success', and 'target'.
    """
    if solver is None:
        solver = IKSolver(robot)

    results = []
    current_angles = np.zeros(robot.n_links)

    for t in targets:
        t = np.array(t, dtype=float)
        angles, success, _ = solver.solve(t, initial_angles=current_angles)
        results.append({
            "angles": angles.copy(),
            "success": success,
            "target": t.copy(),
        })
        current_angles = angles.copy()

    return results
