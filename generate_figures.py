"""
generate_figures.py - Generate all README visualizations.

Run this script to regenerate the figures used in README.md.

    python generate_figures.py

Output images are saved to the `images/` directory.
"""

import numpy as np
from pathlib import Path

from robot import PlanarRobot4Link, RobotConfig
from ik_solver import IKSolver, solve_trajectory
from visualizer import (
    plot_robot_pose,
    plot_workspace,
    plot_ik_solution,
    plot_multi_target,
    plot_convergence,
)


def main():
    out = Path("images")
    out.mkdir(exist_ok=True)

    # ── Robot with default link lengths ──
    robot = PlanarRobot4Link()
    solver = IKSolver(robot, max_iterations=500, tolerance=1e-5, damping=0.1)

    # 1. Forward-kinematics showcase
    angles_demo = np.array([0.4, -0.3, 0.6, -0.2])
    print("[1/5] Generating forward-kinematics pose …")
    plot_robot_pose(
        robot, angles_demo,
        title="Forward Kinematics Demo",
        save_path=str(out / "fk_pose.png"),
    )

    # 2. Workspace
    print("[2/5] Sampling workspace …")
    plot_workspace(robot, n_samples=12000, save_path=str(out / "workspace.png"))

    # 3. Single-target IK with convergence trail
    target = np.array([3.0, 2.0])
    print("[3/5] Solving single-target IK …")
    angles, ok, traj = solver.solve(target)
    plot_ik_solution(robot, target, traj, save_path=str(out / "ik_solution.png"))

    # 4. Convergence plot
    print("[4/5] Plotting convergence curve …")
    plot_convergence(robot, target, traj, save_path=str(out / "convergence.png"))

    # 5. Multi-target circular trajectory
    print("[5/5] Multi-target trajectory …")
    n_pts = 36
    radius = 3.5
    circle_targets = [
        np.array([radius * np.cos(a), radius * np.sin(a)])
        for a in np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    ]
    results = solve_trajectory(robot, circle_targets, solver)
    plot_multi_target(robot, results, save_path=str(out / "multi_target.png"))

    print(f"\nDone! All figures saved to  {out.resolve()}")


if __name__ == "__main__":
    main()
