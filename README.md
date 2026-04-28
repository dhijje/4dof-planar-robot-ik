# 4-DOF Planar Robot — Inverse Kinematics Simulation

<p align="center">
  <img src="images/ik_solution.png" width="500" alt="IK Solution">
</p>

A Python simulation of a **4-link planar robot arm** with an iterative **Jacobian-based inverse kinematics** solver. The project includes a complete kinematic model, a damped least-squares IK solver, and publication-quality visualizations.

---

## Features

| Feature | Description |
|---|---|
| **Forward Kinematics** | Compute joint & end-effector positions from joint angles |
| **Inverse Kinematics** | Damped Least-Squares (Levenberg–Marquardt) iterative solver |
| **Workspace Analysis** | Monte-Carlo sampling of the reachable workspace |
| **Trajectory Solving** | Smooth multi-target IK with warm-start chaining |
| **Visualization** | Dark-themed, publication-quality matplotlib figures |

---

## Visualizations

### Forward Kinematics

A single robot pose rendered from a set of joint angles.

<p align="center">
  <img src="images/fk_pose.png" width="500" alt="Forward Kinematics Pose">
</p>

### Reachable Workspace

Monte-Carlo sampled end-effector positions colour-coded by distance from the base. The dashed circle shows the maximum reach boundary.

<p align="center">
  <img src="images/workspace.png" width="500" alt="Reachable Workspace">
</p>

### Inverse Kinematics Solution

The IK solver converging to a target position. Ghost trails show intermediate poses during iteration.

<p align="center">
  <img src="images/ik_solution.png" width="500" alt="IK Solution with Ghost Trail">
</p>

### Convergence

Position error (log scale) vs. solver iteration — shows rapid convergence of the damped least-squares method.

<p align="center">
  <img src="images/convergence.png" width="600" alt="IK Convergence Plot">
</p>

### Multi-Target Trajectory

The robot tracks 36 target points along a circular path. The cyan dashed line traces the end-effector trajectory.

<p align="center">
  <img src="images/multi_target.png" width="500" alt="Multi-Target Circular Trajectory">
</p>

---

## Project Structure

```
4dof-planar-robot-ik/
├── robot.py              # Robot model — FK, Jacobian, joint limits
├── ik_solver.py          # Damped least-squares IK solver
├── visualizer.py         # Plotting utilities (dark theme)
├── generate_figures.py   # Script to regenerate all images
├── requirements.txt      # Python dependencies
├── images/               # Output visualizations
│   ├── fk_pose.png
│   ├── workspace.png
│   ├── ik_solution.png
│   ├── convergence.png
│   └── multi_target.png
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/dhijje/4dof-planar-robot-ik.git
cd 4dof-planar-robot-ik
pip install -r requirements.txt
```

### Quick Start

```python
import numpy as np
from robot import PlanarRobot4Link
from ik_solver import IKSolver

# Create robot with default link lengths [2.0, 1.5, 1.0, 0.5]
robot = PlanarRobot4Link()

# Solve IK for a target position
solver = IKSolver(robot)
target = np.array([3.0, 2.0])
angles, success, trajectory = solver.solve(target)

print(f"Target:  {target}")
print(f"Success: {success}")
print(f"Angles:  {np.degrees(angles).round(1)} deg")
```

### Regenerate Figures

```bash
python generate_figures.py
```

---

## How It Works

### Kinematic Model

The robot consists of 4 revolute joints connected by rigid links in a 2D plane. Each joint angle θᵢ is measured relative to the previous link.

**Forward kinematics** computes the end-effector position by chaining rotation + translation for each link:

```
x = Σ lᵢ · cos(θ₁ + θ₂ + … + θᵢ)
y = Σ lᵢ · sin(θ₁ + θ₂ + … + θᵢ)
```

### Inverse Kinematics — Damped Least Squares

Since the system is redundant (4 DOF for a 2D target), the Jacobian pseudo-inverse is used iteratively. To avoid singularity issues, a damping factor λ is added:

```
Δθ = Jᵀ (J Jᵀ + λ² I)⁻¹ · e
```

where **J** is the 2×4 Jacobian matrix and **e** is the position error vector.

### Default Configuration

| Parameter | Value |
|---|---|
| Link lengths | `[2.0, 1.5, 1.0, 0.5]` |
| Joint limits | `[-π, π]` for all joints |
| Max reach | `5.0` units |
| Solver tolerance | `1e-4` |
| Damping factor λ | `0.1` |

---

## License

This project is open source and available under the [MIT License](LICENSE).
