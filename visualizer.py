"""
visualizer.py - Visualization utilities for the 4-link planar robot.

Produces publication-quality static plots and animated GIFs
of the robot arm, its workspace, and IK solutions.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from typing import List, Optional
from pathlib import Path

from robot import PlanarRobot4Link, RobotConfig
from ik_solver import IKSolver


# ──────────────────── colour palette ────────────────────
COLORS = {
    "bg":        "#0f1117",
    "grid":      "#1e2130",
    "link":      ["#60a5fa", "#818cf8", "#a78bfa", "#c084fc"],
    "joint":     "#f8fafc",
    "joint_edge":"#334155",
    "target":    "#f43f5e",
    "ee":        "#22d3ee",
    "trail":     "#22d3ee",
    "workspace": "#1e293b",
    "text":      "#e2e8f0",
    "accent":    "#6366f1",
}


def _style_axes(ax, robot: PlanarRobot4Link, padding: float = 1.0):
    """Apply consistent dark-theme styling to an axes."""
    r = robot.max_reach + padding
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    ax.set_facecolor(COLORS["bg"])
    ax.tick_params(colors=COLORS["text"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.5, alpha=0.5)


def _draw_robot(ax, positions: list, link_colors=None, lw=4):
    """Draw the robot arm as thick coloured segments + joints."""
    colors = link_colors or COLORS["link"]
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]

    for i in range(len(positions) - 1):
        ax.plot(
            [xs[i], xs[i + 1]],
            [ys[i], ys[i + 1]],
            color=colors[i % len(colors)],
            linewidth=lw,
            solid_capstyle="round",
            zorder=3,
        )

    # Joints
    for i, (x, y) in enumerate(zip(xs, ys)):
        size = 10 if i == 0 else 7
        ax.plot(
            x, y, "o",
            color=COLORS["joint"],
            markersize=size,
            markeredgecolor=COLORS["joint_edge"],
            markeredgewidth=1.5,
            zorder=4,
        )

    # End-effector highlight
    ax.plot(
        xs[-1], ys[-1], "o",
        color=COLORS["ee"],
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.2,
        zorder=5,
    )


def plot_robot_pose(
    robot: PlanarRobot4Link,
    angles: np.ndarray,
    target: Optional[np.ndarray] = None,
    title: str = "Robot Pose",
    save_path: Optional[str] = None,
):
    """Render a single robot pose."""
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=COLORS["bg"])
    _style_axes(ax, robot)

    positions = robot.forward_kinematics(angles)
    _draw_robot(ax, positions)

    if target is not None:
        ax.plot(
            target[0], target[1], "*",
            color=COLORS["target"],
            markersize=18,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=5,
            label="Target",
        )

    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)
    return fig


def plot_workspace(
    robot: PlanarRobot4Link,
    n_samples: int = 8000,
    save_path: Optional[str] = None,
):
    """
    Monte-Carlo sampling of the robot workspace.
    Colour-codes points by distance from the base.
    """
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=COLORS["bg"])
    _style_axes(ax, robot, padding=0.5)

    rng = np.random.default_rng(42)
    points = []
    for _ in range(n_samples):
        angles = rng.uniform(-np.pi, np.pi, size=robot.n_links)
        ee = robot.end_effector_position(angles)
        points.append(ee)

    points = np.array(points)
    dists = np.linalg.norm(points, axis=1)

    sc = ax.scatter(
        points[:, 0], points[:, 1],
        c=dists,
        cmap="cool",
        s=1.5,
        alpha=0.6,
        zorder=2,
    )

    # Boundary circles
    max_r = robot.max_reach
    min_r = abs(robot.link_lengths[0] - np.sum(robot.link_lengths[1:]))
    for r, ls in [(max_r, "--"), (min_r, ":")]:
        circle = plt.Circle(
            (0, 0), r,
            fill=False,
            edgecolor=COLORS["accent"],
            linewidth=1.2,
            linestyle=ls,
            alpha=0.7,
            zorder=3,
        )
        ax.add_patch(circle)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Distance from base", color=COLORS["text"], fontsize=10)
    cbar.ax.tick_params(colors=COLORS["text"], labelsize=8)

    ax.set_title(
        "Reachable Workspace",
        color=COLORS["text"], fontsize=14, fontweight="bold", pad=12,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)
    return fig


def plot_ik_solution(
    robot: PlanarRobot4Link,
    target: np.ndarray,
    trajectory: list,
    save_path: Optional[str] = None,
):
    """
    Show the IK convergence: ghost trail of intermediate
    poses fading from dim to bright, plus final pose.
    """
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=COLORS["bg"])
    _style_axes(ax, robot)

    # Ghost trail — draw every Nth intermediate pose
    n_ghosts = min(20, len(trajectory))
    indices = np.linspace(0, len(trajectory) - 1, n_ghosts, dtype=int)

    for idx, ti in enumerate(indices[:-1]):
        alpha = 0.08 + 0.3 * (idx / max(n_ghosts - 1, 1))
        pos = robot.forward_kinematics(trajectory[ti])
        xs = [p[0] for p in pos]
        ys = [p[1] for p in pos]
        ax.plot(xs, ys, "-o", color="#818cf8", alpha=alpha,
                markersize=3, linewidth=1.5, zorder=2)

    # Final pose
    final_pos = robot.forward_kinematics(trajectory[-1])
    _draw_robot(ax, final_pos)

    # Target marker
    ax.plot(
        target[0], target[1], "*",
        color=COLORS["target"],
        markersize=20,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=6,
        label="Target",
    )

    # Error annotation
    ee = final_pos[-1]
    err = np.linalg.norm(ee - target)
    ax.annotate(
        f"error = {err:.4f}",
        xy=(ee[0], ee[1]),
        xytext=(15, 15),
        textcoords="offset points",
        color=COLORS["ee"],
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["ee"], lw=1.2),
        zorder=7,
    )

    ax.set_title(
        f"IK Solution  →  target ({target[0]:.1f}, {target[1]:.1f})",
        color=COLORS["text"], fontsize=13, fontweight="bold", pad=12,
    )
    ax.legend(
        loc="upper left", fontsize=9,
        facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
        labelcolor=COLORS["text"],
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)
    return fig


def plot_multi_target(
    robot: PlanarRobot4Link,
    results: list,
    save_path: Optional[str] = None,
):
    """
    Visualise a sequence of IK solutions — one pose per target,
    with the end-effector path traced.
    """
    fig, ax = plt.subplots(figsize=(8, 8), facecolor=COLORS["bg"])
    _style_axes(ax, robot, padding=1.5)

    ee_trail_x, ee_trail_y = [], []

    cmap = plt.cm.cool
    n = len(results)

    for i, res in enumerate(results):
        color_val = i / max(n - 1, 1)
        pos = robot.forward_kinematics(res["angles"])
        xs = [p[0] for p in pos]
        ys = [p[1] for p in pos]

        alpha = 0.25 + 0.75 * color_val
        ax.plot(xs, ys, "-", color=cmap(color_val), alpha=alpha,
                linewidth=2, solid_capstyle="round", zorder=2)
        for j, (px, py) in enumerate(zip(xs, ys)):
            ax.plot(px, py, "o", color=cmap(color_val),
                    markersize=4, zorder=3, alpha=alpha)

        # Target
        t = res["target"]
        ax.plot(t[0], t[1], "*", color=COLORS["target"],
                markersize=12, markeredgecolor="white",
                markeredgewidth=0.5, zorder=5, alpha=alpha)

        ee_trail_x.append(pos[-1][0])
        ee_trail_y.append(pos[-1][1])

    # End-effector path
    ax.plot(ee_trail_x, ee_trail_y, "--",
            color=COLORS["trail"], linewidth=1.5, alpha=0.8, zorder=4)
    ax.scatter(ee_trail_x, ee_trail_y, c=range(n), cmap="cool",
               s=30, edgecolors="white", linewidths=0.5, zorder=5)

    ax.set_title(
        "Multi-Target IK Trajectory",
        color=COLORS["text"], fontsize=14, fontweight="bold", pad=12,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)
    return fig


def plot_convergence(
    robot: PlanarRobot4Link,
    target: np.ndarray,
    trajectory: list,
    save_path: Optional[str] = None,
):
    """Plot the position error vs. iteration number."""
    errors = []
    for angles in trajectory:
        ee = robot.end_effector_position(angles)
        errors.append(np.linalg.norm(ee - target))

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.plot(errors, color=COLORS["accent"], linewidth=2)
    ax.fill_between(range(len(errors)), errors, alpha=0.15, color=COLORS["accent"])
    ax.set_xlabel("Iteration", color=COLORS["text"], fontsize=11)
    ax.set_ylabel("Position Error", color=COLORS["text"], fontsize=11)
    ax.set_title("IK Convergence", color=COLORS["text"],
                 fontsize=13, fontweight="bold", pad=10)
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.5, alpha=0.4)
    ax.set_yscale("log")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)
    return fig
