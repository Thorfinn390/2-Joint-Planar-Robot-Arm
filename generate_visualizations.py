"""
Generate visualizations for the 2-joint planar robot arm.
"""

import numpy as np
import matplotlib.pyplot as plt
from robot_arm import PlanarRobotArm, plot_robot_configuration, plot_workspace, plot_trajectory

# Create a robot arm
robot = PlanarRobotArm(a1=1.0, a2=1.0)

# Figure 1: Robot in different configurations
print("Generating Figure 1: Robot Configurations...")
fig, axes = plt.subplots(2, 2, figsize=(12, 12))

configurations = [
    (np.radians(0), np.radians(0), "Fully Extended (q1=0°, q2=0°)"),
    (np.radians(45), np.radians(45), "Elbow Up (q1=45°, q2=45°)"),
    (np.radians(90), np.radians(-90), "Elbow Down (q1=90°, q2=-90°)"),
    (np.radians(45), np.radians(0), "Singular Config (q1=45°, q2=0°)")
]

for idx, (q1, q2, title) in enumerate(configurations):
    ax = axes[idx // 2, idx % 2]

    # Get joint positions
    joint_positions, end_effector = robot.get_link_positions(q1, q2)

    # Extract coordinates
    x_coords = [pos[0] for pos in joint_positions]
    y_coords = [pos[1] for pos in joint_positions]

    # Plot links
    ax.plot(x_coords, y_coords, 'b-', linewidth=3)

    # Plot joints
    ax.plot(x_coords[:-1], y_coords[:-1], 'ro', markersize=10)

    # Plot end-effector
    ax.plot(x_coords[-1], y_coords[-1], 'g*', markersize=20)

    # Plot workspace boundaries
    outer_boundary, inner_boundary = robot.workspace_boundary()
    outer_x = [pos[0] for pos in outer_boundary]
    outer_y = [pos[1] for pos in outer_boundary]
    inner_x = [pos[0] for pos in inner_boundary]
    inner_y = [pos[1] for pos in inner_boundary]

    ax.plot(outer_x, outer_y, 'k--', alpha=0.2, linewidth=1)
    ax.plot(inner_x, inner_y, 'k--', alpha=0.2, linewidth=1)

    # Check for singularity
    if robot.is_singular(q1, q2):
        ax.text(0.5, 0.95, 'SINGULAR', transform=ax.transAxes,
                fontsize=11, color='red', ha='center', va='top', weight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    # Set equal aspect ratio and limits
    max_reach = robot.a1 + robot.a2
    ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(title, fontsize=11, weight='bold')

plt.tight_layout()
plt.savefig('fig_configurations.png', dpi=150, bbox_inches='tight')
print("✓ Saved: fig_configurations.png")
plt.close()

# Figure 2: Workspace
print("Generating Figure 2: Workspace...")
fig, ax = plt.subplots(figsize=(8, 8))

outer_boundary, inner_boundary = robot.workspace_boundary()
outer_x = [pos[0] for pos in outer_boundary]
outer_y = [pos[1] for pos in outer_boundary]
inner_x = [pos[0] for pos in inner_boundary]
inner_y = [pos[1] for pos in inner_boundary]

ax.fill(outer_x, outer_y, color='lightblue', alpha=0.5)
ax.fill(inner_x, inner_y, color='white', alpha=1.0)

ax.plot(outer_x, outer_y, 'b-', linewidth=2.5, label=f'Outer: r = {robot.a1 + robot.a2:.1f}')
ax.plot(inner_x, inner_y, 'r-', linewidth=2.5, label=f'Inner: r = {abs(robot.a1 - robot.a2):.1f}')

ax.plot(0, 0, 'ko', markersize=10, label='Base')

max_reach = robot.a1 + robot.a2
ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=0, color='k', linewidth=0.5)
ax.set_xlabel('X (m)', fontsize=12)
ax.set_ylabel('Y (m)', fontsize=12)
ax.set_title('Robot Arm Workspace', fontsize=13, weight='bold')
ax.legend(loc='upper right', fontsize=11)

plt.tight_layout()
plt.savefig('fig_workspace.png', dpi=150, bbox_inches='tight')
print("Saved: fig_workspace.png")
plt.close()

# Figure 3: Trajectory example
print("Generating Figure 3: Trajectory Execution...")
fig, ax = plt.subplots(figsize=(10, 10))

# Create a circular trajectory
radius = 1.0
num_points = 50
angles = np.linspace(0, 2*np.pi, num_points)
trajectory_x = 1.0 + radius * np.cos(angles)
trajectory_y = 0.5 + radius * np.sin(angles)
trajectory_ik = list(zip(trajectory_x, trajectory_y))

# Plot workspace
outer_boundary, inner_boundary = robot.workspace_boundary()
outer_x = [pos[0] for pos in outer_boundary]
outer_y = [pos[1] for pos in outer_boundary]
inner_x = [pos[0] for pos in inner_boundary]
inner_y = [pos[1] for pos in inner_boundary]

ax.plot(outer_x, outer_y, 'k--', alpha=0.3, linewidth=1)
ax.plot(inner_x, inner_y, 'k--', alpha=0.3, linewidth=1)

# Plot trajectory
ax.plot(trajectory_x, trajectory_y, 'b-', linewidth=2.5, label='Desired Trajectory')
ax.plot(trajectory_x[0], trajectory_y[0], 'go', markersize=12, label='Start', zorder=5)
ax.plot(trajectory_x[-1], trajectory_y[-1], 'r*', markersize=18, label='End', zorder=5)

# Plot some intermediate configurations
num_configs = 8
indices = np.linspace(0, len(trajectory_ik) - 1, num_configs, dtype=int)

for i, idx in enumerate(indices):
    x, y = trajectory_ik[idx]
    q1, q2 = robot.inverse_kinematics(x, y)
    if q1 is not None:
        joint_positions, _ = robot.get_link_positions(q1, q2)
        x_coords = [pos[0] for pos in joint_positions]
        y_coords = [pos[1] for pos in joint_positions]
        ax.plot(x_coords, y_coords, 'gray', alpha=0.4, linewidth=1.5)
        ax.plot(x_coords[-1], y_coords[-1], 'o', color='orange', markersize=6, alpha=0.6)

max_reach = robot.a1 + robot.a2
ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=0, color='k', linewidth=0.5)
ax.set_xlabel('X (m)', fontsize=12)
ax.set_ylabel('Y (m)', fontsize=12)
ax.set_title('Trajectory Execution Example', fontsize=13, weight='bold')
ax.legend(loc='upper right', fontsize=11)

plt.tight_layout()
plt.savefig('fig_trajectory.png', dpi=150, bbox_inches='tight')
print("Saved: fig_trajectory.png")
plt.close()

# Figure 4: Jacobian Determinant Heatmap
print("Generating Figure 4: Jacobian Determinant Heatmap...")
fig, ax = plt.subplots(figsize=(10, 8))

q1_range = np.linspace(-np.pi, np.pi, 100)
q2_range = np.linspace(-np.pi, np.pi, 100)
det_J_map = np.zeros((len(q2_range), len(q1_range)))

for i, q2 in enumerate(q2_range):
    for j, q1 in enumerate(q1_range):
        J = robot.jacobian(q1, q2)
        det_J_map[i, j] = np.linalg.det(J)

# Plot heatmap
im = ax.contourf(np.degrees(q1_range), np.degrees(q2_range), det_J_map,
                  levels=20, cmap='RdBu_r', vmin=-1, vmax=1)
contour = ax.contour(np.degrees(q1_range), np.degrees(q2_range), det_J_map,
                      levels=[0], colors='black', linewidths=2)
ax.clabel(contour, inline=True, fontsize=10)

cbar = plt.colorbar(im, ax=ax, label='det(J)')
ax.set_xlabel('q1 (degrees)', fontsize=12)
ax.set_ylabel('q2 (degrees)', fontsize=12)
ax.set_title('Jacobian Determinant: Singularity Map', fontsize=13, weight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_jacobian.png', dpi=150, bbox_inches='tight')
print("Saved: fig_jacobian.png")
plt.close()

print("\n" + "="*60)
print("All visualizations generated successfully!")
print("="*60)