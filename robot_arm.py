"""
2-Joint Planar Robot Arm Kinematics Implementation

This module provides a complete implementation of forward kinematics, inverse kinematics,
and visualization for a 2-joint planar robot arm.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
import warnings
from matplotlib.widgets import Slider

warnings.filterwarnings('ignore')


class PlanarRobotArm:
    """
    A class to represent a 2-joint planar robot arm.

    Attributes:
        a1 (float): Length of the first link
        a2 (float): Length of the second link
    """

    def __init__(self, a1=1.0, a2=1.0):
        """
        Initialize the robot arm with link lengths.

        Args:
            a1 (float): Length of the first link (default: 1.0)
            a2 (float): Length of the second link (default: 1.0)
        """
        self.a1 = a1
        self.a2 = a2

    def forward_kinematics(self, q1, q2):
        """
        Calculate the end-effector position given joint angles.

        This implements the forward kinematics equations:
        x = a1*cos(q1) + a2*cos(q1 + q2)
        y = a1*sin(q1) + a2*sin(q1 + q2)

        Args:
            q1 (float or array): Joint angle 1 in radians
            q2 (float or array): Joint angle 2 in radians

        Returns:
            tuple: (x, y) position of the end-effector
        """
        x = self.a1 * np.cos(q1) + self.a2 * np.cos(q1 + q2)
        y = self.a1 * np.sin(q1) + self.a2 * np.sin(q1 + q2)

        # Also calculate the end-effector orientation
        theta = q1 + q2

        return x, y, theta

    def get_link_positions(self, q1, q2):
        """
        Get the positions of all joints for visualization.

        Args:
            q1 (float): Joint angle 1 in radians
            q2 (float): Joint angle 2 in radians

        Returns:
            tuple: (joint_positions, end_effector_position)
                joint_positions: list of (x, y) tuples for base, joint 1, and joint 2
                end_effector_position: (x, y) tuple for the end-effector
        """
        # Base position
        base = (0, 0)

        # End of first link (joint 2)
        joint1_x = self.a1 * np.cos(q1)
        joint1_y = self.a1 * np.sin(q1)
        joint1 = (joint1_x, joint1_y)

        # End of second link (end-effector)
        x, y, _ = self.forward_kinematics(q1, q2)
        end_effector = (x, y)

        return [base, joint1, end_effector], end_effector

    def inverse_kinematics(self, x, y, elbow='up'):
        """
        Calculate joint angles given the desired end-effector position.

        This implements the geometric inverse kinematics solution using the Law of Cosines.

        Args:
            x (float): Desired x position of the end-effector
            y (float): Desired y position of the end-effector
            elbow (str): 'up' for elbow-up configuration, 'down' for elbow-down

        Returns:
            tuple: (q1, q2) joint angles in radians, or (None, None) if unreachable
        """
        # Calculate distance from origin to desired position
        d = np.sqrt(x**2 + y**2)

        # Check if the point is reachable
        if d > (self.a1 + self.a2) or d < abs(self.a1 - self.a2):
            print(f"Warning: Point ({x}, {y}) is unreachable. Distance: {d:.3f}, "
                  f"Workspace: [{abs(self.a1 - self.a2):.3f}, {self.a1 + self.a2:.3f}]")
            return None, None

        # Use Law of Cosines to find q2
        cos_q2 = (x**2 + y**2 - self.a1**2 - self.a2**2) / (2 * self.a1 * self.a2)

        # Clamp to [-1, 1] to avoid numerical errors
        cos_q2 = np.clip(cos_q2, -1, 1)

        # Two possible solutions for q2
        if elbow == 'up':
            q2 = np.arccos(cos_q2)
        else:  # elbow == 'down'
            q2 = -np.arccos(cos_q2)

        # Calculate q1 using atan2
        # The angle to the end-effector from the origin
        alpha = np.arctan2(y, x)

        # The angle due to the second link
        beta = np.arctan2(self.a2 * np.sin(q2), self.a1 + self.a2 * np.cos(q2))

        q1 = alpha - beta

        return q1, q2

    def jacobian(self, q1, q2):
        """
        Calculate the Jacobian matrix at the given joint angles.

        The Jacobian relates joint velocities to end-effector velocities:
        [dx/dt, dy/dt]^T = J * [dq1/dt, dq2/dt]^T

        Args:
            q1 (float): Joint angle 1 in radians
            q2 (float): Joint angle 2 in radians

        Returns:
            ndarray: 2x2 Jacobian matrix
        """
        J = np.array([
            [-self.a1 * np.sin(q1) - self.a2 * np.sin(q1 + q2), -self.a2 * np.sin(q1 + q2)],
            [self.a1 * np.cos(q1) + self.a2 * np.cos(q1 + q2), self.a2 * np.cos(q1 + q2)]
        ])
        return J

    def is_singular(self, q1, q2, tolerance=1e-6):
        """
        Check if the robot is in a singular configuration.

        A singularity occurs when det(J) = 0, which happens when sin(q2) = 0.

        Args:
            q1 (float): Joint angle 1 in radians
            q2 (float): Joint angle 2 in radians
            tolerance (float): Tolerance for singularity detection

        Returns:
            bool: True if the configuration is singular, False otherwise
        """
        det_J = self.a1 * self.a2 * np.sin(q2)
        return abs(det_J) < tolerance

    def workspace_boundary(self, num_points=1000):
        """
        Calculate the outer and inner boundaries of the workspace.

        Args:
            num_points (int): Number of points to generate for the boundary

        Returns:
            tuple: (outer_boundary, inner_boundary)
                Each boundary is a list of (x, y) tuples
        """
        angles = np.linspace(0, 2*np.pi, num_points)

        # Outer boundary (fully extended, q2 = 0)
        outer_x = (self.a1 + self.a2) * np.cos(angles)
        outer_y = (self.a1 + self.a2) * np.sin(angles)
        outer_boundary = list(zip(outer_x, outer_y))

        # Inner boundary (folded back, q2 = pi)
        inner_x = abs(self.a1 - self.a2) * np.cos(angles)
        inner_y = abs(self.a1 - self.a2) * np.sin(angles)
        inner_boundary = list(zip(inner_x, inner_y))

        return outer_boundary, inner_boundary


def plot_robot_configuration(robot, q1, q2, title="Robot Arm Configuration"):
    """
    Plot the robot arm in a given configuration.

    Args:
        robot (PlanarRobotArm): The robot arm object
        q1 (float): Joint angle 1 in radians
        q2 (float): Joint angle 2 in radians
        title (str): Title for the plot
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Get joint positions
    joint_positions, end_effector = robot.get_link_positions(q1, q2)

    # Extract coordinates
    x_coords = [pos[0] for pos in joint_positions]
    y_coords = [pos[1] for pos in joint_positions]

    # Plot links
    ax.plot(x_coords, y_coords, 'b-', linewidth=3, label='Links')

    # Plot joints
    ax.plot(x_coords[:-1], y_coords[:-1], 'ro', markersize=10, label='Joints')

    # Plot end-effector
    ax.plot(x_coords[-1], y_coords[-1], 'g*', markersize=20, label='End-Effector')

    # Plot workspace boundaries
    outer_boundary, inner_boundary = robot.workspace_boundary()
    outer_x = [pos[0] for pos in outer_boundary]
    outer_y = [pos[1] for pos in outer_boundary]
    inner_x = [pos[0] for pos in inner_boundary]
    inner_y = [pos[1] for pos in inner_boundary]

    ax.plot(outer_x, outer_y, 'k--', alpha=0.3, linewidth=1, label='Workspace Boundary')
    ax.plot(inner_x, inner_y, 'k--', alpha=0.3, linewidth=1)

    # Add annotations
    ax.text(0, 0, 'Base', fontsize=10, ha='right')
    ax.text(x_coords[1], y_coords[1], f'J1\nq1={np.degrees(q1):.1f}°', fontsize=9, ha='right')
    ax.text(x_coords[2], y_coords[2], f'EE\nq2={np.degrees(q2):.1f}°', fontsize=9, ha='right')

    # Check for singularity
    if robot.is_singular(q1, q2):
        ax.text(0.5, 0.95, 'SINGULAR CONFIGURATION', transform=ax.transAxes,
                fontsize=12, color='red', ha='center', va='top', weight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    # Set equal aspect ratio and limits
    max_reach = robot.a1 + robot.a2
    ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_title(title, fontsize=13, weight='bold')
    ax.legend(loc='upper right', fontsize=10)

    return fig, ax


def plot_workspace(robot, num_points=1000):
    """
    Plot the reachable workspace of the robot.

    Args:
        robot (PlanarRobotArm): The robot arm object
        num_points (int): Number of points to generate for the boundary
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Get workspace boundaries
    outer_boundary, inner_boundary = robot.workspace_boundary(num_points)
    outer_x = [pos[0] for pos in outer_boundary]
    outer_y = [pos[1] for pos in outer_boundary]
    inner_x = [pos[0] for pos in inner_boundary]
    inner_y = [pos[1] for pos in inner_boundary]

    # Fill the workspace
    ax.fill(outer_x, outer_y, color='lightblue', alpha=0.5, label='Reachable Workspace')
    ax.fill(inner_x, inner_y, color='white', alpha=1.0)

    # Plot boundaries
    ax.plot(outer_x, outer_y, 'b-', linewidth=2, label='Outer Boundary')
    ax.plot(inner_x, inner_y, 'r-', linewidth=2, label='Inner Boundary')

    # Add annotations
    ax.plot(0, 0, 'ko', markersize=8, label='Base')
    max_reach = robot.a1 + robot.a2
    ax.text(max_reach * 0.7, 0, f'Max: {max_reach:.2f}', fontsize=10)
    ax.text(0, abs(robot.a1 - robot.a2) * 0.7, f'Min: {abs(robot.a1 - robot.a2):.2f}', fontsize=10)

    # Set equal aspect ratio and limits
    ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_title('Robot Arm Workspace', fontsize=13, weight='bold')
    ax.legend(loc='upper right', fontsize=10)

    return fig, ax

def interactive_control(robot):
    """
    Interactive visualization with sliders to control q1 and q2.
    """

    # Initial joint angles
    q1_init = np.radians(45)
    q2_init = np.radians(30)

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(bottom=0.25)

    # Plot initial robot
    joint_positions, _ = robot.get_link_positions(q1_init, q2_init)
    x_coords = [pos[0] for pos in joint_positions]
    y_coords = [pos[1] for pos in joint_positions]

    link_line, = ax.plot(x_coords, y_coords, 'b-', linewidth=3)
    joint_points, = ax.plot(x_coords[:-1], y_coords[:-1], 'ro', markersize=8)
    ee_point, = ax.plot(x_coords[-1], y_coords[-1], 'g*', markersize=15)

    # Workspace boundaries
    outer_boundary, inner_boundary = robot.workspace_boundary()
    outer_x = [pos[0] for pos in outer_boundary]
    outer_y = [pos[1] for pos in outer_boundary]
    inner_x = [pos[0] for pos in inner_boundary]
    inner_y = [pos[1] for pos in inner_boundary]

    ax.plot(outer_x, outer_y, 'k--', alpha=0.3)
    ax.plot(inner_x, inner_y, 'k--', alpha=0.3)

    max_reach = robot.a1 + robot.a2
    ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title("Interactive 2-Link Robot Arm")

    # Create slider axes
    ax_q1 = plt.axes([0.2, 0.1, 0.65, 0.03])
    ax_q2 = plt.axes([0.2, 0.05, 0.65, 0.03])

    slider_q1 = Slider(ax_q1, 'q1 (deg)', -180, 180, valinit=45)
    slider_q2 = Slider(ax_q2, 'q2 (deg)', -180, 180, valinit=30)

    def update(val):
        q1 = np.radians(slider_q1.val)
        q2 = np.radians(slider_q2.val)

        joint_positions, _ = robot.get_link_positions(q1, q2)
        x_coords = [pos[0] for pos in joint_positions]
        y_coords = [pos[1] for pos in joint_positions]

        link_line.set_data(x_coords, y_coords)
        joint_points.set_data(x_coords[:-1], y_coords[:-1])
        ee_point.set_data(x_coords[-1], y_coords[-1])

        # Highlight singularity
        if robot.is_singular(q1, q2):
            ax.set_title("Interactive 2-Link Robot Arm (SINGULAR!)", color='red')
        else:
            ax.set_title("Interactive 2-Link Robot Arm", color='black')

        fig.canvas.draw_idle()

    slider_q1.on_changed(update)
    slider_q2.on_changed(update)

    plt.show()


def plot_trajectory(robot, trajectory_ik, title="Trajectory Execution"):
    """
    Plot a trajectory execution of the robot arm.

    Args:
        robot (PlanarRobotArm): The robot arm object
        trajectory_ik (list): List of (x, y) positions to visit
        title (str): Title for the plot
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # Get workspace boundaries
    outer_boundary, inner_boundary = robot.workspace_boundary()
    outer_x = [pos[0] for pos in outer_boundary]
    outer_y = [pos[1] for pos in outer_boundary]
    inner_x = [pos[0] for pos in inner_boundary]
    inner_y = [pos[1] for pos in inner_boundary]

    ax.plot(outer_x, outer_y, 'k--', alpha=0.3, linewidth=1, label='Workspace Boundary')
    ax.plot(inner_x, inner_y, 'k--', alpha=0.3, linewidth=1)

    # Plot trajectory
    trajectory_x = [pos[0] for pos in trajectory_ik]
    trajectory_y = [pos[1] for pos in trajectory_ik]
    ax.plot(trajectory_x, trajectory_y, 'b-', linewidth=2, label='Trajectory')
    ax.plot(trajectory_x[0], trajectory_y[0], 'go', markersize=10, label='Start')
    ax.plot(trajectory_x[-1], trajectory_y[-1], 'r*', markersize=15, label='End')

    # Plot some intermediate configurations
    num_configs = min(5, len(trajectory_ik))
    indices = np.linspace(0, len(trajectory_ik) - 1, num_configs, dtype=int)

    for idx in indices:
        x, y = trajectory_ik[idx]
        q1, q2 = robot.inverse_kinematics(x, y)
        if q1 is not None:
            joint_positions, _ = robot.get_link_positions(q1, q2)
            x_coords = [pos[0] for pos in joint_positions]
            y_coords = [pos[1] for pos in joint_positions]
            ax.plot(x_coords, y_coords, 'gray', alpha=0.3, linewidth=1)

    # Set equal aspect ratio and limits
    max_reach = robot.a1 + robot.a2
    ax.set_xlim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_ylim(-max_reach * 1.2, max_reach * 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_title(title, fontsize=13, weight='bold')
    ax.legend(loc='upper right', fontsize=10)

    return fig, ax


if __name__ == "__main__":
    # Create a robot arm with link lengths 1.0 and 1.0
    robot = PlanarRobotArm(a1=1.0, a2=1.0)

    print("=" * 70)
    print("2-JOINT PLANAR ROBOT ARM KINEMATICS DEMONSTRATION")
    print("=" * 70)

    # Example 1: Forward Kinematics
    print("\n1. FORWARD KINEMATICS")
    print("-" * 70)
    q1_test = np.radians(45)  # 45 degrees
    q2_test = np.radians(30)  # 30 degrees
    x, y, theta = robot.forward_kinematics(q1_test, q2_test)
    print(f"Joint angles: q1 = {np.degrees(q1_test):.1f}°, q2 = {np.degrees(q2_test):.1f}°")
    print(f"End-effector position: x = {x:.4f}, y = {y:.4f}")
    print(f"End-effector orientation: θ = {np.degrees(theta):.1f}°")

    # Example 2: Inverse Kinematics
    print("\n2. INVERSE KINEMATICS")
    print("-" * 70)
    x_target, y_target = 1.5, 0.5
    q1_ik, q2_ik = robot.inverse_kinematics(x_target, y_target, elbow='up')
    if q1_ik is not None:
        print(f"Target position: x = {x_target:.4f}, y = {y_target:.4f}")
        print(f"Calculated joint angles: q1 = {np.degrees(q1_ik):.1f}°, q2 = {np.degrees(q2_ik):.1f}°")
        # Verify by forward kinematics
        x_verify, y_verify, _ = robot.forward_kinematics(q1_ik, q2_ik)
        print(f"Verification (FK): x = {x_verify:.4f}, y = {y_verify:.4f}")
        print(f"Error: {np.sqrt((x_verify - x_target)**2 + (y_verify - y_target)**2):.6f}")

    # Example 3: Jacobian
    print("\n3. JACOBIAN MATRIX")
    print("-" * 70)
    J = robot.jacobian(q1_test, q2_test)
    print(f"Jacobian at q1 = {np.degrees(q1_test):.1f}°, q2 = {np.degrees(q2_test):.1f}°:")
    print(J)
    det_J = np.linalg.det(J)
    print(f"Determinant of Jacobian: {det_J:.6f}")
    print(f"Singular: {robot.is_singular(q1_test, q2_test)}")

    # Example 4: Singularities
    print("\n4. SINGULARITY ANALYSIS")
    print("-" * 70)
    print(f"Singularities occur when q2 = 0 or q2 = π")
    q2_singular_1 = 0
    q2_singular_2 = np.pi
    print(f"Singular config 1: q2 = {q2_singular_1:.4f} (fully extended)")
    print(f"Singular config 2: q2 = {q2_singular_2:.4f} (folded back)")

    # Example 5: Workspace
    print("\n5. WORKSPACE")
    print("-" * 70)
    outer_radius = robot.a1 + robot.a2
    inner_radius = abs(robot.a1 - robot.a2)
    print(f"Outer radius (fully extended): {outer_radius:.4f}")
    print(f"Inner radius (folded back): {inner_radius:.4f}")
    print(f"Workspace area: {np.pi * (outer_radius**2 - inner_radius**2):.4f}")

    print("\n" + "=" * 70)
    print("Generating visualizations...")
    print("=" * 70)
    # Static plot example
    plot_robot_configuration(robot, q1_test, q2_test)
    plt.show()

    # Interactive slider control
    interactive_control(robot)