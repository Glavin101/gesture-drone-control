"""Launch file that starts the gesture drone ROS 2 node."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Return a launch description running the gesture drone bridge node."""
    return LaunchDescription(
        [
            Node(
                package="gesture_drone_control",
                executable="gesture_drone_node",
                name="gesture_drone_node",
                output="screen",
            ),
        ]
    )
