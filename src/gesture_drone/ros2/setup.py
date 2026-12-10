"""Setup script for the ROS 2 gesture_drone_control Python package."""
from setuptools import find_packages, setup

package_name = "gesture_drone_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch",
         ["launch/gesture_drone.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Gesture Drone Team",
    maintainer_email="gesture@example.com",
    description="ROS 2 bridge node for the gesture-controlled PX4 drone.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "gesture_drone_node = gesture_drone_control.__main__:main",
        ],
    },
)
