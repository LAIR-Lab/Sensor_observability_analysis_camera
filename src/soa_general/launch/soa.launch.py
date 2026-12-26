"""Start the Jacobian node and the controller.

ros2 launch soa_general soa.launch.py                      both nodes
ros2 launch soa_general soa.launch.py controller:=false    only the matrices, no motion
ros2 launch soa_general soa.launch.py params:=/path/to/my.yaml
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    default = os.path.join(get_package_share_directory("soa_general"), "config", "soa.yaml")
    params = LaunchConfiguration("params")

    return LaunchDescription([
        DeclareLaunchArgument("params", default_value=default),
        DeclareLaunchArgument("controller", default_value="true",
                              description="false = publish the matrices, move nothing"),
        Node(package="soa_general", executable="jacobian_node", output="screen",
             parameters=[params]),
        Node(package="soa_general", executable="controller_node", output="screen",
             parameters=[params], condition=IfCondition(LaunchConfiguration("controller"))),
    ])
