import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('joystic'), 'config', 'teleop.yaml')
    return LaunchDescription([
        Node(
            package='joystic',
            executable='excavator_teleop.py',
            name='excavator_teleop',
            output='screen',
            parameters=[config, {'use_sim_time': True}],
        ),
    ])
