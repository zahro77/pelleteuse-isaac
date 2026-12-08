"""
Traitement du lidar Ouster de la pelle.

  ros2 launch lidar lidar.launch.py

  suppression_sol     : /excavator/lidar/points -> /excavator/lidar/points_sans_sol (+ /excavator/lidar/sol)
  detection_obstacles : points_sans_sol -> /excavator/lidar/obstacles (Detection3DArray),
                        obstacles_markers (RViz), obstacles_points (intensity = numero)
Parametres : config/lidar.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory("lidar"), "config", "lidar.yaml")
    return LaunchDescription([
        Node(package="lidar", executable="suppression_sol.py", name="suppression_sol", output="screen",
             parameters=[config, {"use_sim_time": True}]),
        Node(package="lidar", executable="detection_obstacles.py", name="detection_obstacles", output="screen",
             parameters=[config, {"use_sim_time": True}]),
    ])
