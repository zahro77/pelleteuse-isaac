"""
Traitement du lidar Ouster de la pelle.

  ros2 launch lidar lidar.launch.py

  suppression_sol     : /excavator/lidar/points -> /excavator/lidar/points_sans_sol (+ /excavator/lidar/sol)
  detection_obstacles : points_sans_sol -> /excavator/lidar/obstacles (Detection3DArray),
                        obstacles_markers (RViz), obstacles_points (intensity = numero)
  detection_ia        : (avec ia:=true) points_sans_sol -> /excavator/lidar/ia/detections + ia/markers
                        IA PointPillars (notre modele) : voiture, engin, personne, bras
Parametres : config/lidar.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory("lidar"), "config", "lidar.yaml")
    ia = LaunchConfiguration("ia")
    return LaunchDescription([
        DeclareLaunchArgument("ia", default_value="false", description="lancer aussi la detection IA (PointPillars)"),
        Node(package="lidar", executable="suppression_sol.py", name="suppression_sol", output="screen",
             parameters=[config, {"use_sim_time": True}]),
        Node(package="lidar", executable="detection_obstacles.py", name="detection_obstacles", output="screen",
             parameters=[config, {"use_sim_time": True}]),
        Node(package="lidar", executable="detection_ia.py", name="detection_ia", output="screen",
             parameters=[config, {"use_sim_time": True}],
             condition=IfCondition(ia)),
    ])
