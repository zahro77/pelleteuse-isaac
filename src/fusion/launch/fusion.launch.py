"""
Fusion tardive camera + lidar.

  ros2 launch fusion fusion.launch.py            # fusion seule (lidar et YOLO lances a part)
  ros2 launch fusion fusion.launch.py tout:=true # + lidar (sol, obstacles) + YOLO de la camera
  ros2 launch fusion fusion.launch.py rviz:=true # + RViz : image camera avec points lidar et etiquettes de fusion

Sorties : /excavator/fusion/objets (Detection3DArray, monde), /excavator/fusion/markers, /excavator/fusion/image
Parametres : config/fusion.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory("fusion"), "config", "fusion.yaml")
    tout = LaunchConfiguration("tout")
    camera = LaunchConfiguration("camera")
    return LaunchDescription([
        DeclareLaunchArgument("tout", default_value="false", description="lancer aussi le lidar et YOLO"),
        DeclareLaunchArgument("camera", default_value="avant_gauche"),
        DeclareLaunchArgument("rviz", default_value="false", description="ouvrir RViz (config rviz/fusion.rviz)"),
        Node(package="rviz2", executable="rviz2", name="rviz_fusion", output="log",
             arguments=["-d", os.path.join(get_package_share_directory("fusion"), "rviz", "fusion.rviz")],
             parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("lidar"), "launch", "lidar.launch.py")),
            condition=IfCondition(tout)),
        Node(package="vue_360", executable="detection_yolo.py", name="detection_yolo", output="screen",
             parameters=[{"camera": camera, "use_sim_time": True}], condition=IfCondition(tout)),
        Node(package="fusion", executable="fusion_objets.py", name="fusion_objets", output="screen",
             parameters=[config, {"camera": camera, "use_sim_time": True}]),
    ])
