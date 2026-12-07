"""
Vue 360 autour de la pelle : stitching des 4 cameras + interface Qt.

  ros2 launch vue_360 vue_360.launch.py                    # stitching + interface
  ros2 launch vue_360 vue_360.launch.py interface:=false   # stitching seul (RViz)
  ros2 run vue_360 interface_360.py                        # interface seule

Topics : /excavator/vue_360/panorama (+ debug /excavator/vue_360/coutures et /excavator/vue_360/dessus)
Parametres : config/vue_360.yaml
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory("vue_360"), "config", "vue_360.yaml")
    with open(config) as f:
        p = yaml.safe_load(f)["vue_360"]["ros__parameters"]
    # l'interface doit connaitre le cadrage du panorama et la position de l'oeil
    commun = {k: p[k] for k in ("elev_min_deg", "elev_max_deg", "oeil_x", "oeil_y")}
    return LaunchDescription([
        DeclareLaunchArgument("interface", default_value="true", description="ouvrir l'interface Qt"),
        Node(package="vue_360", executable="stitching_360.py", name="vue_360", output="screen",
             parameters=[config, {"use_sim_time": True}]),
        Node(package="vue_360", executable="interface_360.py", name="interface_360", output="screen",
             parameters=[commun], condition=IfCondition(LaunchConfiguration("interface"))),
    ])
