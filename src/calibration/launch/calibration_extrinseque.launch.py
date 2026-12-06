"""
Lance le noeud extrinseque (TF calibrees upper_carriage -> cam_<camera>_optical_calib
+ pose de la cible ChArUco) et 4 redressements en perspective dont il a besoin.

Ces redressements publient sur image_rect_perspective, avec des noms de noeuds propres :
ils ne touchent pas aux image_rect (panorama ou autre) deja affiches dans RViz.

  ros2 launch calibration calibration_extrinseque.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node

CAMERAS = ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"]


def generate_launch_description():
    intrinseques = [
        Node(
            package="calibration",
            executable="calibration_intrinseque.py",
            name=f"calibration_intrinseque_{cam}_perspective",
            output="screen",
            parameters=[{"camera": cam, "projection": "perspective", "suffixe": "_perspective",
                         "use_sim_time": True}],
        )
        for cam in CAMERAS
    ]
    extrinseque = Node(
        package="calibration",
        executable="calibration_extrinseque.py",
        name="calibration_extrinseque",
        output="screen",
        parameters=[{"cameras": CAMERAS, "suffixe": "_perspective", "use_sim_time": True}],
    )
    return LaunchDescription(intrinseques + [extrinseque])
