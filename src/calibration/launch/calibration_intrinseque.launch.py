"""
Lance le redressement intrinseque des cameras Owl.

  ros2 launch calibration calibration_intrinseque.launch.py                       # les 4 cameras
  ros2 launch calibration calibration_intrinseque.launch.py camera:=avant_gauche  # une seule
  ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama  # tout le champ
  ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama stabilisation:=true
      # horizon a niveau meme quand la pelle penche (IMU /excavator/imu + calibration extrinseque)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAMERAS = ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"]


def noeuds(context):
    camera = LaunchConfiguration("camera").perform(context)
    projection = LaunchConfiguration("projection").perform(context)
    champ = float(LaunchConfiguration("champ_deg").perform(context))
    stab = LaunchConfiguration("stabilisation").perform(context).lower() in ("true", "1", "oui")
    liste = CAMERAS if camera == "toutes" else [camera]
    return [
        Node(
            package="calibration",
            executable="calibration_intrinseque.py",
            name=f"calibration_intrinseque_{cam}",
            output="screen",
            parameters=[{"camera": cam, "projection": projection, "champ_deg": champ,
                         "stabilisation": stab, "use_sim_time": True}],
        )
        for cam in liste
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("camera", default_value="toutes",
                              description="avant_gauche, avant_droite, arriere_gauche, arriere_droite ou toutes"),
        DeclareLaunchArgument("projection", default_value="perspective",
                              description="perspective, panorama ou cylindrique"),
        DeclareLaunchArgument("champ_deg", default_value="120.0",
                              description="champ horizontal de la vue perspective (deg)"),
        DeclareLaunchArgument("stabilisation", default_value="false",
                              description="true : vue a niveau (gravite) avec l'IMU de la tourelle"),
        OpaqueFunction(function=noeuds),
    ])
