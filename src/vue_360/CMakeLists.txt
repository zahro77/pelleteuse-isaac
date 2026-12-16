cmake_minimum_required(VERSION 3.8)
project(vue_360)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

install(PROGRAMS
  scripts/stitching_360.py
  scripts/geometrie.py
  scripts/mesurer_pelle.py
  scripts/profondeur.py
  scripts/interface_360.py
  scripts/projection_lidar_camera.py
  scripts/detection_yolo.py
  scripts/enregistrement_dataset_camera.py
  scripts/filtres_image.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config masques ia
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
