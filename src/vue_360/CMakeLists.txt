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
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config masques
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
