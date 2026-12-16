cmake_minimum_required(VERSION 3.8)
project(fusion)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

install(PROGRAMS
  scripts/fusion_objets.py
  scripts/imm_ukf.py
  scripts/camera_modele.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
