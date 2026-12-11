cmake_minimum_required(VERSION 3.8)
project(lidar)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

install(PROGRAMS
  scripts/suppression_sol.py
  scripts/detection_obstacles.py
  scripts/detection_ia.py
  scripts/pointpillars.py
  scripts/formes.py
  scripts/enregistrement_dataset.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
