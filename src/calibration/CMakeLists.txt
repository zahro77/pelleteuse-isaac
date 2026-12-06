cmake_minimum_required(VERSION 3.8)
project(calibration)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

install(PROGRAMS
  scripts/calibration_intrinseque.py
  scripts/calibration_extrinseque.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
