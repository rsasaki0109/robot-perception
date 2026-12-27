cmake_minimum_required(VERSION 3.16)
project(robot_perception_examples)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(derived_object_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

add_executable(track_receiver src/track_receiver.cpp)
target_compile_options(track_receiver PRIVATE -Wall -Wextra)
target_link_libraries(track_receiver
  rclcpp::rclcpp ${derived_object_msgs_TARGETS} ${diagnostic_msgs_TARGETS})
install(TARGETS track_receiver DESTINATION lib/${PROJECT_NAME})

ament_package()
