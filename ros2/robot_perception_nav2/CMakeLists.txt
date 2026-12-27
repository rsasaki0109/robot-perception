cmake_minimum_required(VERSION 3.16)
project(robot_perception_nav2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(derived_object_msgs REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(${PROJECT_NAME} SHARED src/tracks_layer.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC include)
target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)
target_link_libraries(${PROJECT_NAME} PUBLIC
  rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle tf2::tf2 tf2_ros::tf2_ros
  pluginlib::pluginlib ${derived_object_msgs_TARGETS})
if(TARGET nav2_costmap_2d::nav2_costmap_2d_core)
  target_link_libraries(${PROJECT_NAME} PUBLIC nav2_costmap_2d::nav2_costmap_2d_core)
else()  # Humble
  target_include_directories(${PROJECT_NAME} PUBLIC ${nav2_costmap_2d_INCLUDE_DIRS})
  target_link_libraries(${PROJECT_NAME} PUBLIC ${nav2_costmap_2d_LIBRARIES})
endif()

install(TARGETS ${PROJECT_NAME} DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
pluginlib_export_plugin_description_file(nav2_costmap_2d costmap_plugins.xml)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_tracks_layer test/test_tracks_layer.cpp)
  target_link_libraries(test_tracks_layer ${PROJECT_NAME})
endif()

ament_package()
