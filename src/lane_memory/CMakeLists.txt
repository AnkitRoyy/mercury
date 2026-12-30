cmake_minimum_required(VERSION 3.8)
project(lane_memory)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(pluginlib REQUIRED)
find_package(nav2_core REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_mppi_controller REQUIRED)
find_package(nav2_util REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(lane_memory_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(xtensor REQUIRED)
find_package(xsimd REQUIRED)

add_library(lane_memory_critics SHARED
  src/lane_cross_critic.cpp
  src/lane_influence_critic.cpp
)

target_include_directories(lane_memory_critics PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# Match nav2_mppi_controller 1.1.20 xtensor + 32-byte xsimd AVX2 ABI
target_compile_options(lane_memory_critics PRIVATE -O3 -mavx2 -mfma)
target_link_libraries(lane_memory_critics
  xtensor
  xtensor::use_xsimd
)

ament_target_dependencies(lane_memory_critics
  rclcpp
  rclcpp_lifecycle
  pluginlib
  nav2_core
  nav2_costmap_2d
  nav2_mppi_controller
  nav2_util
  geometry_msgs
  lane_memory_msgs
)

pluginlib_export_plugin_description_file(nav2_mppi_controller lane_memory_plugins.xml)

add_executable(clock_throttle src/clock_throttle.cpp)
ament_target_dependencies(clock_throttle rclcpp rosgraph_msgs)

install(TARGETS lane_memory_critics
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS clock_throttle
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(FILES lane_memory_plugins.xml
  DESTINATION share/${PROJECT_NAME}
)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  lane_memory/lane_memory_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME lane_memory_node
)

install(PROGRAMS
  lane_memory/cmd_safety_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME cmd_safety_node
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_segment_risk test/test_segment_risk.cpp)
  target_include_directories(test_segment_risk PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_compile_options(test_segment_risk PRIVATE -O3 -mavx2 -mfma)
  target_link_libraries(test_segment_risk xtensor xtensor::use_xsimd)

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_memory_core test/test_memory_core.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

ament_export_include_directories(include)
ament_export_libraries(lane_memory_critics)
ament_export_dependencies(
  rclcpp
  rclcpp_lifecycle
  pluginlib
  nav2_core
  nav2_costmap_2d
  nav2_mppi_controller
  nav2_util
  geometry_msgs
  lane_memory_msgs
)

ament_package()
