cmake_minimum_required(VERSION 3.16)
project(odometry CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow)

find_package(Eigen3 REQUIRED NO_MODULE)     # matrices, headers only: apt install libeigen3-dev

# The estimator. Knows nothing about pictures, only about points that were followed through them.
add_library(odometry SHARED src/c_api.cpp src/filter.cpp src/imu.cpp src/landmark.cpp)
target_link_libraries(odometry PRIVATE Eigen3::Eigen)
set_target_properties(odometry PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# The tracker. Follows points through pictures. Skipped where OpenCV's headers are missing.
find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs video calib3d)
if(OpenCV_FOUND)
  add_library(tracker SHARED src/tracker.cpp)
  target_include_directories(tracker SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(tracker PRIVATE ${OpenCV_LIBS})
  set_target_properties(tracker PROPERTIES CXX_VISIBILITY_PRESET hidden)
else()
  message(WARNING "OpenCV not found: only the estimator is built, recordings cannot be tracked")
endif()

enable_testing()
add_executable(odometry_test src/test.cpp src/filter.cpp src/imu.cpp src/landmark.cpp)
target_link_libraries(odometry_test PRIVATE Eigen3::Eigen)
add_test(NAME odometry_test COMMAND odometry_test)
