cmake_minimum_required(VERSION 3.16)
project(flight_safety CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No fused multiply-add and no -ffast-math: results must match Python on every machine.
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -ffp-contract=off)

add_library(flight_safety SHARED src/flight_safety.cpp src/c_api.cpp)
set_target_properties(flight_safety PROPERTIES CXX_VISIBILITY_PRESET hidden)

add_executable(bench src/bench.cpp src/flight_safety.cpp)
