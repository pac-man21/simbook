cmake_minimum_required(VERSION 3.20)
project(simbook VERSION 0.1.0 LANGUAGES CXX)

# Default to an optimised build: timings from a debug build mean nothing.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The library is header-only, so it is an INTERFACE target: there is nothing
# to compile, it only passes the include path, the language standard and
# OpenMP on to whatever links against it.
add_library(simbook INTERFACE)
target_include_directories(simbook INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(simbook INTERFACE cxx_std_20)

option(SIMBOOK_OPENMP "Run the N-body force loops in parallel with OpenMP" ON)
if(SIMBOOK_OPENMP)
  find_package(OpenMP)
endif()
if(SIMBOOK_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(simbook INTERFACE OpenMP::OpenMP_CXX)
else()
  # Without OpenMP the "#pragma omp" lines are ignored and the code runs on
  # one thread. Silence the warning about them.
  target_compile_options(simbook INTERFACE -Wno-unknown-pragmas)
endif()

# -DSIMBOOK_SANITIZE=ON builds everything with the address and
# undefined-behaviour sanitizers. Slow, but it catches out-of-bounds indexing.
option(SIMBOOK_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
if(SIMBOOK_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

foreach(study integrator_study tree_study eikonal_study montecarlo_study)
  add_executable(${study} studies/${study}.cpp)
  target_link_libraries(${study} PRIVATE simbook)
endforeach()

# The GPU study needs OpenCL (on Ubuntu: the ocl-icd-opencl-dev package, plus
# the graphics driver). It is left out if OpenCL is not installed.
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
  add_executable(gpu_study studies/gpu_study.cpp)
  target_link_libraries(gpu_study PRIVATE simbook OpenCL::OpenCL)
else()
  message(STATUS "OpenCL not found: gpu_study will not be built")
endif()

add_executable(galaxy_collision demos/galaxy_collision/galaxy_collision.cpp)
target_link_libraries(galaxy_collision PRIVATE simbook)

add_executable(tsunami demos/tsunami/tsunami.cpp)
target_link_libraries(tsunami PRIVATE simbook)
