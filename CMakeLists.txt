cmake_minimum_required(VERSION 3.16)

project(RealTimeSemanticSLAM
        VERSION 0.1.0
        DESCRIPTION "Real-Time Semantic SLAM for Indoor 3D Mapping"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
                 Debug Release RelWithDebInfo MinSizeRel)
endif()

# Keep every executable and shared library in one predictable place. On Windows
# this also puts the OpenCV DLLs next to the binaries that need them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Helps clangd and other tooling understand the project.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RTSLAM_BUILD_APPS "Build the command line applications" ON)
option(RTSLAM_BUILD_TESTS "Build automated tests" ON)
option(RTSLAM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

if(RTSLAM_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(cpp)

message(STATUS "${PROJECT_NAME} ${PROJECT_VERSION}")
message(STATUS "  build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "  apps       : ${RTSLAM_BUILD_APPS}")
message(STATUS "  tests      : ${RTSLAM_BUILD_TESTS}")
