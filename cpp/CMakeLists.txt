cmake_minimum_required(VERSION 3.16)

# Allows this directory to be configured directly, not only through the root
# CMakeLists.txt.
if(NOT DEFINED PROJECT_NAME)
    project(rtslam_cpp VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    option(RTSLAM_BUILD_APPS "Build the command line applications" ON)
    option(RTSLAM_BUILD_TESTS "Build automated tests" ON)
    option(RTSLAM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
endif()

find_package(OpenCV REQUIRED COMPONENTS
    core imgproc highgui videoio calib3d features2d dnn)
message(STATUS "  OpenCV     : ${OpenCV_VERSION} (${OpenCV_DIR})")

# Warning flags shared by every target in this directory.
if(MSVC)
    set(RTSLAM_WARNING_FLAGS /W4 /permissive-)
    if(RTSLAM_WARNINGS_AS_ERRORS)
        list(APPEND RTSLAM_WARNING_FLAGS /WX)
    endif()
else()
    set(RTSLAM_WARNING_FLAGS -Wall -Wextra -Wpedantic -Wshadow
                             -Wnon-virtual-dtor)
    if(RTSLAM_WARNINGS_AS_ERRORS)
        list(APPEND RTSLAM_WARNING_FLAGS -Werror)
    endif()
endif()

# ----------------------------------------------------------------------------
# rtslam_core: reusable building blocks shared by all applications.
# ----------------------------------------------------------------------------
add_library(rtslam_core STATIC
    src/video_source.cpp
    src/video_pipeline.cpp
    src/display_stage.cpp
    src/pipeline_config.cpp
    src/camera_calibration.cpp
    src/undistort_stage.cpp
    src/orb_features.cpp
    src/feature_match_stage.cpp
    src/visual_odometry.cpp
    src/visual_odometry_stage.cpp
    src/sparse_map.cpp
    src/mapping_stage.cpp
    src/loop_closure.cpp
    src/loop_closure_stage.cpp
    src/pose_graph.cpp
    src/pose_graph_stage.cpp
    src/semantic.cpp
    src/semantic_dnn.cpp
    src/semantic_stage.cpp
    src/semantic_fusion.cpp
)

target_include_directories(rtslam_core
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

# Silences warnings coming from OpenCV headers themselves.
target_include_directories(rtslam_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})

target_link_libraries(rtslam_core PUBLIC ${OpenCV_LIBS})
target_compile_options(rtslam_core PRIVATE ${RTSLAM_WARNING_FLAGS})
set_target_properties(rtslam_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ----------------------------------------------------------------------------
# Applications
# ----------------------------------------------------------------------------
if(RTSLAM_BUILD_APPS)
    add_executable(video_pipeline apps/video_pipeline_app.cpp)
    target_link_libraries(video_pipeline PRIVATE rtslam_core)
    target_compile_options(video_pipeline PRIVATE ${RTSLAM_WARNING_FLAGS})

    add_executable(camera_calibration apps/camera_calibration_app.cpp)
    target_link_libraries(camera_calibration PRIVATE rtslam_core)
    target_compile_options(camera_calibration PRIVATE ${RTSLAM_WARNING_FLAGS})
endif()

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
if(RTSLAM_BUILD_TESTS)
    add_executable(stage2_tests tests/stage2_tests.cpp)
    target_link_libraries(stage2_tests PRIVATE rtslam_core)
    target_compile_options(stage2_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage2_tests COMMAND stage2_tests)

    add_executable(stage3_tests tests/stage3_tests.cpp)
    target_link_libraries(stage3_tests PRIVATE rtslam_core)
    target_compile_options(stage3_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage3_tests COMMAND stage3_tests)

    add_executable(stage4_tests tests/stage4_tests.cpp)
    target_link_libraries(stage4_tests PRIVATE rtslam_core)
    target_compile_options(stage4_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage4_tests COMMAND stage4_tests)

    add_executable(stage5_tests tests/stage5_tests.cpp)
    target_link_libraries(stage5_tests PRIVATE rtslam_core)
    target_compile_options(stage5_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage5_tests COMMAND stage5_tests)

    add_executable(stage6_tests tests/stage6_tests.cpp)
    target_link_libraries(stage6_tests PRIVATE rtslam_core)
    target_compile_options(stage6_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage6_tests COMMAND stage6_tests)

    add_executable(stage7_tests tests/stage7_tests.cpp)
    target_link_libraries(stage7_tests PRIVATE rtslam_core)
    target_compile_options(stage7_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage7_tests COMMAND stage7_tests)

    add_executable(stage8_tests tests/stage8_tests.cpp)
    target_link_libraries(stage8_tests PRIVATE rtslam_core)
    target_compile_options(stage8_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage8_tests COMMAND stage8_tests)

    add_executable(stage9_tests tests/stage9_tests.cpp)
    target_link_libraries(stage9_tests PRIVATE rtslam_core)
    target_compile_options(stage9_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage9_tests COMMAND stage9_tests)
    set_tests_properties(stage9_tests PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(stage10_tests tests/stage10_tests.cpp)
    target_link_libraries(stage10_tests PRIVATE rtslam_core)
    target_compile_options(stage10_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage10_tests COMMAND stage10_tests)
    set_tests_properties(stage10_tests PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    add_executable(stage11_tests tests/stage11_tests.cpp)
    target_link_libraries(stage11_tests PRIVATE rtslam_core)
    target_compile_options(stage11_tests PRIVATE ${RTSLAM_WARNING_FLAGS})
    add_test(NAME stage11_tests COMMAND stage11_tests)
endif()
