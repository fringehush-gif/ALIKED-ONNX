cmake_minimum_required(VERSION 3.16)
project(aliked_cpp_test VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options
option(USE_CUDA "Enable CUDA support for ONNX Runtime" OFF)
option(BUILD_TESTS "Build test executable" ON)

# Find required packages
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# Find ONNX Runtime
# Try pkg-config first
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(ONNXRUNTIME QUIET libonnxruntime)
    if(ONNXRUNTIME_FOUND)
        # Use the full library path from pkg-config
        set(ONNXRUNTIME_LIBRARIES ${pkgcfg_lib_ONNXRUNTIME_onnxruntime})
    endif()
endif()

# If not found via pkg-config, try to find it manually
if(NOT ONNXRUNTIME_FOUND)
    find_path(ONNXRUNTIME_INCLUDE_DIRS
        NAMES onnxruntime_cxx_api.h
        PATHS
            /usr/local/include/onnxruntime
            /usr/include/onnxruntime
            /opt/homebrew/include/onnxruntime
            $ENV{ONNXRUNTIME_ROOT}/include
    )
    find_library(ONNXRUNTIME_LIBRARIES
        NAMES onnxruntime
        PATHS
            /usr/local/lib
            /usr/lib
            /opt/homebrew/lib
            $ENV{ONNXRUNTIME_ROOT}/lib
    )
    if(ONNXRUNTIME_INCLUDE_DIRS AND ONNXRUNTIME_LIBRARIES)
        set(ONNXRUNTIME_FOUND TRUE)
    endif()
endif()

if(NOT ONNXRUNTIME_FOUND)
    message(FATAL_ERROR "ONNX Runtime not found. Please install it or set ONNXRUNTIME_ROOT environment variable.")
endif()

message(STATUS "Found ONNX Runtime: ${ONNXRUNTIME_LIBRARIES}")
message(STATUS "ONNX Runtime includes: ${ONNXRUNTIME_INCLUDE_DIRS}")
message(STATUS "Found OpenCV: ${OpenCV_VERSION}")
message(STATUS "Found Eigen3: ${EIGEN3_VERSION_STRING}")

# For loading .npz files
# cnpy library (header-only usage or we'll implement minimal loading)

# Create the ALIKED library
add_library(aliked_inference STATIC
    src/padder.cpp
    src/post_processing.cpp
    src/aliked_inference.cpp
    src/matcher.cpp
)

target_include_directories(aliked_inference PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIRS}
)

target_link_libraries(aliked_inference PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
    ${ONNXRUNTIME_LIBRARIES}
)

# Test executable
if(BUILD_TESTS)
    add_executable(aliked_test src/main.cpp)

    target_link_libraries(aliked_test PRIVATE
        aliked_inference
    )

    # Copy test data
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/data
         DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

# Install targets
install(TARGETS aliked_inference
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/
    DESTINATION include/aliked
)
