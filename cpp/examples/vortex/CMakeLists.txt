# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

cmake_minimum_required(VERSION 4.3)
project(vortex LANGUAGES CXX CUDA)

find_package(cudf CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(VORTEX_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../vortex"
    CACHE PATH "Vortex checkout"
)
set(vortex_include "${VORTEX_SOURCE_DIR}/vortex-ffi/cinclude")
set(vortex_cuda_include "${VORTEX_SOURCE_DIR}/vortex-cuda/ffi/cinclude")
if(NOT EXISTS "${vortex_include}/vortex.h" OR NOT EXISTS "${vortex_cuda_include}/vortex_cuda.h")
  message(FATAL_ERROR "Set VORTEX_SOURCE_DIR to the Vortex checkout containing both FFI headers.")
endif()

set(VORTEX_CARGO_TARGET_DIR
    "$ENV{CARGO_TARGET_DIR}"
    CACHE STRING "Vortex Cargo target directory"
)
if(NOT VORTEX_CARGO_TARGET_DIR)
  set(VORTEX_CARGO_TARGET_DIR target)
endif()
cmake_path(ABSOLUTE_PATH VORTEX_CARGO_TARGET_DIR BASE_DIRECTORY "${VORTEX_SOURCE_DIR}")

# Link only the CUDA FFI, which exports both Vortex APIs.
#
# A Vortex handle is valid only in the Rust library that created it.
find_library(
  VORTEX_CUDA_FFI_LIBRARY
  NAMES vortex_cuda_ffi
  PATHS "${VORTEX_CARGO_TARGET_DIR}/release" "${VORTEX_CARGO_TARGET_DIR}/debug"
  NO_DEFAULT_PATH NO_CACHE REQUIRED
)

add_executable(vortex vortex.cpp)
set_target_properties(vortex PROPERTIES CXX_SCAN_FOR_MODULES OFF INSTALL_RPATH_USE_LINK_PATH ON)
target_compile_features(vortex PRIVATE cxx_std_20)
target_include_directories(vortex PRIVATE "${vortex_include}" "${vortex_cuda_include}")
target_link_libraries(vortex PRIVATE cudf::cudf CUDA::cudart "${VORTEX_CUDA_FFI_LIBRARY}")
install(TARGETS vortex DESTINATION bin/examples/libcudf/vortex)
