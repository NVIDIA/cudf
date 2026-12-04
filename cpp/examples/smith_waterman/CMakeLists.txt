# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

include(../set_cuda_architecture.cmake)

# initialize cuda architecture
rapids_cuda_init_architectures(smith_waterman)

project(
  smith_waterman
  VERSION 0.0.1
  LANGUAGES CXX CUDA ASM
)

include(../fetch_dependencies.cmake)

include(rapids-cmake)
rapids_cmake_build_type("Release")

# Fetch librtcx and its dependencies
find_package(CUDAToolkit REQUIRED)
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/thirdparty/get_rtcx.cmake)

# For now, disable CMake's automatic module scanning for C++ files. There is an sccache bug in the
# version RAPIDS uses in CI that causes it to handle the resulting -M* flags incorrectly with
# gcc>=14. We can remove this once we upgrade to a newer sccache version.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0.0)
  set(LTO_ARCHITECTURE 75)
else()
  set(LTO_ARCHITECTURE 70)
endif()

# Compile the UDF entry points ahead of time into an LTO fatbin
add_library(smith_waterman_udfs OBJECT fragments/udfs.cu)
target_link_libraries(smith_waterman_udfs PRIVATE cudf::cudf)
if(LTO_ARCHITECTURE EQUAL 70)
  # CUDF_LTO_ARCHITECTURE defaults to 70 (Volta) prior to CUDA 13 so that LTO fragments still link
  # on GPUs cudf supports under CUDA 12. nvcc 12.x warns that offline compilation for architectures
  # prior to 75 is deprecated.
  target_compile_options(
    smith_waterman_udfs PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>"
  )
endif()
set_target_properties(
  smith_waterman_udfs
  PROPERTIES CUDA_SEPARABLE_COMPILATION ON
             CUDA_FATBIN_COMPILATION ON
             POSITION_INDEPENDENT_CODE ON
             INTERPROCEDURAL_OPTIMIZATION ON
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS ON
             CXX_VISIBILITY_PRESET hidden
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             CUDA_VISIBILITY_PRESET hidden
             CUDA_ARCHITECTURES ${LTO_ARCHITECTURE}-real
)

# Embed the `udfs` fatbin, and the `scoring` fragment's source and headers as text for runtime
# compilation
rtcx_add_embed(smith_waterman_fragments)
rtcx_embed_blob(
  smith_waterman_fragments FILE $<TARGET_OBJECTS:smith_waterman_udfs> DEST fragments/udfs.fatbin ID
  udfs
)
rtcx_embed_blob(
  smith_waterman_fragments FILE ${CMAKE_CURRENT_LIST_DIR}/fragments/scoring.cu DEST
  sources/scoring.cu ID scoring_source
)
rtcx_embed_blob(
  smith_waterman_fragments FILE ${CMAKE_CURRENT_LIST_DIR}/fragments/scoring.cuh DEST
  sources/scoring.cuh ID scoring_header
)
rtcx_embed_blob(
  smith_waterman_fragments FILE ${CMAKE_CURRENT_LIST_DIR}/fragments/constants.hpp DEST
  sources/constants.hpp ID constants_header
)
rtcx_embed(
  smith_waterman_fragments COMPRESSION none OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/embed"
)

# Host utilities and the embedded fragments, shared by the implementations and the driver
add_library(
  smith_waterman_utils STATIC common_utils.cpp
                              ${smith_waterman_fragments_SOURCE_DIR}/smith_waterman_fragments.s
)
target_compile_features(smith_waterman_utils PUBLIC cxx_std_20)
target_include_directories(
  smith_waterman_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${smith_waterman_fragments_SOURCE_DIR}
)
target_link_libraries(
  smith_waterman_utils
  PUBLIC cudf::cudf
  PRIVATE $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)
add_dependencies(smith_waterman_utils smith_waterman_fragments)

# Implementations library
add_library(
  smith_waterman_implementations STATIC implementations/materialized.cpp
                                        implementations/fused_jit.cpp
)
target_link_libraries(
  smith_waterman_implementations
  PUBLIC smith_waterman_utils
  PRIVATE $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)

add_executable(smith_waterman smith_waterman.cpp)
target_link_libraries(
  smith_waterman PRIVATE smith_waterman_implementations $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)
install(TARGETS smith_waterman DESTINATION bin/examples/libcudf/smith_waterman)

# Generates larger inputs on the GPU; the example itself only reads parquet files.
add_executable(reads_generator reads_generator.cu)
target_compile_features(reads_generator PRIVATE cxx_std_20)
target_include_directories(reads_generator PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(reads_generator PRIVATE cudf::cudf)
install(TARGETS reads_generator DESTINATION bin/examples/libcudf/smith_waterman)

install(FILES ${CMAKE_CURRENT_LIST_DIR}/reads.parquet ${CMAKE_CURRENT_LIST_DIR}/reference.parquet
        DESTINATION bin/examples/libcudf/smith_waterman
)
