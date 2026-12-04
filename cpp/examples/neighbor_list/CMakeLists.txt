# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

include(../set_cuda_architecture.cmake)

# initialize cuda architecture
rapids_cuda_init_architectures(neighbor_list)

project(
  neighbor_list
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

list(APPEND CUDF_CUDA_FLAGS --expt-extended-lambda --expt-relaxed-constexpr)

# This macro is used to create object libraries for JIT compilation fragments, and embed them into
# the executable.
macro(add_fragment)
  set(TARGET ${ARGV0})
  set(OPTIONS)
  set(ONE_VALUE_ARGS FRAGMENT SOURCE)
  set(MULTI_VALUE_ARGS INCLUDE_DIRECTORIES LINK_LIBRARIES DEFINITIONS)
  cmake_parse_arguments(ARG "${OPTIONS}" "${ONE_VALUE_ARGS}" "${MULTI_VALUE_ARGS}" ${ARGN})

  if(NOT ARG_FRAGMENT)
    message(FATAL_ERROR "add_fragment requires FRAGMENT argument")
  endif()

  if(NOT ARG_SOURCE)
    message(FATAL_ERROR "add_fragment requires SOURCE argument")
  endif()

  set(OBJECT_ID ${TARGET}_${ARG_FRAGMENT})
  add_library(${OBJECT_ID} OBJECT ${ARG_SOURCE})

  if(ARG_INCLUDE_DIRECTORIES)
    target_include_directories(${OBJECT_ID} PRIVATE ${ARG_INCLUDE_DIRECTORIES})
  endif()

  if(ARG_LINK_LIBRARIES)
    target_link_libraries(${OBJECT_ID} PRIVATE ${ARG_LINK_LIBRARIES})
  endif()

  if(ARG_DEFINITIONS)
    target_compile_definitions(${OBJECT_ID} PRIVATE ${ARG_DEFINITIONS})
  endif()

  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0.0)
    set(LTO_ARCHITECTURE 75)
  else()
    set(LTO_ARCHITECTURE 70)
    # CUDF_LTO_ARCHITECTURE defaults to 70 (Volta) prior to CUDA 13 so that LTO fragments still link
    # on GPUs cudf supports under CUDA 12. nvcc 12.x warns that offline compilation for
    # architectures prior to 75 is deprecated.
    target_compile_options(
      ${OBJECT_ID} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>"
    )
  endif()

  set_target_properties(
    ${OBJECT_ID}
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

  rtcx_embed_blob(
    ${TARGET} FILE $<TARGET_OBJECTS:${OBJECT_ID}> DEST fragments/${ARG_FRAGMENT}.fatbin ID
    ${ARG_FRAGMENT}
  )
endmacro()

# Compile the UDFs ahead of time and embed them so they can be linked at runtime. The geometry
# helpers live in their own fragment and are linked into every UDF that calls them.
rtcx_add_embed(neighbor_list_fragments)
add_fragment(
  neighbor_list_fragments FRAGMENT geometry SOURCE fragments/geometry.cu LINK_LIBRARIES cudf::cudf
)
add_fragment(
  neighbor_list_fragments FRAGMENT udfs SOURCE fragments/udfs.cu LINK_LIBRARIES cudf::cudf
)
rtcx_embed(
  neighbor_list_fragments COMPRESSION none OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/embed"
)

# Host utilities and the embedded UDF fragments, shared by the implementations and the driver.
add_library(
  neighbor_list_utils STATIC common_utils.cpp
                             ${neighbor_list_fragments_SOURCE_DIR}/neighbor_list_fragments.s
)
target_compile_features(neighbor_list_utils PUBLIC cxx_std_20)
target_include_directories(
  neighbor_list_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${neighbor_list_fragments_SOURCE_DIR}
)
target_link_libraries(
  neighbor_list_utils
  PUBLIC cudf::cudf
  PRIVATE $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)
add_dependencies(neighbor_list_utils neighbor_list_fragments)

# Implementations library
add_library(
  neighbor_list_implementations STATIC
  implementations/chained_primitives.cpp implementations/jit_ast.cpp implementations/fused_jit.cpp
  implementations/handwritten_kernel.cu
)
target_compile_options(
  neighbor_list_implementations PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)
target_link_libraries(
  neighbor_list_implementations
  PUBLIC neighbor_list_utils
  PRIVATE $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)

add_executable(neighbor_list neighbor_list.cpp)
target_link_libraries(
  neighbor_list PRIVATE neighbor_list_implementations $<BUILD_LOCAL_INTERFACE:nvtx3::nvtx3-cpp>
)
install(TARGETS neighbor_list DESTINATION bin/examples/libcudf/neighbor_list)

# Generates larger inputs on the GPU; the example itself only reads parquet files.
add_executable(particles_generator particles_generator.cu)
target_compile_features(particles_generator PRIVATE cxx_std_20)
target_link_libraries(particles_generator PRIVATE cudf::cudf)
install(TARGETS particles_generator DESTINATION bin/examples/libcudf/neighbor_list)

install(FILES ${CMAKE_CURRENT_LIST_DIR}/particles.parquet
        DESTINATION bin/examples/libcudf/neighbor_list
)
