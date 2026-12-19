# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# ##################################################################################################
# enable testing ################################################################################
# ##################################################################################################
enable_testing()

include(rapids-test)
rapids_test_init()

add_library(cudf_test_helpers utilities/testing_main.cpp)
set_target_properties(
  cudf_test_helpers PROPERTIES INSTALL_RPATH "\$ORIGIN" POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(
  cudf_test_helpers
  PUBLIC cudf::cudftestutil
  PRIVATE cudf::cudftestutil_impl
)
cudf_link_test_frameworks(cudf_test_helpers ${BUILD_SHARED_LIBS} GTest::gmock GTest::gtest)
target_compile_definitions(cudf_test_helpers PUBLIC CUDF_USE_PRIVATE_TEST_STARTUP)

if(BUILD_SHARED_LIBS)
  install(
    TARGETS cudf_test_helpers
    LIBRARY DESTINATION ${lib_dir}
            COMPONENT testing
            EXCLUDE_FROM_ALL
  )
endif()

# ##################################################################################################
# **Note about test memory usage:**
#
# We design the test suite to run in CI with max parallelism on GPUs with 16 GB of memory or more.
# Tests are assigned GPU memory percentages to enable safe parallel execution. We draw an arbitrary
# line that tests are allowed to run in parallel if they consume less than 1 GB of peak GPU memory,
# and are run serially otherwise. This allows up to 14 tests in parallel on a 16 GB GPU with a bit
# of room for overhead. (14 * 7% is 98%, and we are required to use integer percentages.) Therefore,
# tests are assigned 7% of the GPU by default, and 100% if they use >=1 GB of memory. ctest won't
# schedule more than 100% of the GPU, so at most 14 tests in parallel. This means on a 16 GB GPU, we
# can safely run `ctest -jN` with N>=14.
#
# **Guidelines:**
#
# * Tests using <=1 GB: Use default (7%)
# * Tests using >1 GB: Add the test to `_cudf_full_gpu_tests` to reserve the entire GPU
#
# Marking large tests with PERCENT 100 prevents memory oversubscription and ensures only one large
# test runs at a time, while smaller tests can still run in parallel.
#
# The peak memory usage of all tests can be determined with cpp/scripts/gtest_memory_usage.sh.
# ##################################################################################################

# Declares the tests that are listed in a JSON file. The JSON file is the source of truth for the
# test names and the sources of each test:
#
# { "tests": { "<NAME>": { "srcs": ["<source>", ...] }, ... } }
#
function(AddJSONTests)
  set(options)
  set(one_value FILE STREAM_MODE)
  set(multi_value)
  cmake_parse_arguments(_CUDF_JSON "${options}" "${one_value}" "${multi_value}" ${ARGN})

  if(NOT DEFINED _CUDF_JSON_FILE)
    message(FATAL_ERROR "AddJSONTests requires FILE")
  endif()
  if(NOT DEFINED _CUDF_JSON_STREAM_MODE)
    set(_CUDF_JSON_STREAM_MODE cudf)
  endif()

  cmake_path(ABSOLUTE_PATH _CUDF_JSON_FILE BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  rapids_json_parse(_cudf_json FILE "${_CUDF_JSON_FILE}" OBJECTS tests)
  string(JSON _cudf_json_len LENGTH "${_cudf_json_tests}")
  if(_cudf_json_len EQUAL 0)
    return()
  endif()
  math(EXPR _cudf_json_last "${_cudf_json_len} - 1")

  # cmake-lint: disable=E1120
  foreach(_idx RANGE 0 ${_cudf_json_last})
    string(JSON _test_name MEMBER "${_cudf_json_tests}" ${_idx})
    rapids_json_parse(_cudf_json_test STRING "${_cudf_json_tests}" KEY ${_test_name} LISTS srcs)
    if(NOT DEFINED _cudf_json_test_srcs)
      message(FATAL_ERROR "${_CUDF_JSON_FILE}: test '${_test_name}' must have srcs")
    endif()

    add_executable(${_test_name} ${_cudf_json_test_srcs})
    set_target_properties(
      ${_test_name}
      PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${CUDF_BINARY_DIR}/gtests>"
                 INSTALL_RPATH "\$ORIGIN/../../../${lib_dir}"
                 CXX_STANDARD 20
                 CXX_STANDARD_REQUIRED ON
                 # For std:: support of __int128_t. Can be removed once using cuda::std
                 CXX_EXTENSIONS ON
                 CUDA_STANDARD 20
                 CUDA_STANDARD_REQUIRED ON
    )

    target_compile_definitions(
      ${_test_name} PRIVATE THRUST_FORCE_32_BIT_OFFSET_TYPE=1 CCCL_AVOID_SORT_UNROLL=1
    )

    target_link_libraries(
      ${_test_name} PRIVATE cudf_test_helpers nvtx3::nvtx3-cpp $<TARGET_NAME_IF_EXISTS:conda_env>
    )
    rapids_cuda_set_runtime(${_test_name} USE_STATIC ON)
    # The default GPU reservation. Use rapids_test_gpu_requirements to override it.
    rapids_test_add(
      NAME ${_test_name}
      COMMAND ${_test_name}
      GPUS 1
      PERCENT 7
      INSTALL_COMPONENT_SET testing
    )

    if(CUDF_BUILD_STREAMS_TEST_UTIL)
      set_tests_properties(
        ${_test_name}
        PROPERTIES
          ENVIRONMENT
          "GTEST_CUDF_STREAM_MODE=new_${_CUDF_JSON_STREAM_MODE}_default;LD_PRELOAD=$<TARGET_FILE:cudf_identify_stream_usage_mode_${_CUDF_JSON_STREAM_MODE}>"
      )
    endif()
  endforeach()
endfunction()

# ##################################################################################################
# dependencies  ###################################################################################
# ##################################################################################################

# No need to install Arrow libs when only the final test executables are shipped.
set(CUDF_INSTALL_LIBRARY_DEPS OFF)
set(CUDF_EXCLUDE_DEPS_FROM_ALL ON)
set(CUDF_EXCLUDE_DEPS_FROM_ALL_FLAG EXCLUDE_FROM_ALL)

# ##################################################################################################
# test sources ##################################################################################
# ##################################################################################################

include(${rapids-cmake-dir}/json/parse.cmake)

# The test names and sources are in the JSON files. Tests in stream_tests.json run with the testing
# stream mode.
AddJSONTests(FILE tests.json)
AddJSONTests(FILE stream_tests.json STREAM_MODE testing)

# These tests depend on a build option, so the condition is here and the sources are in JSON.
if(BUILD_DOCS_TESTS)
  AddJSONTests(FILE docs_tests.json)
endif()
if(CUDF_BUILD_STREAMS_TEST_UTIL)
  AddJSONTests(FILE stream_identification_tests.json)
endif()

# ##################################################################################################
# * test options ----------------------------------------------------------------------------------

# GPU reservation: these tests use more than 1 GB of GPU memory, so they reserve the whole GPU
set(_cudf_full_gpu_tests COPYING_TEST JOIN_TEST LARGE_STRINGS_CSV_TEST LARGE_STRINGS_TEST
                         PARQUET_LARGE_INPUT_TEST RESHAPE_TEST
)
foreach(_cudf_gpu_test IN LISTS _cudf_full_gpu_tests)
  rapids_test_gpu_requirements(
    ${_cudf_gpu_test}
    GPUS 1
    PERCENT 100
  )
endforeach()

# Compile definitions
add_library(roaring_definitions INTERFACE)
target_compile_definitions(
  roaring_definitions INTERFACE DISABLENEON=1 ROARING_DISABLE_X64=1 ROARING_DISABLE_AVX=1
                                CROARING_COMPILER_SUPPORTS_AVX512=0
)

# Include directories
target_include_directories(JIT_PARSER_TEST PRIVATE "$<BUILD_INTERFACE:${CUDF_SOURCE_DIR}/src>")

# Link libraries
target_link_libraries(DATA_CHUNK_SOURCE_TEST PRIVATE ZLIB::ZLIB)
if(TARGET DOCS_TEST)
  target_link_libraries(DOCS_TEST PRIVATE rtcx::rtcx)
endif()
target_link_libraries(INTEROP_TEST PRIVATE nanoarrow::nanoarrow)
target_link_libraries(PARQUET_READER_TEST PRIVATE roaring roaring_definitions)
target_link_libraries(ROARING_BITMAP_TEST PRIVATE roaring roaring_definitions)
target_link_libraries(STREAM_ROARING_BITMAP_TEST PRIVATE roaring roaring_definitions)

# ##################################################################################################
# * reduction UDF test fragments -------------------------------------------------------------------
rtcx_add_embed(cudf_reduce_test_embed)
add_fragment(cudf_reduce_test_embed FRAGMENT fragment SOURCE reductions/udfs/udf.cu)
rtcx_embed_blob(
  cudf_reduce_test_embed FILE "${CMAKE_CURRENT_SOURCE_DIR}/reductions/udfs/udf.cu" DEST
  cudf/src/reductions/udfs/udf.cu ID udf_cuda
)
rtcx_embed(
  cudf_reduce_test_embed COMPRESSION none OUTPUT_DIRECTORY
  "${CMAKE_CURRENT_BINARY_DIR}/reduce_lto_embed"
)

# ##################################################################################################
# * transform LTO tests
# -------------------------------------------------------------------------------------
rtcx_add_embed(cudf_test_fragments)

if(BUILD_DOCS_TESTS)
  add_fragment(
    cudf_test_fragments FRAGMENT asymmetric_squared_loss_udf SOURCE
    docs/fragments/asymmetric_squared_loss_udf.cu
  )
endif()

add_fragment(
  cudf_test_fragments FRAGMENT bankers_rounding SOURCE transform/fragments/bankers_rounding.cu
)

add_fragment(cudf_test_fragments FRAGMENT distance SOURCE transform/fragments/distance.cu)

add_fragment(cudf_test_fragments FRAGMENT invsqrt SOURCE transform/fragments/invsqrt.cu)

add_fragment(cudf_test_fragments FRAGMENT lehmer_mean SOURCE transform/fragments/lehmer_mean.cu)

add_fragment(
  cudf_test_fragments FRAGMENT sum_of_squares SOURCE transform/fragments/sum_of_squares.cu
)

add_fragment(cudf_test_fragments FRAGMENT to_upper SOURCE transform/fragments/to_upper.cu)

add_fragment(cudf_test_fragments FRAGMENT copy_string SOURCE transform/fragments/copy_string.cu)

add_fragment(
  cudf_test_fragments FRAGMENT ast_udf_callees SOURCE transform/fragments/ast_udf_callees.cu
)

add_fragment(
  cudf_test_fragments FRAGMENT join_overflow_filter SOURCE join/fragments/join_overflow_filter.cu
)

add_fragment(
  cudf_test_fragments FRAGMENT join_null_aware_filter SOURCE
  join/fragments/join_null_aware_filter.cu
)

rtcx_embed(
  cudf_test_fragments COMPRESSION none OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/rtcx_embed"
)

# The generated assembly with the fragments is linked to every test that uses them. AST JIT
# expressions in AST_TEST, JOIN_TEST and MIXED_JOIN_TEST call LTO callees from the same fragments.
foreach(test TRANSFORM_LTO_TEST AST_TEST JOIN_TEST MIXED_JOIN_TEST DOCS_TEST)
  if(TARGET ${test})
    target_sources(${test} PRIVATE ${cudf_test_fragments_SOURCE_DIR}/cudf_test_fragments.s)
    add_dependencies(${test} cudf_test_fragments)
    target_include_directories(${test} PRIVATE ${cudf_test_fragments_SOURCE_DIR})
  endif()
endforeach()

# ##################################################################################################
# * reduction LTO tests ---------------------------------------------------------------------------
rtcx_add_embed(cudf_reduce_test_embed)
add_fragment(cudf_reduce_test_embed FRAGMENT fragment SOURCE reductions/udfs/udf.cu)
rtcx_embed_blob(
  cudf_reduce_test_embed FILE "${CMAKE_CURRENT_SOURCE_DIR}/reductions/udfs/udf.cu" DEST
  cudf/src/reductions/udfs/udf.cu ID udf_cuda
)
rtcx_embed(
  cudf_reduce_test_embed COMPRESSION none OUTPUT_DIRECTORY
  "${CMAKE_CURRENT_BINARY_DIR}/reduce_lto_embed"
)
target_sources(
  REDUCTIONS_TEST PRIVATE ${cudf_reduce_test_embed_SOURCE_DIR}/cudf_reduce_test_embed.s
)
target_include_directories(REDUCTIONS_TEST PRIVATE ${cudf_reduce_test_embed_SOURCE_DIR})
add_dependencies(REDUCTIONS_TEST cudf_reduce_test_embed)

# ##################################################################################################
# Install tests ####################################################################################
# ##################################################################################################
rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/gtests/libcudf)
