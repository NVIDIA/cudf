# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

rapids_cython_create_modules(
  CXX ASSOCIATED_TARGETS cudf_streaming
  SOURCE_FILES actor_graph.pyx
  LINKED_LIBRARIES cudf_streaming::cudf_streaming MODULE_PREFIX cudf_streaming_experimental_
)
set_target_properties(
  cudf_streaming_experimental_actor_graph
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/cudf_streaming/experimental"
)
install(TARGETS cudf_streaming_experimental_actor_graph DESTINATION cudf_streaming/experimental)
