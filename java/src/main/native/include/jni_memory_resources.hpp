/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <jni.h>

namespace cudf::jni {

/**
 * @brief Cache class, field, and method IDs for `ai.rapids.cudf.MemoryResources`.
 */
bool cache_memory_resources_jni(JNIEnv* env);

/**
 * @brief Release cached global references for `ai.rapids.cudf.MemoryResources`.
 */
void release_memory_resources_jni(JNIEnv* env);

/**
 * @brief Convert the handle returned by `Cuda.Stream.getStream()` to a stream.
 */
inline cuda::stream_ref get_stream(jlong stream_handle)
{
  return cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_handle)};
}

/**
 * @brief Build the memory resources described by a Java `MemoryResources` object.
 *
 * A null field resolves to the current device resource; a closed resource throws
 * `IllegalStateException`.
 */
cudf::memory_resources get_memory_resources(JNIEnv* env, jobject j_mr);

/**
 * @brief Build a temporary-only `cudf::memory_resources` using the temporary slot of a Java
 * `MemoryResources` object for both output and temporary allocations.
 */
cudf::memory_resources get_temporary_memory_resources(JNIEnv* env, jobject j_mr);

}  // namespace cudf::jni
