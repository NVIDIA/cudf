/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "jni_utils.hpp"

#include <cudf/contiguous_split.hpp>
#include <cudf/join/join.hpp>
#include <cudf/round.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/buffer>

#include <memory>
#include <utility>

namespace cudf::jni {

// The JNI code casts ai.rapids.cudf.JoinKind.nativeId directly to cudf::join_kind.
static_assert(static_cast<int32_t>(cudf::join_kind::INNER_JOIN) == 0 &&
                static_cast<int32_t>(cudf::join_kind::LEFT_JOIN) == 1 &&
                static_cast<int32_t>(cudf::join_kind::FULL_JOIN) == 2,
              "cudf::join_kind values must match ai.rapids.cudf.JoinKind");

// The JNI code casts ai.rapids.cudf.ErrorPolicy.nativeId directly to cudf::error_policy.
static_assert(static_cast<int32_t>(cudf::error_policy::PROPAGATE) == 0 &&
                static_cast<int32_t>(cudf::error_policy::NULLIFY) == 1,
              "cudf::error_policy values must match ai.rapids.cudf.ErrorPolicy");

// The JNI code casts ai.rapids.cudf.RoundMode.nativeId directly to cudf::rounding_method.
static_assert(static_cast<int32_t>(cudf::rounding_method::HALF_UP) == 0 &&
                static_cast<int32_t>(cudf::rounding_method::HALF_EVEN) == 1,
              "cudf::rounding_method values must match ai.rapids.cudf.RoundMode");

/**
 * @brief Build a table view over the column views whose handles are in a Java array.
 *
 * Releases the array before returning. The table view copies the column views but not their
 * data: the columns' device memory must stay valid while the table view is in use.
 *
 * @param env The JNI environment
 * @param j_column_views Java array of `cudf::column_view` handles
 * @return a table view whose column `i` is the column view at index `i` of the array
 */
cudf::table_view table_view_over(JNIEnv* env, jlongArray j_column_views);

/**
 * @brief Detach all columns from the specified table, and pointers to them as an array.
 *
 * This function takes a table (presumably returned by some operation), and turns it into an
 * array of column* (as jlongs).
 * The lifetime of the columns is decoupled from that of the table, and is managed by the caller.
 *
 * @param env The JNI environment
 * @param table_result the table to convert for return
 * @param extra_columns columns not in the table that will be appended to the result.
 */
jlongArray convert_table_for_return(
  JNIEnv* env,
  std::unique_ptr<cudf::table>& table_result,
  std::vector<std::unique_ptr<cudf::column>>&& extra_columns = {});

/**
 * @copydoc convert_table_for_return(JNIEnv*, std::unique_ptr<cudf::table>&,
 *                                   std::vector<std::unique_ptr<cudf::column>>&&)
 */
jlongArray convert_table_for_return(
  JNIEnv* env,
  std::unique_ptr<cudf::table>&& table_result,
  std::vector<std::unique_ptr<cudf::column>>&& extra_columns = {});

/**
 * @brief Detach all columns from the specified table, and return the table's row count followed
 * by pointers to the columns as an array.
 *
 * Like convert_table_for_return, but the row count in the first element lets the caller rebuild
 * a table that has no columns.
 *
 * @param env The JNI environment
 * @param table_result the table to convert for return
 * @param extra_columns columns not in the table that will be appended to the result. They must
 * have the same number of rows as the table.
 */
jlongArray convert_table_with_row_count_for_return(
  JNIEnv* env,
  std::unique_ptr<cudf::table>& table_result,
  std::vector<std::unique_ptr<cudf::column>>&& extra_columns = {});

/**
 * @copydoc convert_table_with_row_count_for_return(JNIEnv*, std::unique_ptr<cudf::table>&,
 *                                                  std::vector<std::unique_ptr<cudf::column>>&&)
 */
jlongArray convert_table_with_row_count_for_return(
  JNIEnv* env,
  std::unique_ptr<cudf::table>&& table_result,
  std::vector<std::unique_ptr<cudf::column>>&& extra_columns = {});

/**
 * @brief Convert a cudf gather map pair into the form that Java expects.
 *
 * @param env The JNI environment
 * @param maps the left and right gather maps to release to Java
 * @return a Java long array containing, at each index:
 *   0: Size of each gather map in bytes
 *   1: Device address of the gather map for the left table
 *   2: Host address of the cuda::device_buffer instance that owns the left gather map data
 *   3: Device address of the gather map for the right table
 *   4: Host address of the cuda::device_buffer instance that owns the right gather map data
 */
jlongArray gather_maps_to_java(
  JNIEnv* env,
  std::pair<std::unique_ptr<cuda::device_buffer<cudf::size_type>>,
            std::unique_ptr<cuda::device_buffer<cudf::size_type>>> maps);

//
// ContiguousTable APIs
//

bool cache_contiguous_table_jni(JNIEnv* env);

void release_contiguous_table_jni(JNIEnv* env);

jobject contiguous_table_from(JNIEnv* env, cudf::packed_columns& split, long row_count);

native_jobjectArray<jobject> contiguous_table_array(JNIEnv* env, jsize length);

/**
 * @brief Cache the JNI jclass and JNI jfield of Java `ContigSplitGroupByResult`
 *
 * @param env the JNI Env pointer
 * @return if success
 */
bool cache_contig_split_group_by_result_jni(JNIEnv* env);

/**
 * @brief Release the JNI jclass and JNI jfield of Java `ContigSplitGroupByResult`
 *
 * @param env the JNI Env pointer
 */
void release_contig_split_group_by_result_jni(JNIEnv* env);

/**
 * @brief Construct a Java `ContigSplitGroupByResult` from contiguous tables.
 *
 * @param env the JNI Env pointer
 * @param groups the contiguous tables
 * @return a Java `ContigSplitGroupByResult`
 */
jobject contig_split_group_by_result_from(JNIEnv* env, jobjectArray& groups);

/**
 * @brief Construct a Java `ContigSplitGroupByResult` from contiguous tables.
 *
 * @param env the JNI Env pointer
 * @param groups the contiguous tables
 * @param groups the contiguous tables
 * @return a Java `ContigSplitGroupByResult`
 */
jobject contig_split_group_by_result_from(JNIEnv* env,
                                          jobjectArray& groups,
                                          jlongArray& uniq_key_columns);

//
// HostMemoryBuffer APIs
//

/**
 * Allocate a HostMemoryBuffer
 */
jobject allocate_host_buffer(JNIEnv* env,
                             jlong amount,
                             jboolean prefer_pinned,
                             jobject host_memory_allocator);

/**
 * Get the address of a HostMemoryBuffer
 */
jlong get_host_buffer_address(JNIEnv* env, jobject buffer);

/**
 * Get the length of a HostMemoryBuffer
 */
jlong get_host_buffer_length(JNIEnv* env, jobject buffer);

// Get the JNI environment, attaching the current thread to the JVM if necessary. If the thread
// needs to be attached, the thread will automatically detach when the thread terminates.
JNIEnv* get_jni_env(JavaVM* jvm);

/** Set the device to use for cudf */
void set_cudf_device(int device);

/**
 * If the current thread has not set the CUDA device via Cuda.setDevice then this could
 * set the device, throw an exception, or do nothing depending on how the application has
 * configured it via Cuda.setAutoSetDeviceMode.
 */
void auto_set_device(JNIEnv* env);

//
// DataSource APIs
//

bool cache_data_source_jni(JNIEnv* env);

void release_data_source_jni(JNIEnv* env);

}  // namespace cudf::jni
