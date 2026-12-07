/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>

/**
 * @file
 * @brief APIs for computing hash values of columns and tables using various hash algorithms.
 */

namespace CUDF_EXPORT cudf {

/**
 * @brief Type of hash value
 * @ingroup column_hash
 */
using hash_value_type = uint32_t;

/**
 * @brief The default seed value for hash functions
 * @ingroup column_hash
 */
static constexpr uint32_t DEFAULT_HASH_SEED = 0;

//! Hash APIs
namespace hashing {

/**
 * @addtogroup column_hash
 * @{
 */

/**
 * @brief Computes the MurmurHash3 32-bit hash value of each row in the given table
 *
 * This function hashes each column using the same initial `seed`, then combines the column
 * hashes into a single uint32 value for each row.
 *
 * @param input The table of columns to hash
 * @param seed Optional seed value to use for the hash function
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> murmurhash3_x86_32(
  table_view const& input,
  uint32_t seed             = DEFAULT_HASH_SEED,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @copydoc murmurhash3_x86_32(table_view const&, uint32_t, cuda::stream_ref,
 * cudf::memory_resources)
 * @param jit Whether to use JIT execution
 */
std::unique_ptr<column> murmurhash3_x86_32(
  table_view const& input,
  uint32_t seed,
  use_jit jit,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the Apache Spark-compatible MurmurHash3 32-bit hash of each row
 *
 * This function follows Apache Spark value hashing and row traversal semantics. Each non-null value
 * is hashed using the preceding value hash as its seed. Null values leave the current hash
 * unchanged. Spark-specific handling is applied to strings, narrow integral types, fixed-point
 * values, lists, and structs. Floating-point values follow Spark's rule that `-0.0` hashes as
 * `+0.0` and every NaN is canonicalized to a single bit pattern, so callers do not need to
 * normalize their input beforehand. MurmurHash3 packs the bytes left over after the last full
 * four-byte block into a single partial block. Spark instead sign-extends each leftover byte and
 * mixes it as a complete block.
 *
 * Chrono columns are hashed by their stored count, without unit conversion, so the caller must
 * supply Spark's units: `TIMESTAMP_MICROSECONDS` for `TimestampType`, `TIMESTAMP_DAYS` for
 * `DateType`, `DURATION_MICROSECONDS` for a day-time interval. Non-empty tables with other
 * resolutions are rejected.
 *
 * LIST columns whose child is a STRUCT are not supported yet, and a non-empty table containing
 * one is rejected.
 *
 * @param input The table of columns to hash
 * @param seed Optional initial seed value, interpreted as unsigned. Defaults to `DEFAULT_HASH_SEED`
 *             (`0`), matching other libcudf hash functions and cudf-spark-jni. Pass `42` explicitly
 *             to match Spark's SQL `hash()`. Negative Spark seeds are passed as unsigned.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column device memory
 *
 * @throws cudf::logic_error If non-empty input contains an unsupported chrono resolution or a LIST
 *                           column whose child is a STRUCT
 *
 * @returns A non-nullable INT32 column containing one Spark-compatible hash per input row
 */
std::unique_ptr<column> spark_murmurhash3_x86_32(
  table_view const& input,
  uint32_t seed             = DEFAULT_HASH_SEED,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @copydoc spark_murmurhash3_x86_32(table_view const&, uint32_t, cuda::stream_ref,
 * cudf::memory_resources)
 * @param jit Whether to use JIT execution
 */
std::unique_ptr<column> spark_murmurhash3_x86_32(
  table_view const& input,
  uint32_t seed,
  use_jit jit,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the MurmurHash3 64-bit hash value of each row in the given table
 *
 * This function takes a 64-bit seed value and returns hash values using the
 * MurmurHash3_x64_128 algorithm. The hash produces in two uint64 values per row.
 *
 * @param input The table of columns to hash
 * @param seed Optional seed value to use for the hash function
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A table of two UINT64 columns
 */
std::unique_ptr<table> murmurhash3_x64_128(
  table_view const& input,
  uint64_t seed             = DEFAULT_HASH_SEED,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @copydoc murmurhash3_x64_128(table_view const&, uint64_t, cuda::stream_ref,
 * cudf::memory_resources)
 * @param jit Whether to use JIT execution
 */
std::unique_ptr<table> murmurhash3_x64_128(
  table_view const& input,
  uint64_t seed,
  use_jit jit,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the MD5 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> md5(table_view const& input,
                            cuda::stream_ref stream   = cudf::get_default_stream(),
                            cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the SHA-1 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> sha1(table_view const& input,
                             cuda::stream_ref stream   = cudf::get_default_stream(),
                             cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the SHA-224 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> sha224(table_view const& input,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the SHA-256 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> sha256(table_view const& input,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the SHA-384 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> sha384(table_view const& input,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the SHA-512 hash value of each row in the given table
 *
 * @param input The table of columns to hash
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> sha512(table_view const& input,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the XXHash_32 hash value of each row in the given table
 *
 * This function computes the hash of each column using the `seed` for the first column
 * and the resulting hash as a seed for the next column and so on.
 * The result is a uint32 value for each row.
 *
 * @param input The table of columns to hash
 * @param seed Optional seed value to use for the hash function
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> xxhash_32(
  table_view const& input,
  uint32_t seed             = DEFAULT_HASH_SEED,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @copydoc xxhash_32(table_view const&, uint32_t, cuda::stream_ref, cudf::memory_resources)
 * @param jit Whether to use JIT execution
 */
std::unique_ptr<column> xxhash_32(
  table_view const& input,
  uint32_t seed,
  use_jit jit,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Computes the XXHash_64 hash value of each row in the given table
 *
 * This function takes a 64-bit seed value and returns a column of type UINT64.
 *
 * @param input The table of columns to hash
 * @param seed Optional seed value to use for the hash function
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 *
 * @returns A column where each row is the hash of a row from the input
 */
std::unique_ptr<column> xxhash_64(
  table_view const& input,
  uint64_t seed             = DEFAULT_HASH_SEED,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @copydoc xxhash_64(table_view const&, uint64_t, cuda::stream_ref, cudf::memory_resources)
 * @param jit Whether to use JIT execution
 */
std::unique_ptr<column> xxhash_64(
  table_view const& input,
  uint64_t seed,
  use_jit jit,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/** @} */  // end of group

}  // namespace hashing

}  // namespace CUDF_EXPORT cudf
