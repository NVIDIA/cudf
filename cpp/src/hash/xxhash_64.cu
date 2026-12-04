/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "runtime/context.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/hashing.cuh>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/hashing/detail/xxhash_64.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cub/device/device_for.cuh>
#include <cuda/stream>

namespace cudf {
namespace hashing {
namespace detail {

using hash_value_type = uint64_t;

std::unique_ptr<column> xxhash_64(table_view const& input,
                                  uint64_t seed,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  auto output = make_numeric_column(data_type(type_to_id<hash_value_type>()),
                                    input.num_rows(),
                                    mask_state::UNALLOCATED,
                                    stream,
                                    mr);

  if (input.num_rows() == 0) { return output; }

  bool const nullable = has_nulls(input);
  auto const row_hasher =
    cudf::detail::row::hash::row_hasher(input, stream, cudf::get_current_device_resource_ref());
  auto output_view = output->mutable_view();

  // Compute the hash value for each row
  auto const output_begin = output_view.begin<hash_value_type>();
  auto const hasher       = row_hasher.device_hasher<XXHash_64>(nullable, seed);
  // thrust::tabulate is slow here, see NVIDIA/cccl#9070
  CUDF_CUDA_TRY(cub::DeviceFor::Bulk(
    input.num_rows(),
    [output_begin, hasher] __device__(size_type i) mutable { output_begin[i] = hasher(i); },
    stream.get()));

  return output;
}

}  // namespace detail

std::unique_ptr<column> xxhash_64(table_view const& input,
                                  uint64_t seed,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return xxhash_64(input, seed, use_jit::NO, stream, mr);
}

std::unique_ptr<column> xxhash_64(table_view const& input,
                                  uint64_t seed,
                                  use_jit jit,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  if (jit == use_jit::YES || get_context().use_jit()) {
    try {
      return detail::xxhash_64_jit(input, seed, stream, mr);
    } catch (data_type_error const&) {
      // Unsupported JIT types and layouts use the native implementation.
    }
  }
  return detail::xxhash_64(input, seed, stream, mr);
}

}  // namespace hashing
}  // namespace cudf
