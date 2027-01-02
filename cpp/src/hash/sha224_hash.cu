/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sha_hash.cuh"

#include <cudf/column/column.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <memory>

namespace cudf {
namespace hashing {
namespace detail {

namespace {

struct sha224_hash_state {
  uint64_t message_length = 0;
  uint32_t buffer_length  = 0;
  uint32_t hash_value[8]  = {
    0xc1059ed8, 0x367cd507, 0x3070dd17, 0xf70e5939, 0xffc00b31, 0x68581511, 0x64f98fa7, 0xbefa4fa4};
  uint8_t buffer[64];
};

struct SHA224Hash : HashBase<SHA224Hash> {
  __device__ inline SHA224Hash(char* result_location) : HashBase<SHA224Hash>(result_location) {}

  // Intermediate data type storing the hash state
  using hash_state = sha224_hash_state;
  // The word type used by this hash function
  using sha_word_type = uint32_t;
  // Number of bytes processed in each hash step
  static constexpr uint32_t message_chunk_size = 64;
  // Digest size in bytes. This is truncated from SHA-256.
  static constexpr uint32_t digest_size = 56;
  // Number of bytes used for the message length
  static constexpr uint32_t message_length_size = 8;

  __device__ inline void hash_step(hash_state& state) { sha256_hash_step(state); }

  hash_state state;
};

}  // namespace

template <typename RowFunction>
CUDF_KERNEL __launch_bounds__(256) void sha_rows(size_type num_rows, RowFunction function)
{
  for (auto row = cudf::detail::grid_1d::global_thread_id(); row < num_rows;
       row += cudf::detail::grid_1d::grid_stride()) {
    function(static_cast<size_type>(row));
  }
}

// Keep launch-shape changes local so the other SHA translation units retain
// their existing compilation work.
template <>
std::unique_ptr<column> sha_hash<SHA224Hash>(table_view const& input,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  if (input.num_rows() == 0) { return cudf::make_empty_column(cudf::type_id::STRING); }

  CUDF_EXPECTS(
    std::all_of(
      input.begin(), input.end(), [](auto const& col) { return sha_leaf_type_check(col.type()); }),
    "Unsupported column type for hash function.",
    cudf::data_type_error);

  auto begin = cuda::make_constant_iterator(SHA224Hash::digest_size);
  auto [offsets_column, bytes] =
    cudf::strings::detail::make_offsets_child_column(begin, begin + input.num_rows(), stream, mr);

  auto chars   = rmm::device_uvector<char>(bytes, stream, mr.get_output_mr());
  auto d_chars = chars.data();

  auto const device_input = table_device_view::create(input, stream);

  auto hash_row = [d_chars, device_input = *device_input] __device__(auto row_index) {
    SHA224Hash hasher(d_chars + (static_cast<int64_t>(row_index) * SHA224Hash::digest_size));
    for (auto const& col : device_input) {
      if (col.is_valid(row_index)) {
        cudf::type_dispatcher<dispatch_storage_type>(
          col.type(), HasherDispatcher(&hasher, col), row_index);
      }
    }
    hasher.finalize();
  };

  // Avoid full/tail copies of the expensive row body. One row per thread also
  // exposes more parallelism for small inputs.
  auto const grid = cudf::detail::grid_1d{input.num_rows(), 256};
  sha_rows<<<grid.num_blocks, 256, 0, stream.get()>>>(input.num_rows(), hash_row);
  CUDF_CUDA_TRY(cudaPeekAtLastError());

  return make_strings_column(input.num_rows(),
                             std::move(offsets_column),
                             chars.release(),
                             0,
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

std::unique_ptr<column> sha224(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  return sha_hash<SHA224Hash>(input, stream, mr);
}

}  // namespace detail

std::unique_ptr<column> sha224(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::sha224(input, stream, mr);
}

}  // namespace hashing
}  // namespace cudf
