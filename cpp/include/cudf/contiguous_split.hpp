/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/packed_types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Table APIs for contiguous_split, pack, unpack, and metadata
 */

namespace CUDF_EXPORT cudf {

/**
 * @addtogroup copy_split
 * @{
 */

/**
 * @brief Performs a deep-copy split of a `table_view` into a vector of `packed_table` where each
 * `packed_table` is using a single contiguous block of memory for all of the split's column data.
 *
 * The memory for the output views is allocated in a single contiguous `rmm::device_buffer` returned
 * in the `packed_table`. There is no top-level owning table.
 *
 * The returned views of `input` are constructed from a span of indices, that indicate
 * where each split should occur. The `i`th returned `table_view` is sliced as
 * `[0, splits[i])` if `i`=0, else `[splits[i], input.size())` if `i` is the last view and
 * `[splits[i-1], splits[i]]` otherwise.
 *
 * For all `i` it is expected `splits[i] <= splits[i+1] <= input.size()`.
 * For a `splits` size N, there will always be N+1 splits in the output.
 *
 * @note It is the caller's responsibility to ensure that the returned views
 * do not outlive the viewed device memory contained in the `all_data` field of the
 * returned packed_table.
 *
 * @note Every output partition of a dictionary column holds a copy of the complete keys child,
 * including keys that the partition's rows do not reference.
 *
 * @code{.pseudo}
 * Example:
 * input:   [{10, 12, 14, 16, 18, 20, 22, 24, 26, 28},
 *           {50, 52, 54, 56, 58, 60, 62, 64, 66, 68}]
 * splits:  {2, 5, 9}
 * output:  [{{10, 12}, {14, 16, 18}, {20, 22, 24, 26}, {28}},
 *           {{50, 52}, {54, 56, 58}, {60, 62, 64, 66}, {68}}]
 * @endcode
 *
 *
 * @throws std::out_of_range if `splits` has end index > size of `input`.
 * @throws std::out_of_range When the value in `splits` is not in the range [0, input.size()).
 * @throws std::invalid_argument When the values in the `splits` are 'strictly decreasing'.
 *
 * @param input View of a table to split
 * @param splits Span of indices where the view will be split
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resource to allocate all returned device memory
 * @return The set of requested views of `input` indicated by the `splits` and the viewed memory
 * buffer
 */
std::vector<packed_table> contiguous_split(
  cudf::table_view const& input,
  std::span<size_type const> splits,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits a table using a vector of split points.
 *
 * @deprecated in 26.12 and will be removed in a future release. Use the std::span overload instead.
 *
 * @param input View of a table to split
 * @param splits Vector of indices where the view will be split
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resource to allocate all returned device memory
 * @return The set of requested views of `input` indicated by the `splits` and the viewed memory
 * buffer
 */
[[deprecated("Use the std::span overload instead.")]]
std::vector<packed_table> contiguous_split(
  cudf::table_view const& input,
  std::vector<size_type> const& splits,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits a table using a list of split points.
 *
 * @param input View of a table to split
 * @param splits Indices where the view will be split
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resource used for returned device allocations
 * @return Packed tables containing the requested partitions
 */
std::vector<packed_table> contiguous_split(
  cudf::table_view const& input,
  std::initializer_list<size_type> splits,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

namespace detail {

/**
 * @brief A helper struct containing the state of contiguous_split, whether the caller
 * is using the single-pass contiguous_split or chunked_pack.
 *
 */
struct contiguous_split_state;

/// Reads the payload offsets that `packed_metadata_view::column_view` keeps private.
struct packed_metadata_access;
}  // namespace detail

/**
 * @brief Perform a chunked "pack" operation of the input `table_view` using a user provided
 * buffer of size `user_buffer_size`.
 *
 * The intent of this operation is to be used in a streamed fashion at times of GPU
 * out-of-memory, where we want to minimize the number of small cudaMemcpy calls and
 * tracking of all the metadata associated with cudf tables. Because of the memory constraints,
 * all thrust and scratch memory allocations are using the passed-in memory resource exclusively,
 * not a per-device memory resource.
 *
 * This class defines two methods that must be used in concert to carry out the chunked_pack:
 * has_next and next. Here is an example:
 *
 * @code{.pseudo}
 * // Create a table_view
 * cudf::table_view tv = ...;
 *
 * // Choose memory resources (optional). These are used for scratch/thrust temporary
 * // data. In memory constrained cases, this can be used to set aside scratch memory
 * // for `chunked_pack` at the beginning of a program.
 * cudf::memory_resources mr = cudf::get_current_device_resource_ref();
 * cuda::stream_ref stream = cudf::get_default_stream();
 *
 * // Define a buffer size for each chunk: the larger the buffer is, the more SMs can be
 * // occupied by this algorithm.
 * //
 * // Internally, the GPU unit of work is a 1MB batch. When we instantiate `cudf::chunked_pack`,
 * // all the 1MB batches for the source table_view are computed up front. Additionally,
 * // chunked_pack calculates the number of iterations that are required to go through all those
 * // batches given a `user_buffer_size` buffer. The number of 1MB batches in each iteration (chunk)
 * // equals the number of CUDA blocks that will be used for the main kernel launch.
 * //
 * std::size_t user_buffer_size = 128*1024*1024;
 *
 * auto chunked_packer = cudf::chunked_pack::create(tv, user_buffer_size, stream, mr);
 *
 * std::size_t host_offset = 0;
 * auto host_buffer = ...; // obtain a host buffer you would like to copy to
 *
 * while (chunked_packer->has_next()) {
 *   // get a user buffer of size `user_buffer_size`
 *   cudf::device_span<uint8_t> user_buffer = ...;
 *   std::size_t bytes_copied = chunked_packer->next(user_buffer);
 *
 *   // buffer will hold the contents of at most `user_buffer_size` bytes
 *   // of the contiguously packed input `table_view`. You are now free to copy
 *   // this memory somewhere else, for example, to host.
 *   cudaMemcpyAsync(
 *     host_buffer.data() + host_offset,
 *     user_buffer.data(),
 *     bytes_copied,
 *     cudaMemcpyDefault,
 *     stream.get());
 *
 *   host_offset += bytes_copied;
 * }
 * @endcode
 */
class chunked_pack {
 public:
  /**
   * @brief Construct a `chunked_pack` class.
   *
   * @param input source `table_view` to pack
   * @param user_buffer_size buffer size (in bytes) that will be passed on `next`. Must be
   *                         at least 1MB
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources.
   */
  explicit chunked_pack(cudf::table_view const& input,
                        std::size_t user_buffer_size,
                        cuda::stream_ref stream   = cudf::get_default_stream(),
                        cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Construct a `chunked_pack` class.
   *
   * @deprecated Use the overload taking `cudf::memory_resources`, passing `temp_mr` as its
   * temporary resource.
   *
   * @param input source `table_view` to pack
   * @param user_buffer_size buffer size (in bytes) that will be passed on `next`. Must be
   *                         at least 1MB
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param temp_mr Memory resource to be used for temporary and scratch allocations only
   */
  [[deprecated(
    "Use the overload taking cudf::memory_resources, passing temp_mr as its temporary "
    "resource.")]] explicit chunked_pack(cudf::table_view const& input,
                                         std::size_t user_buffer_size,
                                         cuda::stream_ref stream,
                                         cuda::mr::device_resource_ref temp_mr);

  /**
   * @brief Destructor that will be implemented as default. Declared with definition here because
   * contiguous_split_state is incomplete at this stage.
   */
  ~chunked_pack();

  /**
   * @brief Obtain the total size of the contiguously packed `table_view`.
   *
   * @return total size (in bytes) of all the chunks
   */
  [[nodiscard]] std::size_t get_total_contiguous_size() const;

  /**
   * @brief Function to check if there are chunks left to be copied.
   *
   * @return true if there are chunks left to be copied, and false otherwise
   */
  [[nodiscard]] bool has_next() const;

  /**
   * @brief Packs the next chunk into `user_buffer`. This should be called as long as
   * `has_next` returns true. If `next` is called when `has_next` is false, an exception
   * is thrown.
   *
   * @throws cudf::logic_error If the size of `user_buffer` is different than `user_buffer_size`
   * @throws cudf::logic_error If called after all chunks have been copied
   *
   * @param user_buffer device span target for the chunk. The size of this span must equal
   *                    the `user_buffer_size` parameter passed at construction
   * @return The number of bytes that were written to `user_buffer` (at most
   *          `user_buffer_size`)
   */
  [[nodiscard]] std::size_t next(cudf::device_span<uint8_t> const& user_buffer);

  /**
   * @brief Build the opaque metadata for all added columns.
   *
   * @return A vector containing the serialized column metadata
   */
  [[nodiscard]] std::unique_ptr<std::vector<uint8_t>> build_metadata() const;

  /**
   * @brief Creates a `chunked_pack` instance to perform a "pack" of the `table_view`
   * "input", where a buffer of `user_buffer_size` is filled with chunks of the
   * overall operation. This operation can be used in cases where GPU memory is constrained.
   *
   * The temporary resource of `mr` could be a special memory resource to be used in
   * situations when GPU memory is low and we want scratch and temporary allocations to
   * happen from a small reserved pool of memory. Note that it defaults to the regular cuDF
   * per-device resource.
   *
   * @throws cudf::logic_error When user_buffer_size is less than 1MB
   *
   * @param input source `table_view` to pack
   * @param user_buffer_size buffer size (in bytes) that will be passed on `next`. Must be
   *                         at least 1MB
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources.
   * @return a unique_ptr of chunked_pack
   */
  [[nodiscard]] static std::unique_ptr<chunked_pack> create(
    cudf::table_view const& input,
    std::size_t user_buffer_size,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Creates a `chunked_pack` instance to perform a "pack" of the `table_view`
   * "input", where a buffer of `user_buffer_size` is filled with chunks of the
   * overall operation.
   *
   * @deprecated Use the overload taking `cudf::memory_resources`, passing `temp_mr` as its
   * temporary resource.
   *
   * @throws cudf::logic_error When user_buffer_size is less than 1MB
   *
   * @param input source `table_view` to pack
   * @param user_buffer_size buffer size (in bytes) that will be passed on `next`. Must be
   *                         at least 1MB
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param temp_mr RMM memory resource to be used for temporary and scratch allocations only
   * @return a unique_ptr of chunked_pack
   */
  [[deprecated(
    "Use the overload taking cudf::memory_resources, passing temp_mr as its temporary "
    "resource.")]] [[nodiscard]] static std::unique_ptr<chunked_pack>
  create(cudf::table_view const& input,
         std::size_t user_buffer_size,
         cuda::stream_ref stream,
         cuda::mr::device_resource_ref temp_mr);

 private:
  // internal state of contiguous split
  std::unique_ptr<detail::contiguous_split_state> state;
};

/**
 * @brief Deep-copy a `table_view` into a serialized contiguous memory format.
 *
 * The metadata from the `table_view` is copied into a host vector of bytes and the data from the
 * `table_view` is copied into a `device_buffer`. Pass the output of this function into
 * `cudf::unpack` to deserialize.
 *
 * @param input View of the table to pack
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr An optional memory resource to use for all returned device allocations
 * @return packed_columns A struct containing the serialized metadata and data in contiguous host
 *         and device memory respectively
 */
packed_columns pack(cudf::table_view const& input,
                    cuda::stream_ref stream   = cudf::get_default_stream(),
                    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Compute the size in bytes of the contiguous memory buffer needed to pack the input table.
 *
 * This function computes the total contiguous size that would be required to pack the input
 * table using `pack()` or `chunked_pack`, without actually performing the packing operation.
 * This is useful for pre-allocating memory or determining if a table will fit in available memory.
 *
 * @param input View of the table to compute the packed size for
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources.
 * @return The size in bytes required to store the packed table data (not including metadata)
 */
std::size_t packed_size(cudf::table_view const& input,
                        cuda::stream_ref stream   = cudf::get_default_stream(),
                        cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Compute the size in bytes of the contiguous memory buffer needed to pack the input table.
 *
 * @deprecated Use the overload taking `cudf::memory_resources`, passing `temp_mr` as its temporary
 * resource.
 *
 * @param input View of the table to compute the packed size for
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param temp_mr Memory resource to use for temporary allocations
 * @return The size in bytes required to store the packed table data (not including metadata)
 */
[[deprecated(
  "Use the overload taking cudf::memory_resources, passing temp_mr as its temporary "
  "resource.")]] std::size_t
packed_size(cudf::table_view const& input,
            cuda::stream_ref stream,
            cuda::mr::device_resource_ref temp_mr);

namespace experimental {

/**
 * @brief Compression algorithms supported by prepared pack operations.
 *
 * A concrete codec is applied to every block of a region, even when that expands the block, except
 * that `cascaded_symmetric` leaves regions it cannot encode uncompressed.
 * Values are recorded in packed metadata and must not change.
 */
enum class pack_compression : int32_t {
  none      = 0,  ///< Preserve the current uncompressed packed representation
  automatic = 1,  ///< `cascaded_symmetric`, except that small regions stay uncompressed, and so
                  ///< do blocks that it shrinks too little. Every region stays uncompressed when
                  ///< `LIBCUDF_NVCOMP_POLICY` disables nvCOMP. A table whose regions all stay
                  ///< uncompressed uses the uncompressed format.
  cascaded = 2,   ///< nvCOMP Cascaded in asymmetric mode, on values of each region's native width
                  ///< and signedness. Values wider than 64 bits, such as `DECIMAL128`, and string
                  ///< characters are treated as bytes. Unavailable when `LIBCUDF_NVCOMP_POLICY`
                  ///< disables nvCOMP.
  zstd               = 3,  ///< Zstandard
  snappy             = 4,  ///< Snappy
  cascaded_symmetric = 5,  ///< nvCOMP Cascaded in symmetric mode, which compresses several times
                           ///< faster than `cascaded` at a slightly lower ratio. Applies to 32-
                           ///< and 64-bit values; regions of other values, such as 8- and 16-bit
                           ///< integers, `DECIMAL128` and string characters, stay uncompressed.
                           ///< Unavailable when `LIBCUDF_NVCOMP_POLICY` disables nvCOMP.
};

/**
 * @brief Physical role of a region in a prepared pack operation.
 */
enum class pack_region_kind {
  data,              ///< Fixed-width or other ordinary column data
  validity,          ///< Null-validity bitmask
  offsets,           ///< String or list offsets
  string_characters  ///< String character bytes
};

/**
 * @brief One physical buffer of a column in the packed payload.
 *
 * A column has a region for each of its data, validity, offsets and characters buffers, and each
 * region is compressed independently with its own codec.
 */
struct pack_region_info {
  std::size_t region_index;  ///< Stable index within this prepared pack operation
  /// Path to the column owning this region: the top-level input column index, followed by a
  /// `column_view::child()` index per nesting level. Validity and offsets regions belong to the
  /// column they describe, so a list's offsets region has the list's path.
  std::vector<size_type> column_path;
  pack_region_kind kind;              ///< Physical role of the region
  type_id type;                       ///< Logical/native type used to configure the codec
  std::size_t uncompressed_bytes;     ///< Size in the uncompressed payload, including padding
  std::size_t uncompressed_offset{};  ///< Offset in the uncompressed payload
  /// Bytes from the region start that hold column data, excluding padding. Unknown only for the
  /// string characters of uncompressed metadata, whose size is the last value of the string's
  /// offsets region.
  std::optional<std::size_t> data_bytes{};
};

/**
 * @brief A region's description and the codec applied to it.
 */
class pack_region {
 public:
  /**
   * @brief Construct a region.
   *
   * @param info Region description
   * @param codec Codec applied to the region
   */
  pack_region(pack_region_info info, pack_compression codec) : codec{codec}, _info{std::move(info)}
  {
  }

  /**
   * @brief Return the region description.
   *
   * @return Region description
   */
  [[nodiscard]] pack_region_info const& info() const noexcept { return _info; }

  pack_compression codec;  ///< Codec applied to this region

 private:
  pack_region_info _info;
};

/**
 * @brief Options controlling a prepared pack operation.
 */
struct pack_options {
  /// Codec for every region; with `make_pack_plan_builder()`, each region's initial codec
  pack_compression compression{pack_compression::automatic};
  /// Device memory `pack_into()` uses to stage host output and to compact compressed output
  std::size_t staging_buffer_bytes{128 * 1024 * 1024};
};

/**
 * @brief Storage requirements for a prepared pack operation.
 */
struct pack_sizes {
  std::size_t metadata_bytes;     ///< Exact host metadata size
  std::size_t payload_bytes;      ///< Required destination capacity (an upper bound if compressed)
  std::size_t payload_alignment;  ///< Required alignment for the payload base address
  std::size_t uncompressed_payload_bytes;  ///< Exact contiguous size before compression
  /// Upper bound on the device memory `pack_into()` allocates from the temporary resource, for any
  /// destination kind
  std::size_t scratch_bytes;
};

struct pack_result;
class pack_plan_builder;

/**
 * @brief Prepared state for repeatedly packing one table into caller-owned memory.
 *
 * Construction performs layout planning once. The input table or packed columns and all referenced
 * buffers must remain alive and unchanged until every operation using the plan has completed. A
 * plan is bound to the stream passed to `prepare_pack()`.
 */
class pack_plan {
 public:
  pack_plan(pack_plan const&)            = delete;
  pack_plan& operator=(pack_plan const&) = delete;
  pack_plan(pack_plan&&) noexcept;             ///< Move constructor
  pack_plan& operator=(pack_plan&&) noexcept;  ///< Move assignment @return `*this`
  ~pack_plan();

  /**
   * @brief Return the exact storage requirements for this plan.
   *
   * @return Metadata and payload sizes and the payload alignment
   */
  [[nodiscard]] pack_sizes sizes() const;

 private:
  class impl;
  std::unique_ptr<impl> _impl;

  explicit pack_plan(std::unique_ptr<impl>&& implementation);

  friend pack_plan prepare_pack(cudf::table_view const&,
                                pack_options const&,
                                cuda::stream_ref,
                                cudf::memory_resources);
  friend class pack_plan_builder;
  friend pack_result pack_into(pack_plan const&, std::span<uint8_t>, cudf::memory_resources);
};

/**
 * @brief Two-stage configuration for a prepared pack operation.
 *
 * The builder discovers physical regions once. Callers may edit each `pack_region::codec`.
 * `build()` finalizes compressor state and destination capacity.
 */
class pack_plan_builder {
 public:
  pack_plan_builder(pack_plan_builder const&)            = delete;
  pack_plan_builder& operator=(pack_plan_builder const&) = delete;
  pack_plan_builder(pack_plan_builder&&) noexcept;             ///< Move constructor
  pack_plan_builder& operator=(pack_plan_builder&&) noexcept;  ///< Move assignment @return `*this`
  ~pack_plan_builder();

  [[nodiscard]] std::span<pack_region> regions();              ///< @return Editable regions
  [[nodiscard]] std::span<pack_region const> regions() const;  ///< @return Read-only regions
  /**
   * @brief Consume the builder.
   *
   * @throw std::invalid_argument if a region's codec is not a `pack_compression` value
   * @throw cudf::logic_error if a region's codec is `pack_compression::cascaded` or
   * `pack_compression::cascaded_symmetric` and `LIBCUDF_NVCOMP_POLICY` disables nvCOMP
   *
   * @return The configured plan
   */
  [[nodiscard]] pack_plan build() &&;

 private:
  struct impl;
  std::unique_ptr<impl> _impl;

  explicit pack_plan_builder(std::unique_ptr<impl>&& implementation);

  friend pack_plan_builder make_pack_plan_builder(cudf::table_view const&,
                                                  pack_options const&,
                                                  cuda::stream_ref,
                                                  cudf::memory_resources);
  friend pack_plan_builder make_pack_plan_builder(cudf::packed_columns const&,
                                                  pack_options const&,
                                                  cuda::stream_ref,
                                                  cudf::memory_resources);
};

/**
 * @brief Discover configurable physical regions for per-region codec selection.
 *
 * Each region initially inherits the codec in `options`. Callers may edit the
 * returned regions before consuming the builder with `build()`.
 *
 * @throw std::invalid_argument if `options.staging_buffer_bytes` is less than 1 MiB
 *
 * @param input View of the table to pack
 * @param options Pack options; `options.compression` is each region's initial codec
 * @param stream Stream used for planning and subsequent `pack_into()` operations
 * @param mr Memory resources used by the returned plan. Planning allocates only from the output
 *           resource, and those allocations live as long as the plan
 * @return A builder exposing the discovered regions
 */
pack_plan_builder make_pack_plan_builder(
  cudf::table_view const& input,
  pack_options const& options = {},
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Discover configurable physical regions of an existing uncompressed `packed_columns`.
 *
 * The resulting plan compresses directly from `input.gpu_data` without repacking, for example each
 * partition produced by `cudf::contiguous_split()`. Each region initially inherits the codec in
 * `options`. Call `build()` directly to apply `options` to every region.
 *
 * @throw std::invalid_argument if `input.metadata` or `input.gpu_data` is null
 * @throw std::invalid_argument if `input.metadata` does not describe the layout of `input.gpu_data`
 * @throw std::invalid_argument if `options.staging_buffer_bytes` is less than 1 MiB
 * @throw cudf::logic_error if `input.metadata` is truncated or malformed
 *
 * @param input Existing ordinary, uncompressed packed columns
 * @param options Pack options; `options.compression` is each region's initial codec
 * @param stream Stream used for planning and subsequent `pack_into()` operations
 * @param mr Memory resources used by the returned plan. Planning allocates only from the output
 *           resource, and those allocations live as long as the plan
 * @return A builder exposing the discovered regions; its plan borrows `input`
 */
pack_plan_builder make_pack_plan_builder(
  cudf::packed_columns const& input,
  pack_options const& options = {},
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Prepare a reusable pack plan for `input`.
 *
 * Each physical column buffer (data, offsets, characters or validity) is compressed independently,
 * in blocks. For compressed plans, `sizes().payload_bytes` is an upper bound; `pack_into()`
 * reports the actual size.
 *
 * Payloads are compressed with `pack_compression::automatic` by default. When no region ends up
 * compressed, as with `pack_compression::none` or when `automatic` keeps every region
 * uncompressed, the plan produces the exact uncompressed layout that `unpack_view()` accepts.
 *
 * @throw std::invalid_argument if `options.staging_buffer_bytes` is less than 1 MiB
 * @throw std::invalid_argument if `options.compression` is not a `pack_compression` value
 * @throw cudf::logic_error if `options.compression` is `pack_compression::cascaded` or
 * `pack_compression::cascaded_symmetric` and `LIBCUDF_NVCOMP_POLICY` disables nvCOMP
 *
 * @param input View of the table to pack
 * @param options Compression and codec options
 * @param stream Stream used for planning and subsequent `pack_into()` operations
 * @param mr Memory resources used by the returned plan. Planning allocates only from the output
 *           resource, and those allocations live as long as the plan
 * @return A move-only plan bound to `input` and `stream`
 */
pack_plan prepare_pack(cudf::table_view const& input,
                       pack_options const& options = {},
                       cuda::stream_ref stream     = cudf::get_default_stream(),
                       cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Host metadata and payload size produced by `pack_into()`.
 */
struct pack_result {
  /// Metadata describing the packed payload. Uncompressed output has the same metadata as
  /// `packed_columns`; compressed output extends it with each region's codec and block layout.
  std::vector<uint8_t> metadata;
  std::size_t payload_bytes;  ///< Number of payload bytes written
};

/**
 * @brief Execute a prepared pack into caller-owned device or host memory.
 *
 * `destination` may be device, pinned host or pageable host memory of at least
 * `plan.sizes().payload_bytes` bytes. Host and compressed output are staged in windows of at most
 * `pack_options::staging_buffer_bytes`. Staging, compaction and codec scratch together allocate at
 * most `plan.sizes().scratch_bytes` from the temporary resource. Compressed output synchronizes
 * the stream.
 *
 * Work is submitted to the stream captured by the plan. The caller must preserve the input and
 * destination until that stream reaches the operation.
 *
 * The same plan may be executed repeatedly while its input remains valid and unchanged.
 *
 * @throw std::invalid_argument if `destination` is smaller than `plan.sizes().payload_bytes`
 * @throw std::invalid_argument if `destination` is not aligned to `plan.sizes().payload_alignment`
 * @throw cudf::logic_error if compression fails for a region with a forced codec
 *
 * @param plan Prepared pack plan
 * @param destination Caller-owned output span
 * @param mr Memory resources for allocations freed before the call returns, including the staging
 *           buffers; allocations that live as long as the plan use the resources given to it
 * @return Host metadata and the number of payload bytes written
 */
pack_result pack_into(pack_plan const& plan,
                      std::span<uint8_t> destination,
                      cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Non-owning view of packed host metadata and device, pinned or pageable payload bytes.
 *
 * The metadata identifies whether the payload is compressed and which codec each region uses.
 */
struct packed_data_view {
  std::span<uint8_t const> metadata;  ///< Host metadata from `pack_into()`
  std::span<uint8_t const> payload;   ///< Device, pinned, or pageable bytes
};

/**
 * @brief Construct a zero-copy table view over an uncompressed packed payload.
 *
 * The returned view must not outlive either buffer in `input`.
 * Compressed inputs must be passed to `materialize()` instead.
 *
 * @throw std::invalid_argument if `input.metadata` describes a compressed payload
 * @throw cudf::logic_error if the payload is pageable host memory and the device cannot access
 * pageable memory
 * @throw cudf::logic_error if `input.metadata` or `input.payload` is truncated or malformed
 *
 * @param input Packed metadata and payload
 * @return A non-owning table view into `input.payload`
 */
table_view unpack_view(packed_data_view input);

/**
 * @brief Materialize an owning table from any supported packed representation.
 *
 * A pageable host payload is first copied to temporary device memory, and can be released once
 * this call returns. Device and pinned payloads are read in stream order and must remain valid
 * until the work on `stream` completes.
 *
 * @throw std::invalid_argument if a compressed device or pinned `input.payload` is not aligned to
 * the `payload_alignment` it was packed with
 * @throw cudf::logic_error if `input.metadata` or `input.payload` is truncated or malformed.
 * Corrupt compressed blocks are not reliably detected and may produce incorrect data instead.
 * @throw cudf::logic_error if the payload holds Cascaded blocks and `LIBCUDF_NVCOMP_POLICY`
 * disables nvCOMP
 *
 * @param input Packed metadata and payload
 * @param stream Stream used for the deep copy
 * @param mr Memory resources used for temporary allocations and the returned table
 * @return An owning table independent of the packed buffers
 */
std::unique_ptr<table> materialize(
  packed_data_view input,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Materialize an owning table from a subset of the packed top-level columns.
 *
 * Only the selected columns are copied or decompressed, and only their bytes are read from a
 * pageable host payload. Indices may repeat and appear in any order; each one produces an
 * independent column.
 *
 * A pageable payload can be released once this call returns. Device and pinned payloads are read
 * in stream order and must remain valid until the work on `stream` completes.
 *
 * @throw std::out_of_range if an index is not in `[0, num_columns)`
 * @throw std::invalid_argument if a compressed device or pinned `input.payload` is not aligned to
 * the `payload_alignment` it was packed with
 * @throw cudf::logic_error if `input.metadata` or `input.payload` is truncated or malformed.
 * Corrupt compressed blocks are not reliably detected and may produce incorrect data instead.
 * @throw cudf::logic_error if the payload holds Cascaded blocks and `LIBCUDF_NVCOMP_POLICY`
 * disables nvCOMP
 *
 * @param input Packed metadata and payload
 * @param column_indices Indices of the top-level columns to materialize, in output order
 * @param stream Stream used for the deep copy
 * @param mr Memory resources used for temporary allocations and the returned table
 * @return An owning table with one column per entry of `column_indices`
 */
std::unique_ptr<table> materialize(
  packed_data_view input,
  std::span<size_type const> column_indices,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Upper bound on the device memory `materialize(input)` allocates from the temporary
 * resource.
 *
 * Computed from `input.metadata`, the size of `input.payload` and its memory kind; the payload
 * bytes are not read, so the bound can be computed before the payload is filled.
 *
 * @throw std::invalid_argument if a compressed device or pinned `input.payload` is not aligned to
 * the `payload_alignment` it was packed with
 * @throw cudf::logic_error if `input.metadata` is truncated or malformed
 *
 * @param input Packed metadata and payload
 * @param stream Stream that `materialize()` will run on
 * @return Number of bytes
 */
std::size_t materialize_scratch_bytes(packed_data_view input,
                                      cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Upper bound on the device memory `materialize(input, column_indices)` allocates from the
 * temporary resource.
 *
 * Computed from `input.metadata`, the size of `input.payload` and its memory kind; the payload
 * bytes are not read, so the bound can be computed before the payload is filled.
 *
 * @throw std::out_of_range if an index is not in `[0, num_columns)`
 * @throw std::invalid_argument if a compressed device or pinned `input.payload` is not aligned to
 * the `payload_alignment` it was packed with
 * @throw cudf::logic_error if `input.metadata` is truncated or malformed
 *
 * @param input Packed metadata and payload
 * @param column_indices Indices of the top-level columns to materialize
 * @param stream Stream that `materialize()` will run on
 * @return Number of bytes
 */
std::size_t materialize_scratch_bytes(packed_data_view input,
                                      std::span<size_type const> column_indices,
                                      cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Describe the physical regions of a packed table from its host metadata alone.
 *
 * Accepts metadata from `pack_into()`, `cudf::pack()` and `chunked_pack`. Regions are listed in
 * payload order, with the descriptions `make_pack_plan_builder()` reports for the packed table,
 * and the codec recorded for each region, `pack_compression::none` for uncompressed metadata.
 *
 * With uncompressed metadata, a region starts at `pack_region_info::uncompressed_offset` in the
 * payload, so a reader in any memory, such as host memory, can find every buffer without the
 * layout rules of the packed format.
 *
 * @throw cudf::logic_error if `metadata` is truncated or malformed
 *
 * @param metadata Host metadata of a packed table
 * @return One description and codec per physical region
 */
std::vector<pack_region> get_packed_region_info(std::span<uint8_t const> metadata);

}  // namespace experimental

/**
 * @brief Produce the metadata used for packing a table stored in a contiguous buffer.
 *
 * The metadata from the `table_view` is copied into a host vector of bytes which can be used to
 * construct a `packed_columns` or `packed_table` structure. The caller is responsible for
 * guaranteeing that all of the columns in the table point into `contiguous_buffer`.
 *
 * @param table View of the table to pack
 * @param contiguous_buffer A contiguous buffer of device memory which contains the data referenced
 *        by the columns in `table`
 * @param buffer_size The size of `contiguous_buffer`
 * @return Vector of bytes representing the metadata used to `unpack` a packed_columns struct
 */
std::vector<uint8_t> pack_metadata(table_view const& table,
                                   uint8_t const* contiguous_buffer,
                                   size_t buffer_size);

/**
 * @brief Deserialize the result of `cudf::pack`.
 *
 * Converts the result of a serialized table into a `table_view` that points to the data stored in
 * the contiguous device buffer contained in `input`.
 *
 * It is the caller's responsibility to ensure that the `table_view` in the output does not outlive
 * the data in the input.
 *
 * No new device memory is allocated in this function.
 *
 * @param input The packed columns to unpack
 * @return The unpacked `table_view`
 */
table_view unpack(packed_columns const& input);

/**
 * @brief Deserialize packed table data using a sized metadata buffer.
 *
 * An empty metadata buffer represents a table with no columns and no rows.
 * The returned `table_view` must not outlive the device data in `gpu_data`.
 * No new device memory is allocated.
 *
 * @throws cudf::logic_error if non-empty metadata does not describe a valid column tree
 * @param metadata The host-side metadata buffer resulting from `cudf::pack`
 * @param gpu_data The device-side contiguous buffer referenced by the resulting `table_view`
 * @return The unpacked `table_view`
 */
table_view unpack(std::span<uint8_t const> const metadata, uint8_t const* gpu_data);

/**
 * @brief Deserialize the result of `cudf::pack`.
 *
 * Converts the result of a serialized table into a `table_view` that points to the data stored in
 * the contiguous device buffer contained in `gpu_data` using the metadata contained in the host
 * buffer `metadata`.
 *
 * It is the caller's responsibility to ensure that the `table_view` in the output does not outlive
 * the data in the input.
 *
 * No new device memory is allocated in this function.
 *
 * @param metadata The host-side metadata buffer resulting from the initial pack() call
 * @param gpu_data The device-side contiguous buffer storing the data that will be referenced by
 *        the resulting `table_view`
 * @return The unpacked `table_view`
 */
table_view unpack(uint8_t const* metadata, uint8_t const* gpu_data);

/**
 * @brief A non-owning view over the host metadata produced by `cudf::pack`.
 *
 * `packed_metadata_view` enables schema introspection — querying column types,
 * sizes, null counts, and nesting structure — without requiring device data
 * and building a `table_view`.
 *
 * The view interprets the serialized `packed_columns::metadata` wire
 * format.
 *
 * @code{.cpp}
 * auto packed = cudf::pack(table);
 * auto view   = cudf::packed_metadata_view(*packed.metadata);
 * std::cout << "columns: " << view.num_columns()
 *           << ", rows: "  << view.num_rows() << "\n";
 * for (cudf::size_type i = 0; i < view.num_columns(); i++) {
 *   auto col = view.column(i);
 *   std::cout << "  type=" << cudf::type_to_name(col.type())
 *             << " children=" << col.num_children() << "\n";
 * }
 * @endcode
 */
class packed_metadata_view {
 public:
  /**
   * @brief A non-owning view of a single column's metadata within packed column data.
   *
   * This lightweight view (two pointers) wraps a single serialized column entry and provides
   * access to its schema information (type, size, null count, children) without requiring
   * device data or building a `column_view`.
   *
   * Instances are obtained from `packed_metadata_view::column()` or
   * `packed_column_metadata::child()`. They remain valid as long as the underlying
   * metadata byte buffer is alive.
   */
  class column_view {
   public:
    /**
     * @brief @return The `data_type` of this column.
     */
    [[nodiscard]] data_type type() const;

    /**
     * @brief @return The number of rows in this column.
     */
    [[nodiscard]] size_type num_rows() const;

    /**
     * @brief @return The null count of this column.
     */
    [[nodiscard]] size_type null_count() const;

    /**
     * @brief @return The number of children of this column.
     */
    [[nodiscard]] size_type num_children() const;

    /**
     * @brief A view of the i-th child column's metadata.
     *
     * @throws std::out_of_range if `i` is not contained in `[0, num_children())`
     * @param i Index of the child column
     * @return A `packed_column_metadata_view` for the i-th child
     */
    [[nodiscard]] column_view child(size_type i) const;

   private:
    friend class packed_metadata_view;
    friend struct detail::packed_metadata_access;
    data_type _type{type_id::EMPTY};
    size_type _size{};
    size_type _null_count{};
    int64_t _data_offset{-1};
    int64_t _null_mask_offset{-1};
    size_type _num_children{};
    // Span from this entry to the end of the metadata buffer (needed for child traversal).
    std::span<std::uint8_t const> _buffer;
    explicit column_view(std::span<std::uint8_t const> buffer);
  };

  /**
   * @brief Construct a view from a metadata byte buffer.
   *
   * An empty buffer represents a table with no columns and no rows.
   *
   * @throws cudf::logic_error if a non-empty buffer does not describe a valid column tree.
   * @param buffer The metadata bytes (as produced by `cudf::pack`)
   */
  explicit packed_metadata_view(std::span<std::uint8_t const> buffer);

  /**
   * @brief @return The number of top-level columns.
   */
  [[nodiscard]] size_type num_columns() const;

  /**
   * @brief The number of rows in the table.
   *
   * @return The row count
   */
  [[nodiscard]] size_type num_rows() const;

  /**
   * @brief A view of the i-th top-level column's metadata.
   *
   * @throws std::out_of_range if `i` is not contained in `[0, num_columns())`
   * @param i Index of the top-level column
   * @return A `packed_metadata_view::column` for the i-th column
   */
  [[nodiscard]] column_view column(size_type i) const;

 private:
  // Span from the first top-level column entry to the end of the metadata buffer.
  std::span<std::uint8_t const> _entries;
  // Byte offset of each top-level column's entry within `_entries`.
  std::vector<std::size_t> _column_offsets;
  size_type _num_columns{};
  // Table row count, read directly from the serialized table header.
  size_type _num_rows{};
};

/** @} */
}  // namespace CUDF_EXPORT cudf
