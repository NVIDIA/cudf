/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/cache.hpp"
#include "jit/error.hpp"
#include "jit/helpers.hpp"
#include "jit/reflect.hpp"
#include "jit/util.hpp"
#include "join/jit/hash_join.cuh"
#include "join/jit/hash_join.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/join/hash_join_jit.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/buffer>

#include <rtcx/rtcx.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace {

using detail::jit_join_algorithm;
using detail::jit_join_args;
using detail::jit_join_phase;

bool supported_type(data_type type)
{
  return type.id() != type_id::EMPTY && (is_fixed_width(type) || type.id() == type_id::STRING);
}

void validate_side(join_input const& input,
                   std::string_view filter,
                   std::string_view predicate,
                   bool left)
{
  CUDF_EXPECTS(input.keys.num_columns() != 0, "Join keys must not be empty", std::invalid_argument);
  auto const words = (int64_t{input.keys.num_rows()} + 31) / 32;
  CUDF_EXPECTS(input.selection.empty() || std::cmp_greater_equal(input.selection.size(), words),
               "Join selection mask is too short",
               std::invalid_argument);
  CUDF_EXPECTS(input.filter_inputs.empty() || !filter.empty(),
               "Join filter inputs require a row filter",
               std::invalid_argument);
  CUDF_EXPECTS(input.predicate_inputs.empty() || !predicate.empty(),
               "Join predicate inputs require a pair predicate",
               std::invalid_argument);
  for (auto const& key : input.keys) {
    CUDF_EXPECTS(
      supported_type(key.type()),
      "JIT join keys must be fixed-width or STRING; nested and dictionary keys are unsupported",
      std::invalid_argument);
  }
  for (auto inputs : {input.predicate_inputs, input.filter_inputs}) {
    for (auto const& value : inputs) {
      if (auto const* column = std::get_if<column_view>(&value)) {
        CUDF_EXPECTS(column->size() == input.keys.num_rows(),
                     "Join callback columns must match their side's row count",
                     std::invalid_argument);
      }
      CUDF_EXPECTS(supported_type(jit::as_column_view(value).type()),
                   "Join callback values must be fixed-width or STRING",
                   std::invalid_argument);
      CUDF_EXPECTS(!std::holds_alternative<row_index>(value) &&
                     !(left ? std::holds_alternative<right_row_index>(value)
                            : std::holds_alternative<left_row_index>(value)),
                   "Join index inputs must identify their own side",
                   std::invalid_argument);
    }
  }
}

struct validate_bounds {
  template <typename T>
  void operator()(__int128_t minimum, __int128_t maximum) const
  {
    if constexpr (is_integral<T>()) {
      CUDF_EXPECTS(minimum >= static_cast<__int128_t>(std::numeric_limits<T>::lowest()) &&
                     maximum <= static_cast<__int128_t>(std::numeric_limits<T>::max()),
                   "Join key bounds must fit the key type",
                   std::invalid_argument);
    } else {
      CUDF_FAIL("Direct JIT join keys must be integral or Boolean", std::invalid_argument);
    }
  }
};

size_type domain_size(join_input const& left,
                      join_input const& right,
                      std::span<__int128_t const> bounds)
{
  CUDF_EXPECTS(bounds.size() == 2 * static_cast<size_t>(right.keys.num_columns()),
               "Direct JIT join requires one bound pair per key",
               std::invalid_argument);
  int64_t domain = 1;
  for (size_type i = 0; i < right.keys.num_columns(); ++i) {
    CUDF_EXPECTS(!left.keys.column(i).has_nulls() && !right.keys.column(i).has_nulls(),
                 "Direct JIT join keys must not contain nulls",
                 std::invalid_argument);
    auto minimum = bounds[2 * i];
    auto maximum = bounds[2 * i + 1];
    CUDF_EXPECTS(minimum <= maximum, "Join key bounds must be ordered", std::invalid_argument);
    type_dispatcher(right.keys.column(i).type(), validate_bounds{}, minimum, maximum);
    auto width = static_cast<__uint128_t>(maximum) - static_cast<__uint128_t>(minimum) + 1;
    CUDF_EXPECTS(width <= static_cast<__uint128_t>(std::numeric_limits<size_type>::max() / domain),
                 "Direct JIT join domain exceeds the CSR index range",
                 std::overflow_error);
    domain *= static_cast<int64_t>(width);
  }
  return static_cast<size_type>(domain);
}

struct join_reflection {
  std::vector<udf_input> columns;
  std::string keys;
  jit::kernel_reflection::type_reflection left_filter;
  jit::kernel_reflection::type_reflection right_filter;
  jit::kernel_reflection::type_reflection predicate;
};

join_reflection reflect(join_udf const& udf, join_input const& left, join_input const& right)
{
  join_reflection result;
  std::vector<udf_input> keys;
  for (auto const& key : left.keys) {
    keys.emplace_back(key);
  }
  result.keys = jit::kernel_reflection::make(null_aware::NO, keys, {}, {}).logical.input_accessors;
  result.columns = keys;
  for (auto const& key : right.keys) {
    result.columns.emplace_back(key);
  }

  auto append = [&](std::span<udf_input const> left_inputs,
                    std::span<udf_input const> right_inputs) {
    std::vector<udf_input> inputs;
    std::vector<int32_t> sources;
    std::vector<int32_t> indices;
    auto add = [&](std::span<udf_input const> side, int32_t table) {
      for (auto const& value : side) {
        indices.push_back(static_cast<int32_t>(result.columns.size()));
        sources.push_back(table);
        inputs.push_back(value);
        result.columns.push_back(value);
      }
    };
    add(left_inputs, 0);
    add(right_inputs, 1);
    std::array outputs{transform_output{data_type{type_id::BOOL8}}};
    return jit::kernel_reflection::make(udf.is_null_aware, inputs, outputs, {}, sources, indices)
      .logical;
  };
  result.left_filter  = append(left.filter_inputs, {});
  result.right_filter = append({}, right.filter_inputs);
  result.predicate    = append(left.predicate_inputs, right.predicate_inputs);
  return result;
}

kernel build_kernel(join_udf const& udf,
                    join_reflection const& reflected,
                    jit_join_algorithm algorithm,
                    bool outer,
                    null_equality compare_nulls)
{
  auto instance =
    rtcx::reflect_template("cudf::detail::jit_hash_join",
                           std::format("static_cast<cudf::detail::jit_join_algorithm>({})",
                                       static_cast<int32_t>(algorithm)),
                           rtcx::reflect(outer),
                           rtcx::reflect(compare_nulls == null_equality::EQUAL),
                           rtcx::reflect(udf.is_null_aware == null_aware::YES),
                           rtcx::reflect(!udf.left_filter.empty()),
                           rtcx::reflect(!udf.right_filter.empty()),
                           rtcx::reflect(!udf.predicate.empty()),
                           reflected.keys,
                           reflected.predicate.input_accessors,
                           reflected.left_filter.input_accessors,
                           reflected.right_filter.input_accessors);
  auto config = std::format(R"CUDA(
#define CUDF_KERNEL_INSTANCE {}
#define CUDF_JOIN_LEFT_FILTER_TYPE {}
#define CUDF_JOIN_RIGHT_FILTER_TYPE {}
#define CUDF_JOIN_PREDICATE_TYPE {}
)CUDA",
                            instance,
                            reflected.left_filter.udf_signature,
                            reflected.right_filter.udf_signature,
                            reflected.predicate.udf_signature);
  std::array names{"cudf/detail/kernel_instance.cuh"};
  std::array headers{config.c_str()};
  auto path     = "cudf/cpp/src/join/jit/hash_join_kernel.cu";
  auto fragment = get_kernel_fragment(path, path, names, headers, instance, false);
  std::vector<udf_adapter> callbacks;
  if (!udf.left_filter.empty()) {
    callbacks.push_back(
      {udf.left_filter, "__cudf_join_left_filter", reflected.left_filter.parameters});
  }
  if (!udf.right_filter.empty()) {
    callbacks.push_back(
      {udf.right_filter, "__cudf_join_right_filter", reflected.right_filter.parameters});
  }
  if (!udf.predicate.empty()) {
    callbacks.push_back({udf.predicate, "__cudf_join_predicate", reflected.predicate.parameters});
  }
  auto adapter = get_udf_adapter(callbacks);
  std::vector<rtcx::memory_fragment> fragments{
    jit::as_rtcx_fragment({lto_binary_type::LTO_IR, fragment->view()})};
  if (adapter) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, adapter->view()}));
  }
  for (auto const& fragment : udf.fragments) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }
  return get_lto_linked_kernel(path, {}, fragments);
}

void scan_build_offsets(cuda::device_buffer<size_type>& offsets,
                        cuda::stream_ref stream,
                        memory_resources mr)
{
  size_t bytes{};
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    nullptr, bytes, offsets.data(), offsets.data(), offsets.size(), stream.get()));
  cuda::device_buffer<std::byte> scratch{stream, mr.get_temporary_mr(), bytes, cuda::no_init};
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    scratch.data(), bytes, offsets.data(), offsets.data(), offsets.size(), stream.get()));
}

auto execute_join(jit_join_algorithm algorithm,
                  bool outer,
                  join_udf const& udf,
                  join_input const& left,
                  join_input const& right,
                  null_equality compare_nulls,
                  std::span<__int128_t const> bounds,
                  cuda::stream_ref stream,
                  memory_resources mr)
{
  CUDF_FUNC_RANGE();
  validate_side(left, udf.left_filter, udf.predicate, true);
  validate_side(right, udf.right_filter, udf.predicate, false);
  CUDF_EXPECTS(left.keys.num_columns() == right.keys.num_columns(),
               "JIT join key counts must match",
               std::invalid_argument);
  for (size_type i = 0; i < left.keys.num_columns(); ++i) {
    CUDF_EXPECTS(left.keys.column(i).type() == right.keys.column(i).type(),
                 "JIT join key types and decimal scales must match",
                 std::invalid_argument);
  }
  CUDF_EXPECTS((udf.left_filter.empty() && udf.right_filter.empty() && udf.predicate.empty()) ||
                 !udf.fragments.empty(),
               "Join callbacks require device fragments",
               std::invalid_argument);
  auto const domain = algorithm == jit_join_algorithm::HASH_CSR ? right.keys.num_rows()
                                                                : domain_size(left, right, bounds);
  if (algorithm == jit_join_algorithm::BLOCK_LOCAL) {
    CUDF_EXPECTS(domain <= 256 && right.keys.num_rows() <= 1024,
                 "Block-local JIT join requires at most 256 domain slots and 1024 build rows",
                 std::invalid_argument);
  }
  auto allocate_result = [&](size_t rows) {
    CUDF_EXPECTS(rows <= std::numeric_limits<size_t>::max() / sizeof(size_type),
                 "Join output allocation size overflows",
                 std::overflow_error);
    return std::pair{std::make_unique<cuda::device_buffer<size_type>>(
                       stream, mr.get_output_mr(), rows, cuda::no_init),
                     std::make_unique<cuda::device_buffer<size_type>>(
                       stream, mr.get_output_mr(), rows, cuda::no_init)};
  };
  if (left.keys.num_rows() == 0) { return allocate_result(0); }

  auto reflected = reflect(udf, left, right);
  auto compiled  = build_kernel(udf, reflected, algorithm, outer, compare_nulls);
  using handle   = std::unique_ptr<column_device_view, std::function<void(column_device_view*)>>;
  std::vector<handle> handles;
  auto host_columns =
    detail::make_empty_pinned_vector<column_device_view_core>(reflected.columns.size(), stream);
  for (auto const& input : reflected.columns) {
    if (auto const* data = std::get_if<user_data>(&input)) {
      host_columns.push_back(column_device_view_core{*data});
    } else {
      auto view =
        column_device_view::create(jit::as_column_view(input), stream, mr.get_temporary_mr());
      host_columns.push_back(*view);
      handles.push_back(std::move(view));
    }
  }
  auto temporary = mr.get_temporary_mr();
  cuda::device_buffer<column_device_view_core> columns{
    stream, temporary, host_columns.size(), cuda::no_init};
  detail::cuda_memcpy_async<column_device_view_core>(columns, host_columns, stream);
  cuda::device_buffer<detail::jit_join_key_range> device_bounds{
    stream, temporary, bounds.size() / 2, cuda::no_init};
  auto host_bounds =
    detail::make_empty_pinned_vector<detail::jit_join_key_range>(bounds.size() / 2, stream);
  for (size_t i = 0; i < bounds.size(); i += 2) {
    host_bounds.push_back(
      {static_cast<uint64_t>(bounds[i]), static_cast<uint32_t>(bounds[i + 1] - bounds[i] + 1)});
  }
  if (!bounds.empty()) {
    detail::cuda_memcpy_async<detail::jit_join_key_range>(device_bounds, host_bounds, stream);
  }

  auto capacity = algorithm == jit_join_algorithm::HASH_CSR
                    ? static_cast<uint64_t>(right.keys.num_rows()) * 2 + 1
                    : 0;
  CUDF_EXPECTS(capacity <= std::numeric_limits<uint32_t>::max(),
               "JIT HashCSR capacity exceeds the address range",
               std::overflow_error);
  cuda::device_buffer<detail::hash_table_slot_type> slots{
    stream, temporary, capacity, cuda::no_init};
  auto global_csr       = algorithm != jit_join_algorithm::BLOCK_LOCAL;
  auto cache_build_rows = global_csr || !udf.right_filter.empty() || !right.selection.empty();
  cuda::device_buffer<size_type> build_offsets{
    stream, temporary, global_csr ? static_cast<size_t>(domain) + 1 : 0, cuda::no_init};
  cuda::device_buffer<size_type> build_rows{
    stream, temporary, global_csr ? static_cast<size_t>(right.keys.num_rows()) : 0, cuda::no_init};
  cuda::device_buffer<size_type> representatives{
    stream,
    temporary,
    cache_build_rows ? static_cast<size_t>(right.keys.num_rows()) : 0,
    cuda::no_init};
  cuda::device_buffer<size_type> probe_groups{
    stream, temporary, static_cast<size_t>(left.keys.num_rows()), cuda::no_init};
  cuda::device_buffer<int64_t> offsets{
    stream, temporary, static_cast<size_t>(left.keys.num_rows()) + 1, cuda::no_init};
  detail::device_scalar<detail::packed_evaluation_status> status{
    detail::evaluation_status::success, stream, temporary};
  if (!slots.empty()) {
    CUDF_CUDA_TRY(cudaMemsetAsync(
      slots.data(), 0xff, slots.size() * sizeof(detail::hash_table_slot_type), stream.get()));
  }
  if (!build_offsets.empty()) {
    CUDF_CUDA_TRY(cudaMemsetAsync(
      build_offsets.data(), 0, build_offsets.size() * sizeof(size_type), stream.get()));
  }
  CUDF_CUDA_TRY(
    cudaMemsetAsync(offsets.data() + left.keys.num_rows(), 0, sizeof(int64_t), stream.get()));
  auto row_bits = std::bit_width(static_cast<uint32_t>(right.keys.num_rows()));
  jit_join_args args{
    .left_rows       = left.keys.num_rows(),
    .right_rows      = right.keys.num_rows(),
    .domain          = domain,
    .columns         = columns.data(),
    .left_selection  = left.selection.empty() ? nullptr : left.selection.data(),
    .right_selection = right.selection.empty() ? nullptr : right.selection.data(),
    .bounds          = device_bounds.data(),
    .map           = {slots.data(), static_cast<uint32_t>(capacity), (uint32_t{1} << row_bits) - 1},
    .build_offsets = build_offsets.data(),
    .build_rows    = build_rows.data(),
    .representatives = representatives.data(),
    .probe_groups    = probe_groups.data(),
    .output_offsets  = offsets.data(),
    .left_indices    = nullptr,
    .right_indices   = nullptr,
    .status          = status.data()};
  auto config = compiled.max_occupancy_config(0, 256);
  auto launch = [&](jit_join_phase phase, size_type rows) {
    if (rows == 0) { return; }
    auto grid = std::min<int64_t>((int64_t{rows} + 255) / 256, config.min_grid_size);
    compiled.launch_with({static_cast<uint32_t>(grid)}, {256}, 0, stream, phase, args);
  };
  if (cache_build_rows) { launch(jit_join_phase::BUILD, right.keys.num_rows()); }
  if (!udf.right_filter.empty()) {
    detail::handle_evaluation_status(
      status.value(stream), {}, "JIT join right filter", "right row");
  }
  if (global_csr) {
    scan_build_offsets(build_offsets, stream, mr);
    launch(jit_join_phase::FILL, right.keys.num_rows());
    representatives = cuda::device_buffer<size_type>{stream, temporary, 0, cuda::no_init};
  }
  launch(jit_join_phase::COUNT, left.keys.num_rows());
  if (!udf.left_filter.empty() || !udf.predicate.empty()) {
    detail::handle_evaluation_status(status.value(stream), {}, "JIT join filter", "left row");
  }
  auto total = detail::sizes_to_offsets(
    offsets.begin(), offsets.end(), offsets.begin(), 0, stream, mr.as_temporary());
  // Emission uses cached representatives and CSR ranges, so the lookup table can be retired now.
  slots = cuda::device_buffer<detail::hash_table_slot_type>{stream, temporary, 0, cuda::no_init};
  auto result        = allocate_result(static_cast<size_t>(total));
  args.left_indices  = result.first->data();
  args.right_indices = result.second->data();
  if (total != 0) { launch(jit_join_phase::EMIT, left.keys.num_rows()); }
  if (!udf.predicate.empty()) {
    detail::handle_evaluation_status(status.value(stream), {}, "JIT join predicate", "left row");
  }
  return result;
}

}  // namespace

auto inner_join_jit(join_udf const& udf,
                    join_input const& left,
                    join_input const& right,
                    null_equality compare_nulls,
                    cuda::stream_ref stream,
                    memory_resources mr)
  -> std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
               std::unique_ptr<cuda::device_buffer<size_type>>>
{
  return execute_join(
    jit_join_algorithm::HASH_CSR, false, udf, left, right, compare_nulls, {}, stream, mr);
}

auto left_join_jit(join_udf const& udf,
                   join_input const& left,
                   join_input const& right,
                   null_equality compare_nulls,
                   cuda::stream_ref stream,
                   memory_resources mr)
  -> std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
               std::unique_ptr<cuda::device_buffer<size_type>>>
{
  return execute_join(
    jit_join_algorithm::HASH_CSR, true, udf, left, right, compare_nulls, {}, stream, mr);
}

auto direct_inner_join_jit(join_udf const& udf,
                           join_input const& left,
                           join_input const& right,
                           std::span<__int128_t const> bounds,
                           cuda::stream_ref stream,
                           memory_resources mr)
  -> std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
               std::unique_ptr<cuda::device_buffer<size_type>>>
{
  return execute_join(jit_join_algorithm::DIRECT_CSR,
                      false,
                      udf,
                      left,
                      right,
                      null_equality::EQUAL,
                      bounds,
                      stream,
                      mr);
}

auto direct_left_join_jit(join_udf const& udf,
                          join_input const& left,
                          join_input const& right,
                          std::span<__int128_t const> bounds,
                          cuda::stream_ref stream,
                          memory_resources mr)
  -> std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
               std::unique_ptr<cuda::device_buffer<size_type>>>
{
  return execute_join(jit_join_algorithm::DIRECT_CSR,
                      true,
                      udf,
                      left,
                      right,
                      null_equality::EQUAL,
                      bounds,
                      stream,
                      mr);
}

auto detail::block_local_join_jit(bool outer,
                                  join_udf const& udf,
                                  join_input const& left,
                                  join_input const& right,
                                  std::span<__int128_t const> bounds,
                                  cuda::stream_ref stream,
                                  memory_resources mr)
  -> std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
               std::unique_ptr<cuda::device_buffer<size_type>>>
{
  return execute_join(jit_join_algorithm::BLOCK_LOCAL,
                      outer,
                      udf,
                      left,
                      right,
                      null_equality::EQUAL,
                      bounds,
                      stream,
                      mr);
}

}  // namespace cudf
