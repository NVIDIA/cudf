/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/error.hpp"
#include "join/filter_join_indices/filter_passing_set.cuh"
#include "join/join_common_utils.hpp"

#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/algorithms/reduce.cuh>
#include <cudf/detail/cuco_helpers.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/errc.hpp>
#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/mr/polymorphic_allocator.hpp>

#include <cub/device/device_transform.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <jit/cache.hpp>
#include <jit/helpers.hpp>
#include <jit/kernel_reflection.hpp>
#include <jit/row_ir.hpp>
#include <jit/util.hpp>
#include <rtcx/rtcx.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace detail {

namespace {

std::vector<encoded_column_view> make_encoded_inputs(std::span<transform_input const> inputs,
                                                     std::span<int32_t> sources,
                                                     size_type left_rows,
                                                     size_type right_rows,
                                                     int64_t pairs)
{
  std::vector<encoded_column_view> result;
  int64_t const rows[]{left_rows, right_rows, pairs};
  for (int32_t i = 0; i < std::ssize(inputs); ++i) {
    result.push_back(std::visit(
      [&](auto const& input) -> encoded_column_view {
        using T = std::remove_cvref_t<decltype(input)>;
        if constexpr (std::is_same_v<T, column_view>) {
          return encoded_column_view::from_column_view(input, rows[sources[i]], true);
        } else if constexpr (std::is_same_v<T, scalar_column_view>) {
          return encoded_column_view::from_column_view(
            input.as_column_view(), rows[sources[i]], false);
        } else if constexpr (std::is_same_v<T, user_data>) {
          return encoded_column_view::constant(input, rows[sources[i]]);
        } else {
          static_assert(std::is_same_v<T, row_index> || std::is_same_v<T, left_row_index> ||
                        std::is_same_v<T, right_row_index>);
          CUDF_EXPECTS((!std::is_same_v<T, row_index>),
                       "Join index inputs must be left_row_index or right_row_index",
                       std::invalid_argument);
          sources[i] = std::is_same_v<T, left_row_index> ? 0 : 1;
          return encoded_column_view::indices<size_type>(0, rows[sources[i]]);
        }
      },
      inputs[i]));
  }
  return result;
}

kernel build_join_filter_kernel(transform_udf const& udf,
                                std::span<encoded_column_view const> inputs,
                                std::span<int32_t const> sources)
{
  CUDF_FUNC_RANGE();
  auto is_null_aware = udf.is_null_aware == null_aware::YES;
  std::vector<std::string> accessors;
  std::vector<std::string> parameters{is_null_aware ? "cuda::std::optional<bool>*" : "bool*"};
  std::vector<kernel_reflection::codec_binding> bindings;
  int32_t next_column[3]{};
  for (int32_t i = 0; i < std::ssize(inputs); ++i) {
    auto const& input = inputs[i];
    using enum encoded_column_view::accessor_type;
    CUDF_EXPECTS(input.accessor() == USER_DATA || is_fixed_width(input.decoded_type()) ||
                   input.decoded_type().id() == type_id::STRING,
                 "Join filters support fixed-width, string and user-data inputs",
                 std::invalid_argument);
    for (auto const* decoder : {&input.value_decoder(), &input.validity_decoder()}) {
      CUDF_EXPECTS(!decoder->has_value() || (*decoder)->has_tiling(1),
                   "JIT join filters require TileDim 1 decoding",
                   std::invalid_argument);
    }
    auto reflected = kernel_reflection::reflect_accessor(
      input, i, accessor_binding{{2 * i, 1, 1}, {2 * i + 1, 1, 1}}, true, true);
    // The outer index selects a row domain; the inner index selects its column.
    auto accessor = rtcx::reflect_template(
      "cudf::detail::indexed", rtcx::reflect(next_column[sources[i]]++), reflected.name);
    accessors.push_back(
      rtcx::reflect_template("cudf::detail::indexed", rtcx::reflect(sources[i]), accessor));
    auto plain = input.accessor() == USER_DATA || input.accessor() == INDEXED;
    parameters.push_back(is_null_aware && !plain
                           ? rtcx::reflect_template("cuda::std::optional", reflected.value_type)
                           : reflected.value_type);
    if (reflected.binding.has_value()) { bindings.push_back(*reflected.binding); }
  }
  auto name      = rtcx::reflect_template("cudf::join::jit::filter_join_kernel",
                                     rtcx::reflect(is_null_aware),
                                     rtcx::reflect_template("cudf::jit::type_list", accessors));
  auto signature = std::format("cudf::errc({})", string_join(parameters, {}, ", "));
  auto kernel_fragment =
    jit::get_udf_kernel_fragment("cudf/cpp/src/join/jit/filter_join_kernel.cu", name, signature);
  auto const fragment_name = jit::kernel_fragment_name(name, signature);
  auto adapter             = get_udf_adapter(udf.symbol, jit::transform_entry_point, parameters);

  std::vector<rtcx::memory_fragment> fragments{{.data = kernel_fragment->view(),
                                                .type = rtcx::binary_type::LTO_IR,
                                                .name = fragment_name.c_str()}};

  if (adapter) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, adapter->view()}));
  }

  for (auto& fragment : udf.fragments) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }

  auto binder = kernel_reflection::get_codec_binder_fragment(inputs, bindings);
  if (binder.has_value()) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, (*binder)->view()}));
  }
  for (auto const& fragment : kernel_reflection::collect_fragments(inputs)) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }
  return get_lto_linked_kernel("cudf/cpp/src/join/jit/filter_join_kernel.cu", {}, fragments);
}

// Launch the JIT kernel for join filtering
void launch_join_filter_kernel(kernel const& kernel,
                               cudf::device_span<size_type const> left_indices,
                               cudf::device_span<size_type const> right_indices,
                               std::span<encoded_column_view const> inputs,
                               std::span<int32_t const> sources,
                               bool* predicate_results,
                               std::span<error_operator const> error_operator_map,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  std::array<std::vector<encoded_column_view>, 3> columns;
  for (int32_t i = 0; i < std::ssize(inputs); ++i) {
    columns[sources[i]].push_back(inputs[i]);
  }
  auto left  = encoded_table_view{std::move(columns[0])}.to_device(stream, mr.as_temporary());
  auto right = encoded_table_view{std::move(columns[1])}.to_device(stream, mr.as_temporary());
  auto extra = encoded_table_view{std::move(columns[2])}.to_device(stream, mr.as_temporary());

  device_scalar<packed_evaluation_status> d_status(
    evaluation_status::success, stream, mr.get_temporary_mr());
  auto const num_pairs = static_cast<int64_t>(left_indices.size());
  auto const cfg       = kernel.max_occupancy_config(0, 0);
  kernel.launch_with({cfg.min_grid_size},
                     {cfg.block_size},
                     0,
                     stream,
                     num_pairs,
                     left_indices.data(),
                     right_indices.data(),
                     left.columns().data(),
                     left.varying().data(),
                     right.columns().data(),
                     right.varying().data(),
                     extra.columns().data(),
                     extra.varying().data(),
                     predicate_results,
                     d_status.data());
  handle_evaluation_status(
    d_status.value(stream), error_operator_map, "Join filter evaluation", "left row");
}

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
make_empty_result(cuda::stream_ref stream, cudf::memory_resources mr)
{
  return {std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr()),
          std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr())};
}

// Same join semantics handling as the AST version
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
apply_join_semantics(size_type left_rows,
                     cudf::device_span<size_type const> left_indices,
                     cudf::device_span<size_type const> right_indices,
                     cudf::device_span<bool const> predicate_results,
                     join_kind join_kind,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr)
{
  cudf::memory_resources mrs{mr};
  auto make_result_vectors = [&](std::size_t size) {
    return std::pair{std::make_unique<cuda::device_buffer<size_type>>(
                       stream, mr.get_output_mr(), size, cuda::no_init),
                     std::make_unique<cuda::device_buffer<size_type>>(
                       stream, mr.get_output_mr(), size, cuda::no_init)};
  };

  auto predicate_results_ptr = predicate_results.data();
  auto left_ptr              = left_indices.data();

  // Handle different join semantics - same logic as AST version
  if (join_kind == join_kind::INNER_JOIN) {
    // INNER_JOIN: only keep pairs that satisfy the predicate
    auto valid_predicate = [=] __device__(std::size_t i) -> bool {
      return predicate_results_ptr[i];
    };

    auto const num_valid = cudf::detail::count_if(cuda::counting_iterator<std::size_t>{0},
                                                  cuda::counting_iterator{left_indices.size()},
                                                  valid_predicate,
                                                  stream,
                                                  mrs.as_temporary());

    if (num_valid == 0) { return make_empty_result(stream, mr); }

    auto [filtered_left_indices, filtered_right_indices] = make_result_vectors(num_valid);

    auto input_iter =
      cuda::make_zip_iterator(cuda::std::tuple{left_indices.begin(), right_indices.begin()});
    auto output_iter = cuda::make_zip_iterator(
      cuda::std::tuple{filtered_left_indices->begin(), filtered_right_indices->begin()});

    cudf::detail::copy_if(input_iter,
                          input_iter + left_indices.size(),
                          cuda::counting_iterator<std::size_t>{0},
                          output_iter,
                          valid_predicate,
                          stream,
                          mrs.as_temporary());

    return std::pair{std::move(filtered_left_indices), std::move(filtered_right_indices)};

  } else if (join_kind == join_kind::LEFT_JOIN) {
    // LEFT_JOIN: Keep all left rows, nullify right indices for failed predicates
    // Using same complex logic as AST version with hash set for unmatched left rows
    filter_passing_set_type filter_passing_indices{
      cuco::extent{static_cast<std::size_t>(left_rows)},
      cudf::detail::CUCO_DESIRED_LOAD_FACTOR,
      cuco::empty_key{-1},
      {},
      filter_passing_probing_scheme_type{filter_passing_hash_type{0}, filter_passing_hash_type{1}},
      {},
      {},
      rmm::mr::polymorphic_allocator<char>{mr.get_temporary_mr()},
      stream.get()};

    auto predicate_func = [predicate_results_ptr] __device__(std::size_t idx) -> bool {
      return static_cast<bool>(predicate_results_ptr[idx]);
    };
    auto const num_filter_passing =
      filter_passing_indices.insert_if(left_ptr,
                                       left_ptr + left_indices.size(),
                                       cuda::counting_iterator<std::size_t>{0},
                                       predicate_func,
                                       stream.get());

    auto const num_invalid = left_rows - num_filter_passing;

    auto const num_valid = cudf::detail::count_if(
      cuda::counting_iterator<std::size_t>{0},
      cuda::counting_iterator{left_indices.size()},
      [predicate_results_ptr] __device__(std::size_t i) -> bool {
        return predicate_results_ptr[i];
      },
      stream,
      mrs.as_temporary());
    auto const output_size = num_valid + num_invalid;
    if (output_size == 0) { return make_empty_result(stream, mr); }

    auto [filtered_left_indices, filtered_right_indices] = make_result_vectors(output_size);
    if (num_valid > 0) {
      auto input_iter =
        cuda::make_zip_iterator(cuda::std::tuple{left_indices.begin(), right_indices.begin()});
      auto output_iter = cuda::make_zip_iterator(
        cuda::std::tuple{filtered_left_indices->begin(), filtered_right_indices->begin()});
      auto valid_predicate = [predicate_results_ptr] __device__(auto i) -> bool {
        return predicate_results_ptr[i];
      };

      cudf::detail::copy_if(input_iter,
                            input_iter + left_indices.size(),
                            cuda::counting_iterator<std::size_t>{0},
                            output_iter,
                            valid_predicate,
                            stream,
                            mrs.as_temporary());
    }
    if (num_invalid > 0) {
      auto filter_passing_indices_ref = filter_passing_indices.ref(cuco::contains);
      auto is_unmatched_idx = [filter_passing_indices_ref] __device__(size_type idx) -> bool {
        auto is_unmatched = !filter_passing_indices_ref.contains(idx);
        return is_unmatched;
      };
      cudf::detail::copy_if(cuda::counting_iterator<std::size_t>{0},
                            cuda::counting_iterator{static_cast<std::size_t>(left_rows)},
                            filtered_left_indices->begin() + num_valid,
                            is_unmatched_idx,
                            stream,
                            mrs.as_temporary());

      cub::DeviceTransform::Fill(
        filtered_right_indices->begin() + num_valid, num_invalid, JoinNoMatch, stream.get());
    }

    return std::pair{std::move(filtered_left_indices), std::move(filtered_right_indices)};

  } else {
    CUDF_FAIL("Unsupported join kind for filter_join_indices_jit");
  }
}

void validate_column_type(column_view const& col, char const* source)
{
  CUDF_EXPECTS(cudf::is_fixed_width(col.type()) || col.type().id() == type_id::STRING,
               std::format("filter_join_indices_jit does not support column type {} in the {}.",
                           cudf::type_to_name(col.type()),
                           source),
               std::invalid_argument);
}

void validate_filter_indices(device_span<size_type const> left_indices,
                             device_span<size_type const> right_indices,
                             join_kind kind)
{
  CUDF_EXPECTS(left_indices.size() == right_indices.size(),
               "Left and right index arrays must have the same size",
               std::invalid_argument);

  CUDF_EXPECTS(
    kind == join_kind::INNER_JOIN || kind == join_kind::LEFT_JOIN || kind == join_kind::FULL_JOIN,
    "filter_join_indices_jit only supports INNER_JOIN, LEFT_JOIN, and FULL_JOIN.",
    std::invalid_argument);
}

void validate_filter_inputs(cudf::table_view const& left,
                            cudf::table_view const& right,
                            cudf::device_span<size_type const> left_indices,
                            cudf::device_span<size_type const> right_indices,
                            join_kind join_kind,
                            std::span<transform_input const> extra_inputs = {})
{
  validate_filter_indices(left_indices, right_indices, join_kind);

  for (auto const& col : left) {
    validate_column_type(col, "left table");
  }
  for (auto const& col : right) {
    validate_column_type(col, "right table");
  }

  for (auto const& input : extra_inputs) {
    CUDF_EXPECTS(!std::holds_alternative<row_index>(input),
                 "Join index inputs must be left_row_index or right_row_index",
                 std::invalid_argument);
    validate_column_type(jit::as_column_view(input), "extra inputs");
    auto const* col = std::get_if<column_view>(&input);
    CUDF_EXPECTS(col == nullptr || std::cmp_equal(col->size(), left_indices.size()),
                 "Extra input columns must have one row per index pair",
                 std::invalid_argument);
  }
}

// Evaluates the predicate on every input pair and applies the join semantics. The predicate sees
// extra input columns at each pair's position, and pairs with a `JoinNoMatch` side fail without
// being evaluated, so a FULL join is the LEFT join of the same maps plus the unmatched right rows.
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
evaluate_join_filter(kernel const& kernel,
                     size_type left_rows,
                     size_type right_rows,
                     cudf::device_span<size_type const> left_indices,
                     cudf::device_span<size_type const> right_indices,
                     std::span<encoded_column_view const> inputs,
                     std::span<int32_t const> sources,
                     std::span<error_operator const> error_operator_map,
                     join_kind join_kind,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr)
{
  auto predicate_results =
    cuda::device_buffer<bool>(stream, mr.get_temporary_mr(), left_indices.size(), cuda::no_init);
  launch_join_filter_kernel(kernel,
                            left_indices,
                            right_indices,
                            inputs,
                            sources,
                            predicate_results.data(),
                            error_operator_map,
                            stream,
                            mr);

  if (join_kind != join_kind::FULL_JOIN) {
    return apply_join_semantics(
      left_rows, left_indices, right_indices, predicate_results, join_kind, stream, mr);
  }
  return finalize_full_join(
    apply_join_semantics(
      left_rows, left_indices, right_indices, predicate_results, join_kind::LEFT_JOIN, stream, mr),
    left_rows,
    right_rows,
    stream,
    mr);
}

}  // anonymous namespace

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(cudf::table_view const& left,
                        cudf::table_view const& right,
                        cudf::device_span<size_type const> left_indices,
                        cudf::device_span<size_type const> right_indices,
                        transform_udf const& predicate,
                        join_kind join_kind,
                        std::span<transform_input const> extra_inputs,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(!predicate.symbol.empty() && !predicate.fragments.empty(),
               "A join predicate requires an exported symbol and device modules",
               std::invalid_argument);
  validate_filter_inputs(left, right, left_indices, right_indices, join_kind, extra_inputs);

  if (left_indices.empty()) { return make_empty_result(stream, mr); }

  std::vector<transform_input> inputs;
  std::vector<int32_t> table_sources;
  for (auto const& col : left) {
    inputs.emplace_back(col);
    table_sources.emplace_back(0);
  }
  for (auto const& col : right) {
    inputs.emplace_back(col);
    table_sources.emplace_back(1);
  }
  // Extra columns are read at the pair index.
  for (auto const& input : extra_inputs) {
    inputs.push_back(input);
    table_sources.emplace_back(2);
  }

  auto encoded = make_encoded_inputs(
    inputs, table_sources, left.num_rows(), right.num_rows(), left_indices.size());
  auto kernel = build_join_filter_kernel(predicate, encoded, table_sources);
  return evaluate_join_filter(kernel,
                              left.num_rows(),
                              right.num_rows(),
                              left_indices,
                              right_indices,
                              encoded,
                              table_sources,
                              {},
                              join_kind,
                              stream,
                              mr);
}

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(cudf::table_view const& left,
                        cudf::table_view const& right,
                        cudf::device_span<size_type const> left_indices,
                        cudf::device_span<size_type const> right_indices,
                        ast::expression const& predicate,
                        join_kind join_kind,
                        cudf::lto_fragments fragments,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  validate_filter_inputs(left, right, left_indices, right_indices, join_kind);

  if (left_indices.empty()) { return make_empty_result(stream, mr); }

  // Convert AST predicate to JIT code
  auto filter_result = row_ir::ast_converter::filter(row_ir::target::CUDA,
                                                     predicate,
                                                     fragments,
                                                     left,
                                                     right,
                                                     jit::transform_entry_point,
                                                     stream,
                                                     mr.get_temporary_mr());
  auto compiled = get_user_fragment("cudf_row_ir.cu", filter_result.udf.c_str(), {}, {}, {}, true);
  std::vector<lto_fragment> modules(filter_result.lto_fragments.begin(),
                                    filter_result.lto_fragments.end());
  modules.push_back({lto_binary_type::LTO_IR, compiled->view()});
  transform_udf udf{filter_result.udf_expression, modules, filter_result.is_null_aware};
  std::vector<int32_t> sources;
  for (auto source : filter_result.input_table_sources) {
    sources.push_back(source.value_or(2));
  }
  auto inputs = make_encoded_inputs(
    filter_result.inputs, sources, left.num_rows(), right.num_rows(), left_indices.size());
  auto kernel = build_join_filter_kernel(udf, inputs, sources);
  return evaluate_join_filter(kernel,
                              left.num_rows(),
                              right.num_rows(),
                              left_indices,
                              right_indices,
                              inputs,
                              sources,
                              filter_result.error_operator_map,
                              join_kind,
                              stream,
                              mr);
}

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(encoded_table_view const& left,
                        encoded_table_view const& right,
                        device_span<size_type const> left_indices,
                        device_span<size_type const> right_indices,
                        transform_udf const& predicate,
                        join_kind kind,
                        std::span<encoded_column_view const> extra_inputs,
                        cuda::stream_ref stream,
                        memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(!predicate.symbol.empty() && !predicate.fragments.empty(),
               "A join predicate requires an exported symbol and device modules",
               std::invalid_argument);
  validate_filter_indices(left_indices, right_indices, kind);
  CUDF_EXPECTS(left.num_rows() <= std::numeric_limits<size_type>::max() &&
                 right.num_rows() <= std::numeric_limits<size_type>::max(),
               "Join inputs exceed the cuDF row limit",
               std::overflow_error);
  for (auto const& input : extra_inputs) {
    CUDF_EXPECTS(std::cmp_equal(input.size(), left_indices.size()),
                 "Extra inputs must have one logical row per index pair",
                 std::invalid_argument);
  }
  if (left_indices.empty()) { return make_empty_result(stream, mr); }

  std::vector<encoded_column_view> inputs;
  std::vector<int32_t> sources;
  auto append = [&](auto const& columns, int32_t source) {
    for (auto const& column : columns) {
      inputs.push_back(column);
      sources.push_back(source);
    }
  };
  append(left, 0);
  append(right, 1);
  append(extra_inputs, 2);
  auto kernel = build_join_filter_kernel(predicate, inputs, sources);
  return evaluate_join_filter(kernel,
                              left.num_rows(),
                              right.num_rows(),
                              left_indices,
                              right_indices,
                              inputs,
                              sources,
                              {},
                              kind,
                              stream,
                              mr);
}

}  // namespace detail

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(encoded_table_view const& left,
                        encoded_table_view const& right,
                        device_span<size_type const> left_indices,
                        device_span<size_type const> right_indices,
                        transform_udf const& predicate,
                        join_kind kind,
                        std::span<encoded_column_view const> extra_inputs,
                        cuda::stream_ref stream,
                        memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::filter_join_indices_jit(
    left, right, left_indices, right_indices, predicate, kind, extra_inputs, stream, mr);
}

// Public API implementations
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(cudf::table_view const& left,
                        cudf::table_view const& right,
                        cudf::device_span<size_type const> left_indices,
                        cudf::device_span<size_type const> right_indices,
                        transform_udf const& predicate,
                        cudf::join_kind join_kind,
                        std::span<transform_input const> extra_inputs,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::filter_join_indices_jit(
    left, right, left_indices, right_indices, predicate, join_kind, extra_inputs, stream, mr);
}

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
filter_join_indices_jit(cudf::table_view const& left,
                        cudf::table_view const& right,
                        cudf::device_span<size_type const> left_indices,
                        cudf::device_span<size_type const> right_indices,
                        cudf::ast::expression const& predicate,
                        cudf::join_kind join_kind,
                        cudf::lto_fragments fragments,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::filter_join_indices_jit(
    left, right, left_indices, right_indices, predicate, join_kind, fragments, stream, mr);
}

}  // namespace cudf
