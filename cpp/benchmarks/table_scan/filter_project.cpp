/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "codecs/encodings/stream.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/table_scan.hpp>
#include <cudf/utilities/error.hpp>

#include <cudf_benchmark_fragments.hpp>
#include <nvbench/nvbench.cuh>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

enum column_index : int32_t {
  shipdate      = 0,
  quantity      = 1,
  discount      = 2,
  shipmode      = 3,
  extendedprice = 4,
  tax           = 5,
  num_columns   = 6
};

struct lineitem_generator {
  int64_t selectivity_bp;
  uint32_t random = 0x12345678u;

  uint32_t next()
  {
    random ^= random << 13;
    random ^= random >> 17;
    random ^= random << 5;
    return random;
  }

  std::array<int32_t, num_columns> operator()()
  {
    auto selected = next() % 10000 < selectivity_bp;
    std::array<int32_t, num_columns> values;
    values[shipdate]      = 8766 + next() % 365;
    values[quantity]      = 1 + next() % 23;
    values[discount]      = 5 + next() % 3;
    values[shipmode]      = 1 + next() % 2;
    values[extendedprice] = 90'000 + next() % 9'910'001;
    values[tax]           = next() % 9;
    if (!selected) {
      // Distribute rejected rows across the predicate clauses.
      switch (next() % 4) {
        case 0: {
          auto date        = 8035 + next() % 2192;
          values[shipdate] = date < 8766 ? date : date + 365;
        } break;
        case 1: values[quantity] = 24 + next() % 27; break;
        case 2: {
          auto value       = next() % 8;
          values[discount] = value < 5 ? value : value + 3;
        } break;
        case 3: {
          auto value       = next() % 5;
          values[shipmode] = value == 0 ? 0 : value + 2;
        } break;
      }
    }
    return values;
  }
};

template <typename T>
cuda::device_buffer<T> upload(std::vector<T> const& values,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  cuda::device_buffer<T> device{stream, mr.get_temporary_mr(), values.size(), cuda::no_init};
  cudf::detail::cuda_memcpy<T>(device, cudf::host_span<T const>{values}, stream);
  return device;
}

void filter_project(nvbench::state& state)
{
  auto rows           = state.get_int64("rows");
  auto encoding       = state.get_string("encoding");
  auto nullable       = state.get_int64("nullable") != 0;
  auto selectivity_bp = state.get_int64("selectivity_bp");
  auto stream         = cudf::get_default_stream();
  cudf::memory_resources mr{cudf::get_current_device_resource_ref()};
  state.set_cuda_stream(nvbench::make_cuda_stream_view(stream.get()));

  cudf::lto_fragment fragment{cudf::lto_binary_type::FATBIN,
                              cudf_benchmark_fragments::get(cudf_benchmark_fragments::table_scan)};
  // The predicate supplies the shared fragment for both UDFs and the validity decoder.
  cudf::transform_udf predicate{
    "filter_project_predicate", std::span{&fragment, 1}, cudf::null_aware::NO};
  cudf::transform_udf project{nullable ? "filter_project_nullable" : "filter_project_projection",
                              {},
                              nullable ? cudf::null_aware::YES : cudf::null_aware::NO};
  auto standard = cudf::make_for_bitpack_decoder<int32_t>();
  auto decoder  = encoding == "for_scalar"
                    ? cudf::decoder{standard.fragments(), standard.decode(), {{1, 1, 0}}}
                    : standard;
  cudf::decoder validity{{}, "filter_project_validity", {{1, 1, 0}}};

  std::array<cudf::for_bitpack_params<int32_t>, num_columns> const params{
    {{8035, 12}, {1, 6}, {0, 4}, {0, 3}, {90'000, 24}, {0, 4}}};
  constexpr int64_t host_batch_rows = 1 << 20;
  auto batch_rows                   = std::min(rows, host_batch_rows);
  std::array<std::vector<int32_t>, num_columns> host;
  std::vector<cuda::device_buffer<int32_t>> native;
  std::vector<cuda::device_buffer<std::byte>> encoded;
  std::vector<cuda::device_buffer<cudf::for_bitpack_stream<int32_t>>> streams;
  std::vector<cudf::encoded_column_view> inputs;
  for (auto& column : host) {
    column.resize(batch_rows);
    native.emplace_back(stream, mr.get_temporary_mr(), rows, cuda::no_init);
  }
  lineitem_generator generate{selectivity_bp};
  for (int64_t first = 0; first < rows; first += batch_rows) {
    auto count = std::min(batch_rows, rows - first);
    for (int64_t row = 0; row < count; ++row) {
      auto values = generate();
      for (int32_t column = 0; column < num_columns; ++column) {
        host[column][row] = values[column];
      }
    }
    for (int32_t column = 0; column < num_columns; ++column) {
      cudf::detail::cuda_memcpy<int32_t>(
        cudf::device_span<int32_t>{native[column].data() + first, static_cast<size_t>(count)},
        cudf::host_span<int32_t const>{host[column].data(), static_cast<size_t>(count)},
        stream);
    }
  }
  for (int32_t column = 0; column < num_columns; ++column) {
    auto input = cudf::encoded_column_view::from_column_view(
      cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                        static_cast<cudf::size_type>(rows),
                        native[column].data(),
                        nullptr,
                        0},
      rows,
      true);
    if (encoding == "native") {
      inputs.push_back(input);
    } else {
      size_t bytes;
      cudf::encode(input, params[column], nullptr, &bytes, stream, mr);
      encoded.emplace_back(stream, mr.get_temporary_mr(), bytes, cuda::no_init);
      cudf::encode(input, params[column], encoded.back().data(), &bytes, stream, mr);
      streams.push_back(upload(
        std::vector<cudf::for_bitpack_stream<int32_t>>{
          {reinterpret_cast<uint32_t const*>(encoded.back().data()), params[column], rows}},
        stream,
        mr));
      inputs.push_back(cudf::encoded_column_view::make_encoded<int32_t>(
        rows, streams.back().data(), decoder, nullptr, validity, 0, 0));
    }
  }
  if (encoding != "native") { native.clear(); }
  std::array<int32_t, 4> predicate_columns{shipdate, quantity, discount, shipmode};
  std::array output_types{cudf::encoded_type{cudf::encoded_value_type::INT64}};
  cudf::encoded_table_view table{inputs};
  auto execute = [&] {
    return cudf::filter_project(
      table, predicate, project, output_types, predicate_columns, std::nullopt, stream, mr);
  };
  auto result   = execute();
  auto selected = result.num_passed;
  auto output   = result.output->view().column(0);
  std::vector<int64_t> actual(std::min(selected, host_batch_rows));
  std::vector<cudf::bitmask_type> mask(nullable ? cudf::codec::detail::num_mask_words(actual.size())
                                                : 0);
  constexpr auto mask_bits = std::numeric_limits<cudf::bitmask_type>::digits;
  int64_t actual_first     = 0;
  int64_t actual_count     = 0;
  int64_t passed           = 0;
  int64_t nulls            = 0;
  lineitem_generator expected{selectivity_bp};
  for (int64_t row = 0; row < rows; ++row) {
    auto values       = expected();
    auto selected_row = values[shipdate] >= 8766 && values[shipdate] < 9131 &&
                        values[quantity] >= 1 && values[quantity] < 24 && values[discount] >= 5 &&
                        values[discount] <= 7 && (values[shipmode] == 1 || values[shipmode] == 2);
    if (!selected_row) { continue; }
    CUDF_EXPECTS(passed < selected, "Filter selected count mismatch");
    if (passed == actual_first + actual_count) {
      actual_first = passed;
      actual_count = std::min(host_batch_rows, selected - passed);
      cudf::detail::cuda_memcpy<int64_t>(
        cudf::host_span<int64_t>{actual.data(), static_cast<size_t>(actual_count)},
        cudf::device_span<int64_t const>{output.data<int64_t>() + actual_first,
                                         static_cast<size_t>(actual_count)},
        stream);
      if (nullable) {
        auto words = static_cast<size_t>(cudf::codec::detail::num_mask_words(actual_count));
        cudf::detail::cuda_memcpy<cudf::bitmask_type>(
          cudf::host_span<cudf::bitmask_type>{mask.data(), words},
          cudf::device_span<cudf::bitmask_type const>{output.null_mask() + actual_first / mask_bits,
                                                      words},
          stream);
      }
    }
    auto index  = passed - actual_first;
    bool valid  = !nullable || (values[extendedprice] & 7) != 0;
    auto charge = int64_t{values[extendedprice]} * (100 - values[discount]) * (100 + values[tax]);
    CUDF_EXPECTS(actual[index] == (valid ? charge : 0), "Filter projection value/order mismatch");
    if (nullable) {
      CUDF_EXPECTS(bool((mask[index / mask_bits] >> (index % mask_bits)) & 1) == valid,
                   "Filter projection validity mismatch");
    }
    nulls += !valid;
    ++passed;
  }
  CUDF_EXPECTS(passed == selected && nulls == output.null_count(),
               "Filter output metadata mismatch");

  state.add_element_count(rows, "input_rows");
  auto logical_bytes = num_columns * rows * sizeof(int32_t);
  state.add_buffer_size(logical_bytes, "logical_input_size", "Logical input");
  state.add_summary("selected_rows").set_int64("value", selected);
  result.output.reset();
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch&) { auto output = execute(); });
  auto seconds     = state.get_summary("nv/cold/time/cpu/median").get_float64("value");
  auto& throughput = state.add_summary("logical_input_gbps");
  throughput.set_string("name", "Logical GB/s");
  throughput.set_string("description",
                        "Decoded input bytes per median public-API wall time, in decimal GB/s");
  throughput.set_float64("value", logical_bytes / seconds / 1e9);
}

}  // namespace

NVBENCH_BENCH(filter_project)
  .add_int64_axis("rows", {200'000'000, 500'000'000, 1'000'000'000})
  .add_string_axis("encoding", {"native", "for_scalar", "for_tiled"})
  .add_int64_axis("nullable", {0, 1})
  .add_int64_axis("selectivity_bp", {0, 1, 10, 100, 1000, 5000, 10000});
