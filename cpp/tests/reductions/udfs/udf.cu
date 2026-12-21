/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/errc.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/optional>

extern "C" {
using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::nullopt;
using cuda::std::optional;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cudf::errc;
using cudf::size_type;
using cudf::string_view;
using cudf::timestamp_ms;

__device__ errc sum_update(optional<int64_t>* sum,
                           optional<int64_t>* count,
                           optional<int32_t> value)
{
  if (value) {
    *sum   = sum->value_or(0) + *value;
    *count = count->value() + 1;
  }
  return errc::SUCCESS;
}

__device__ errc nonnegative_sum_update(optional<int64_t>* sum,
                                       optional<int64_t>* count,
                                       optional<int32_t> value)
{
  if (value && *value < 0) { return errc::ARITHMETIC_OVERFLOW; }
  return sum_update(sum, count, value);
}

__device__ errc boolean_filter(bool* selected, optional<bool> keep)
{
  *selected = keep.value_or(false);
  return errc::SUCCESS;
}

__device__ errc mask_filter(bool* selected, size_type row, void* user_data)
{
  auto* mask = static_cast<uint32_t const*>(user_data);
  *selected  = (mask[row / 32] & (uint32_t{1} << (row % 32))) != 0;
  return errc::SUCCESS;
}

__device__ errc raw_mask_filter(bool* selected, size_type row, void* user_data)
{
  return mask_filter(selected, row, user_data);
}

__device__ errc error_filter(bool* selected)
{
  *selected = false;
  return errc::ARITHMETIC_OVERFLOW;
}

__device__ errc error_init(optional<int64_t>* sum, optional<int64_t>* count)
{
  *sum   = nullopt;
  *count = 0;
  return errc::ARITHMETIC_OVERFLOW;
}

__device__ errc error_merge(optional<int64_t>*,
                            optional<int64_t>*,
                            optional<int64_t>,
                            optional<int64_t>)
{
  return errc::DIVISION_BY_ZERO;
}

__device__ errc error_finalize(
  optional<int64_t>*, optional<int64_t>*, optional<double>*, optional<int64_t>, optional<int64_t>)
{
  return errc::DIVISION_BY_ZERO;
}

__device__ errc discount_update(optional<int64_t>* sum,
                                optional<int64_t>* count,
                                optional<int32_t> amount,
                                optional<int32_t> discount,
                                optional<int32_t> rate)
{
  if (amount && discount && rate) {
    *sum   = sum->value_or(0) + (int64_t{*amount} - *discount) * *rate;
    *count = count->value() + 1;
  }
  return errc::SUCCESS;
}

__device__ errc user_data_update(optional<int64_t>* sum,
                                 optional<int64_t>* count,
                                 size_type row,
                                 optional<int32_t> value,
                                 void* user_data)
{
  auto* weights = static_cast<int64_t const*>(user_data);
  if (value) {
    *sum   = sum->value_or(0) + *value * weights[0] + weights[row + 1];
    *count = count->value() + 1;
  }
  return errc::SUCCESS;
}

__device__ errc sum_count_avg_finalize(
  optional<int64_t>*, optional<int64_t>*, optional<double>*, optional<int64_t>, optional<int64_t>);

__device__ errc fused_finalize(optional<int64_t>* out_sum,
                               optional<int64_t>* out_count,
                               optional<double>* out_average,
                               optional<bool>* out_qualifies,
                               optional<int64_t> sum,
                               optional<int64_t> count)
{
  *out_qualifies = nullopt;
  if (sum) { *out_qualifies = *sum >= 100; }
  return sum_count_avg_finalize(out_sum, out_count, out_average, sum, count);
}

__device__ errc string_length_update(optional<int64_t>* sum,
                                     optional<int64_t>* count,
                                     optional<string_view> value)
{
  if (value) {
    *sum   = sum->value_or(0) + value->size_bytes();
    *count = count->value() + 1;
  }
  return errc::SUCCESS;
}

// SELECT MAX(value), OCTET_LENGTH(MAX(value)) FROM input;
__device__ errc string_max_init(optional<string_view>* state)
{
  *state = nullopt;
  return errc::SUCCESS;
}

__device__ errc string_max_merge(optional<string_view>* state, optional<string_view> value)
{
  if (value && (!*state || **state < *value)) { *state = value; }
  return errc::SUCCESS;
}

__device__ errc string_max_update(optional<string_view>* state, optional<string_view> value)
{
  return string_max_merge(state, value);
}

__device__ errc string_max_finalize(optional<string_view>* output,
                                    optional<int32_t>* length,
                                    optional<string_view> state)
{
  *output = state;
  *length = nullopt;
  if (state) { *length = state->size_bytes(); }
  return errc::SUCCESS;
}

// Value-only callbacks implement COALESCE(MAX(value), '') and its byte length.
__device__ errc raw_string_max_init(string_view* state)
{
  *state = {};
  return errc::SUCCESS;
}

__device__ errc raw_string_max_merge(string_view* state, string_view value)
{
  if (*state < value) { *state = value; }
  return errc::SUCCESS;
}

__device__ errc raw_string_max_update(string_view* state, string_view value)
{
  return raw_string_max_merge(state, value);
}

__device__ errc raw_string_max_finalize(string_view* output, int32_t* length, string_view state)
{
  *output = state;
  *length = state.size_bytes();
  return errc::SUCCESS;
}

// Value-only callbacks implement COALESCE(SUM(value), 0), skipping null input rows.
__device__ errc plain_sum_init(int64_t* sum)
{
  *sum = 0;
  return errc::SUCCESS;
}

__device__ errc plain_sum_update(int64_t* sum, int32_t value)
{
  *sum += value;
  return errc::SUCCESS;
}

__device__ errc plain_sum_merge(int64_t* sum, int64_t other)
{
  *sum += other;
  return errc::SUCCESS;
}

__device__ errc plain_sum_finalize(int64_t* output, int64_t sum)
{
  *output = sum;
  return errc::SUCCESS;
}

__device__ errc sum_count_avg_init(optional<int64_t>* sum, optional<int64_t>* count)
{
  *sum   = nullopt;
  *count = 0;
  return errc::SUCCESS;
}

// SELECT SUM(price * quantity), COUNT(price * quantity), AVG(price * quantity)
// FROM sales WHERE active AND quantity > 0;
__device__ errc filtered_product_update(optional<int64_t>* sum,
                                        optional<int64_t>* count,
                                        optional<int32_t> price,
                                        optional<int32_t> quantity,
                                        optional<bool> active)
{
  if (!active.value_or(false) || !quantity || *quantity <= 0 || !price) { return errc::SUCCESS; }
  *sum   = sum->value_or(0) + int64_t{*price} * *quantity;
  *count = count->value() + 1;
  return errc::SUCCESS;
}

__device__ errc sum_count_avg_merge(optional<int64_t>* sum,
                                    optional<int64_t>* count,
                                    optional<int64_t> other_sum,
                                    optional<int64_t> other_count)
{
  if (other_sum) { *sum = sum->value_or(0) + *other_sum; }
  *count = count->value() + other_count.value();
  return errc::SUCCESS;
}

__device__ errc sum_count_avg_finalize(optional<int64_t>* out_sum,
                                       optional<int64_t>* out_count,
                                       optional<double>* out_average,
                                       optional<int64_t> sum,
                                       optional<int64_t> count)
{
  *out_sum     = sum;
  *out_count   = count;
  *out_average = nullopt;
  if (count.value() != 0) { *out_average = static_cast<double>(sum.value()) / count.value(); }
  return errc::SUCCESS;
}

__device__ errc empty_init() { return errc::SUCCESS; }

__device__ errc empty_update(int32_t) { return errc::SUCCESS; }

__device__ errc empty_update_no_input() { return errc::SUCCESS; }

__device__ errc empty_merge() { return errc::SUCCESS; }

__device__ errc empty_finalize() { return errc::SUCCESS; }

__device__ errc empty_finalize_error() { return errc::DIVISION_BY_ZERO; }

// Double state passed by value checks the physical uint64_t calling convention.
__device__ errc double_sum_init(double* sum)
{
  *sum = 0;
  return errc::SUCCESS;
}

__device__ errc double_sum_update(double* sum, double value)
{
  *sum += value;
  return errc::SUCCESS;
}

__device__ errc double_sum_merge(double* sum, double other)
{
  return double_sum_update(sum, other);
}

__device__ errc double_sum_finalize(double* output, double sum)
{
  *output = sum;
  return errc::SUCCESS;
}

__device__ errc timestamp_max_init(timestamp_ms* state)
{
  *state = timestamp_ms{cudf::duration_ms{cuda::std::numeric_limits<int64_t>::min()}};
  return errc::SUCCESS;
}

__device__ errc timestamp_max_merge(timestamp_ms* state, timestamp_ms value)
{
  if (*state < value) { *state = value; }
  return errc::SUCCESS;
}

__device__ errc timestamp_max_update(timestamp_ms* state, timestamp_ms value)
{
  return timestamp_max_merge(state, value);
}

__device__ errc timestamp_max_finalize(timestamp_ms* output, timestamp_ms state)
{
  *output = state;
  return errc::SUCCESS;
}

// Optional int64 states of 8, 24 and 48 fields cover each block size and the scratch reduction.
#define FIELDS8(F) F(0), F(1), F(2), F(3), F(4), F(5), F(6), F(7)
#define FIELDS24(F)                                                                             \
  FIELDS8(F), F(8), F(9), F(10), F(11), F(12), F(13), F(14), F(15), F(16), F(17), F(18), F(19), \
    F(20), F(21), F(22), F(23)
#define FIELDS48(F)                                                                                \
  FIELDS24(F), F(24), F(25), F(26), F(27), F(28), F(29), F(30), F(31), F(32), F(33), F(34), F(35), \
    F(36), F(37), F(38), F(39), F(40), F(41), F(42), F(43), F(44), F(45), F(46), F(47)

#define POINTER(i) optional<int64_t>* state##i
#define VALUE(i)   optional<int64_t> value##i
#define INIT(i)    *state##i = 0
#define UPDATE(i)  *state##i = state##i->value_or(0) + int64_t{i + 1} * value
#define MERGE(i)   *state##i = state##i->value_or(0) + value##i.value_or(0)
#define SUM(i)     result += value##i.value_or(0)

#define WIDE_UDFS(N)                                                              \
  __device__ errc wide##N##_init(FIELDS##N(POINTER))                              \
  {                                                                               \
    FIELDS##N(INIT);                                                              \
    return errc::SUCCESS;                                                         \
  }                                                                               \
  __device__ errc wide##N##_update(FIELDS##N(POINTER), optional<int32_t> input)   \
  {                                                                               \
    auto value = input.value_or(0);                                               \
    FIELDS##N(UPDATE);                                                            \
    return errc::SUCCESS;                                                         \
  }                                                                               \
  __device__ errc wide##N##_merge(FIELDS##N(POINTER), FIELDS##N(VALUE))           \
  {                                                                               \
    FIELDS##N(MERGE);                                                             \
    return errc::SUCCESS;                                                         \
  }                                                                               \
  __device__ errc wide##N##_finalize(optional<int64_t>* output, FIELDS##N(VALUE)) \
  {                                                                               \
    int64_t result = 0;                                                           \
    FIELDS##N(SUM);                                                               \
    *output = result;                                                             \
    return errc::SUCCESS;                                                         \
  }

WIDE_UDFS(8)
WIDE_UDFS(24)
WIDE_UDFS(48)

#undef WIDE_UDFS
#undef SUM
#undef MERGE
#undef UPDATE
#undef INIT
#undef VALUE
#undef POINTER
#undef FIELDS48
#undef FIELDS24
#undef FIELDS8

__device__ errc tpch_q6_sales_segment_init(size_type,
                                           optional<int64_t>* sum,
                                           optional<int64_t>* count)
{
  return sum_count_avg_init(sum, count);
}

__device__ errc sum_segment_update(
  size_type, size_type, optional<int64_t>* sum, optional<int64_t>* count, optional<int32_t> value)
{
  return sum_update(sum, count, value);
}

__device__ errc tpch_q6_sales_segment_update(size_type,
                                             size_type,
                                             optional<int64_t>* sum,
                                             optional<int64_t>* count,
                                             optional<int32_t> price,
                                             optional<int32_t> quantity,
                                             optional<bool> active)
{
  return filtered_product_update(sum, count, price, quantity, active);
}

__device__ errc tpch_q6_sales_segment_merge(size_type,
                                            optional<int64_t>* sum,
                                            optional<int64_t>* count,
                                            optional<int64_t> other_sum,
                                            optional<int64_t> other_count)
{
  return sum_count_avg_merge(sum, count, other_sum, other_count);
}

__device__ errc tpch_q6_sales_segment_finalize(size_type,
                                               optional<int64_t>* out_sum,
                                               optional<int64_t>* out_count,
                                               optional<double>* out_average,
                                               optional<int64_t> sum,
                                               optional<int64_t> count)
{
  return sum_count_avg_finalize(out_sum, out_count, out_average, sum, count);
}

__device__ errc segment_mask_filter(size_type segment,
                                    size_type row,
                                    bool* selected,
                                    void* user_data)
{
  auto const error = mask_filter(selected, row, user_data);
  *selected        = *selected && segment != 1;
  return error;
}

__device__ errc checked_segment_mask_update(
  size_type, size_type, optional<int64_t>* sum, optional<int64_t>* count, optional<int32_t> value)
{
  return nonnegative_sum_update(sum, count, value);
}

__device__ errc checked_segment_update(size_type segment,
                                       size_type,
                                       optional<int64_t>* sum,
                                       optional<int64_t>* count,
                                       optional<int32_t> value)
{
  if (segment == 2 && value && *value < 0) { return errc::ARITHMETIC_OVERFLOW; }
  return sum_update(sum, count, value);
}

__device__ errc string_max_segment_init(size_type, optional<string_view>* state)
{
  return string_max_init(state);
}

__device__ errc string_max_segment_update(size_type,
                                          size_type,
                                          optional<string_view>* state,
                                          optional<string_view> value)
{
  return string_max_update(state, value);
}

__device__ errc string_max_segment_merge(size_type,
                                         optional<string_view>* state,
                                         optional<string_view> value)
{
  return string_max_merge(state, value);
}

__device__ errc string_max_segment_finalize(size_type,
                                            optional<string_view>* output,
                                            optional<int32_t>* length,
                                            optional<string_view> state)
{
  return string_max_finalize(output, length, state);
}

}  // extern "C"
