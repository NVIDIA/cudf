/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "delta_bitpack.cuh"
#include "for_bitpack.cuh"
#include "for_bitpack_16b.cuh"
#include "jit/for_each_tile_dim.hpp"
#include "linear.cuh"
#include "stream.hpp"

#include <cudf/codecs/integer.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/table_scan.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/buffer>

#include <cudf_codecs_fragments.hpp>

#include <format>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cudf {
namespace {

template <template <typename, int> typename CodecTemplate,
          integer T,
          bool IsDecode,
          typename Map = std::identity>
std::vector<codec_tiling> tilings_of(Map map_elements = {})
{
  std::vector<codec_tiling> result;
#define APPEND_CONFIGURATION(TILE_DIM)                                                          \
  {                                                                                             \
    using Codec = CodecTemplate<T, TILE_DIM>;                                                   \
    if constexpr (IsDecode ? (Codec::scalar_decodable || Codec::tile_decodable)                 \
                           : (Codec::scalar_encodable || Codec::tile_encodable)) {              \
      result.push_back(                                                                         \
        codec_tiling{map_elements(Codec::elements_per_tile),                             \
                            Codec::tile_dim,                                                    \
                            IsDecode ? Codec::decode_shmem_bytes : Codec::encode_shmem_bytes}); \
    }                                                                                           \
  }
  CUDF_FOR_EACH_TILE_DIM(APPEND_CONFIGURATION)
#undef APPEND_CONFIGURATION
  return result;
}

lto_fragments get_fragment()
{
  static lto_fragment const fragments[]{
    {lto_binary_type::FATBIN, cudf_codecs_fragments::get(cudf_codecs_fragments::encodings)}};
  return fragments;
}

template <integer T>
std::string mangled(std::string_view stem)
{
  return std::format("{}_{}{}", stem, std::is_signed_v<T> ? "int" : "uint", sizeof(T) * 8);
}

size_t packed_size(int64_t rows, int32_t width)
{
  CUDF_EXPECTS(rows >= 0, "Integer encoding row count must be nonnegative", std::invalid_argument);
  auto bits  = static_cast<unsigned __int128>(rows) * width;
  auto words = (bits + 31) / 32;
  CUDF_EXPECTS(words <= (std::numeric_limits<size_t>::max() - codecs::bitstream::guard_bytes) / 4,
               "Integer payload exceeds the address range",
               std::overflow_error);
  return static_cast<size_t>(words) * 4 + codecs::bitstream::guard_bytes;
}

encoded_value_type get_integer_representation(encoded_type type)
{
  switch (type.value_type()) {
    case encoded_value_type::INT8: {
      return encoded_value_type::INT8;
    }
    case encoded_value_type::INT16: {
      return encoded_value_type::INT16;
    }
    case encoded_value_type::INT32:
    case encoded_value_type::DECIMAL32:
    case encoded_value_type::TIMESTAMP_DAYS:
    case encoded_value_type::DURATION_DAYS: {
      return encoded_value_type::INT32;
    }
    case encoded_value_type::INT64:
    case encoded_value_type::DECIMAL64:
    case encoded_value_type::TIMESTAMP_SECONDS:
    case encoded_value_type::TIMESTAMP_MILLISECONDS:
    case encoded_value_type::TIMESTAMP_MICROSECONDS:
    case encoded_value_type::TIMESTAMP_NANOSECONDS:
    case encoded_value_type::DURATION_SECONDS:
    case encoded_value_type::DURATION_MILLISECONDS:
    case encoded_value_type::DURATION_MICROSECONDS:
    case encoded_value_type::DURATION_NANOSECONDS: {
      return encoded_value_type::INT64;
    }
    case encoded_value_type::UINT8: {
      return encoded_value_type::UINT8;
    }
    case encoded_value_type::UINT16: {
      return encoded_value_type::UINT16;
    }
    case encoded_value_type::UINT32: {
      return encoded_value_type::UINT32;
    }
    case encoded_value_type::UINT64: {
      return encoded_value_type::UINT64;
    }
    case encoded_value_type::INT128:
    case encoded_value_type::UINT128:
    case encoded_value_type::FLOAT32:
    case encoded_value_type::FLOAT64:
    case encoded_value_type::BOOL8:
    case encoded_value_type::DECIMAL128:
    case encoded_value_type::STRING_VIEW:
    case encoded_value_type::USER_DATA:
    case encoded_value_type::_NESTED_MASK:
    case encoded_value_type::LIST: {
      break;
    }
  }
  CUDF_FAIL("Integer encoder must match the input representation", std::invalid_argument);
}

void validate_integer_representation(encoded_type type, encoded_type expected)
{
  CUDF_EXPECTS(get_integer_representation(type) == expected.value_type(),
               "Integer encoder must match the input representation",
               std::invalid_argument);
}

template <integer T, typename Params, typename Stream, typename MakeEncoder>
void encode_impl(encoded_column_view const& input,
                 Params const& params,
                 void* dest,
                 size_t* size,
                 size_t output_size_bytes,
                 MakeEncoder&& make_encoder,
                 cuda::stream_ref stream,
                 memory_resources mr)
{
  validate_integer_representation(input.type(), encoded_type{encoded_type_to_id<T>()});
  CUDF_EXPECTS(size != nullptr, "Encoded size pointer must not be null", std::invalid_argument);
  if (dest == nullptr) {
    *size = output_size_bytes;
    return;
  }

  auto capacity = *size;
  *size         = output_size_bytes;

  CUDF_EXPECTS(capacity >= output_size_bytes,
               "Encoded destination capacity is too small",
               std::invalid_argument);

  if constexpr (std::is_same_v<Params, delta_bitpack_params<T>>) {
    CUDF_EXPECTS(input.is_empty() || params.checkpoints != nullptr,
                 "Delta encoding requires checkpoint storage",
                 std::invalid_argument);
  }

  if (input.is_empty()) { return; }

  Stream const host{static_cast<uint32_t const*>(dest), params, input.size()};
  cuda::device_buffer<Stream> d_stream{stream, mr.get_temporary_mr(), 1, cuda::no_init};

  detail::cuda_memcpy_async<Stream>(d_stream, host_span<Stream const>{&host, 1}, stream);
  encode(input, make_encoder(), d_stream.data(), stream, mr.as_temporary());
}

}  // namespace

template <integer T>
decoder make_delta_bitpack_decoder()
{
  return decoder{get_fragment(),
                 mangled<T>("__cudf_delta_bitpack_decode"),
                 tilings_of<codecs::delta_bitpack, T, true>()};
}

template <integer T>
encoder make_delta_bitpack_encoder()
{
  return encoder{get_fragment(),
                 mangled<T>("__cudf_delta_bitpack_encode"),
                 tilings_of<codecs::delta_bitpack, T, false>(),
                 1};
}

template <integer T>
decoder make_for_bitpack_decoder()
{
  return decoder{get_fragment(),
                 mangled<T>("__cudf_for_bitpack_decode"),
                 tilings_of<codecs::for_bitpack, T, true>()};
}

template <integer T>
encoder make_for_bitpack_encoder()
{
  return encoder{get_fragment(),
                 mangled<T>("__cudf_for_bitpack_encode"),
                 tilings_of<codecs::for_bitpack, T, false>(),
                 0};
}

template <integer T>
decoder make_for_bitpack_16b_decoder()
{
  return decoder{get_fragment(),
                 mangled<T>("__cudf_for_bitpack_16b_decode"),
                 tilings_of<codecs::for_bitpack_16b, T, true>()};
}

template <integer T>
encoder make_for_bitpack_16b_encoder(int32_t values_per_group)
{
  CUDF_EXPECTS(values_per_group > 0,
               "Fixed 16-byte FOR values per group must be positive",
               std::invalid_argument);
  CUDF_EXPECTS(values_per_group <= for_bitpack_16b_params<T>::group_bits,
               "Fixed 16-byte FOR values per group must not exceed the group bit count",
               std::invalid_argument);

  auto cfgs =
    tilings_of<codecs::for_bitpack_16b, T, false>([values_per_group](int64_t elements) {
      CUDF_EXPECTS(elements >= values_per_group,
                   "Fixed 16-byte FOR tile rows must cover at least one group",
                   std::invalid_argument);
      return (elements / values_per_group) * values_per_group;
    });
  return encoder{get_fragment(), mangled<T>("__cudf_for_bitpack_16b_encode"), std::move(cfgs), 0};
}

template <integer T>
decoder make_linear_decoder()
{
  return decoder{get_fragment(),
                 mangled<T>("__cudf_linear_decode"),
                 tilings_of<codecs::linear, T, true>()};
}

template <integer T>
encoder make_linear_encoder()
{
  return encoder{get_fragment(),
                 mangled<T>("__cudf_linear_encode"),
                 tilings_of<codecs::linear, T, false>(),
                 0};
}

template <integer T>
void encode(encoded_column_view const& input,
            delta_bitpack_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream,
            memory_resources mr)
{
  auto rows = input.size();

  CUDF_EXPECTS(params.bit_width >= 0 && params.bit_width <= static_cast<int32_t>(sizeof(T) * 8),
               "Integer encoding width exceeds its representation",
               std::invalid_argument);
  CUDF_EXPECTS(rows >= 0, "Delta row count must be nonnegative", std::invalid_argument);
  CUDF_EXPECTS(params.checkpoint_rows > 0,
               "Delta checkpoint interval must be positive",
               std::invalid_argument);

  auto output_size_bytes = packed_size(rows == 0 ? 0 : rows - 1, params.bit_width);
  encode_impl<T, delta_bitpack_params<T>, delta_bitpack_stream<T>>(
    input,
    params,
    dest,
    size,
    output_size_bytes,
    [&] {
      return make_delta_bitpack_encoder<T>();
    },
    stream,
    mr);
}

template <integer T>
void encode(encoded_column_view const& input,
            for_bitpack_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream,
            memory_resources mr)
{
  auto rows = input.size();
  CUDF_EXPECTS(params.bit_width >= 0 && params.bit_width <= static_cast<int32_t>(sizeof(T) * 8),
               "Integer encoding width exceeds its representation",
               std::invalid_argument);

  auto output_size_bytes = packed_size(rows, params.bit_width);

  encode_impl<T, for_bitpack_params<T>, for_bitpack_stream<T>>(
    input,
    params,
    dest,
    size,
    output_size_bytes,
    [&] {
      return make_for_bitpack_encoder<T>();
    },
    stream,
    mr);
}

template <integer T>
void encode(encoded_column_view const& input,
            for_bitpack_16b_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream,
            memory_resources mr)
{
  auto rows = input.size();
  CUDF_EXPECTS(params.minimum_bit_width >= 0 &&
                 params.minimum_bit_width <= static_cast<int32_t>(sizeof(T) * 8),
               "Integer encoding width exceeds its representation",
               std::invalid_argument);
  CUDF_EXPECTS(params.difference_bit_width >= 0 &&
                 params.difference_bit_width <= static_cast<int32_t>(sizeof(T) * 8),
               "Integer encoding width exceeds its representation",
               std::invalid_argument);
  auto group = params.values_per_group;

  CUDF_EXPECTS(rows >= 0, "Fixed 16-byte FOR row count must be nonnegative", std::invalid_argument);
  CUDF_EXPECTS(
    group > 0, "Fixed 16-byte FOR values per group must be positive", std::invalid_argument);
  CUDF_EXPECTS(group <= for_bitpack_16b_params<T>::group_bits,
               "Fixed 16-byte FOR values per group must not exceed the group bit count",
               std::invalid_argument);
  CUDF_EXPECTS(params.minimum_bit_width + group * params.difference_bit_width <=
                 for_bitpack_16b_params<T>::group_bits,
               "Fixed 16-byte FOR minimum and differences must fit within 128 bits",
               std::invalid_argument);

  auto groups = detail::div_rounding_up_safe<int64_t>(rows, group);
  CUDF_EXPECTS(static_cast<uint64_t>(groups) <= std::numeric_limits<size_t>::max() / 16,
               "Grouped integer payload exceeds the address range",
               std::overflow_error);

  auto output_size_bytes = static_cast<size_t>(groups) * 16;
  encode_impl<T, for_bitpack_16b_params<T>, for_bitpack_16b_stream<T>>(
    input,
    params,
    dest,
    size,
    output_size_bytes,
    [&] { return make_for_bitpack_16b_encoder<T>(params.values_per_group); },
    stream,
    mr);
}

template <integer T>
void encode(encoded_column_view const& input,
            linear_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream,
            memory_resources mr)
{
  auto rows = input.size();
  CUDF_EXPECTS(params.bit_width >= 0 && params.bit_width <= static_cast<int32_t>(sizeof(T) * 8),
               "Integer encoding width exceeds its representation",
               std::invalid_argument);

  auto output_size_bytes = packed_size(rows, params.bit_width);
  encode_impl<T, linear_params<T>, linear_stream<T>>(
    input,
    params,
    dest,
    size,
    output_size_bytes,
    [&] { return make_linear_encoder<T>(); },
    stream,
    mr);
}

#define INSTANTIATE_CODEC(NAME, T, ...)                               \
  template CUDF_EXPORT decoder make_##NAME##_decoder<T>();            \
  template CUDF_EXPORT encoder make_##NAME##_encoder<T>(__VA_ARGS__); \
  template CUDF_EXPORT void encode<T>(encoded_column_view const&,     \
                                      NAME##_params<T> const&,        \
                                      void*,                          \
                                      size_t*,                        \
                                      cuda::stream_ref,               \
                                      memory_resources);

#define INSTANTIATE_CODECS(T)                    \
  INSTANTIATE_CODEC(delta_bitpack, T)            \
  INSTANTIATE_CODEC(for_bitpack, T)              \
  INSTANTIATE_CODEC(for_bitpack_16b, T, int32_t) \
  INSTANTIATE_CODEC(linear, T)

INSTANTIATE_CODECS(int8_t)
INSTANTIATE_CODECS(int16_t)
INSTANTIATE_CODECS(int32_t)
INSTANTIATE_CODECS(int64_t)
INSTANTIATE_CODECS(uint8_t)
INSTANTIATE_CODECS(uint16_t)
INSTANTIATE_CODECS(uint32_t)
INSTANTIATE_CODECS(uint64_t)

}  // namespace cudf
