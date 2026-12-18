/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../compression_common.hpp"
#include "io/comp/compression.hpp"
#include "io/comp/decompression.hpp"
#include "io/comp/gpuinflate.hpp"
#include "io/utilities/hostdevice_vector.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/large_memory.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/buffer>
#include <cuda/iterator>

#include <src/io/comp/nvcomp_adapter.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

using cudf::device_span;
using cudf::io::detail::codec_exec_result;
using cudf::io::detail::codec_status;
namespace nvcomp = cudf::io::detail::nvcomp;

enum class hw { CPU, GPU };

template <typename T>
concept has_gpu_impl = requires { &T::device_dispatch; };

template <typename T>
concept has_cpu_impl = requires { &T::host_dispatch; };

/**
 * @brief Base test fixture for decompression
 *
 * Calls into Decompressor fixture to dispatch actual decompression work,
 * whose interface and setup is different for each codec.
 */
template <typename Decompressor>
struct DecompressTest
  : public cudf::test::BaseFixture,
    public testing::WithParamInterface<std::tuple<hw, cudf::io::compression_type>> {
  [[nodiscard]] std::vector<uint8_t> vector_from_string(std::string const str) const
  {
    return {reinterpret_cast<uint8_t const*>(str.c_str()),
            reinterpret_cast<uint8_t const*>(str.c_str()) + strlen(str.c_str())};
  }

  std::vector<uint8_t> Decompress(std::tuple<hw, cudf::io::compression_type> type,
                                  cudf::host_span<uint8_t const> compressed,
                                  size_t uncompressed_size)
  {
    auto hw_type   = std::get<0>(GetParam());
    auto comp_type = std::get<1>(GetParam());
    if (hw_type == hw::GPU) {
      if constexpr (has_gpu_impl<Decompressor>) {
        return DeviceDecompress(compressed, uncompressed_size);
      } else {
        CUDF_FAIL("Device decompression has not been implemented");
      }
    } else {
      if constexpr (has_cpu_impl<Decompressor>) {
        return HostDecompress(comp_type, compressed, uncompressed_size);
      } else {
        CUDF_FAIL("Host decompression has not been implemented");
      }
    }
  }

  std::vector<uint8_t> DeviceDecompress(cudf::host_span<uint8_t const> compressed,
                                        size_t uncompressed_size)
  {
    auto stream = cudf::get_default_stream();
    std::vector<uint8_t> decompressed(uncompressed_size);
    cuda::device_buffer<std::uint8_t> src(stream, cudf::get_current_device_resource_ref());
    if (not compressed.empty()) {
      src = cuda::device_buffer<std::uint8_t>{stream,
                                              cudf::get_current_device_resource_ref(),
                                              compressed.data(),
                                              compressed.data() + compressed.size()};
    }
    cuda::device_buffer<uint8_t> dst{stream,
                                     cudf::get_current_device_resource_ref(),
                                     decompressed.data(),
                                     decompressed.data() + decompressed.size()};

    cudf::detail::hostdevice_vector<device_span<uint8_t const>> inf_in(
      1, stream, cudf::get_current_device_resource_ref());
    inf_in[0] = {src.data(), src.size()};
    inf_in.host_to_device_async(stream);

    cudf::detail::hostdevice_vector<device_span<uint8_t>> inf_out(
      1, stream, cudf::get_current_device_resource_ref());
    inf_out[0] = dst;
    inf_out.host_to_device_async(stream);

    cudf::detail::hostdevice_vector<codec_exec_result> inf_stat(
      1, stream, cudf::get_current_device_resource_ref());
    inf_stat[0] = {};
    inf_stat.host_to_device_async(stream);

    static_cast<Decompressor*>(this)->device_dispatch(inf_in, inf_out, inf_stat);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      decompressed.data(), dst.data(), dst.size(), cudaMemcpyDefault, stream.get()));
    inf_stat.device_to_host(stream);
    CUDF_EXPECTS(inf_stat[0].status == codec_status::SUCCESS, "Failure in device decompression");
    decompressed.resize(inf_stat[0].bytes_written);

    return decompressed;
  }

  std::vector<uint8_t> HostDecompress(cudf::io::compression_type comp_type,
                                      cudf::host_span<uint8_t const> compressed,
                                      size_t uncompressed_size)
  {
    return static_cast<Decompressor*>(this)->host_dispatch(
      comp_type, compressed, uncompressed_size);
  }
};

struct HostCompressTest : public cudf::test::BaseFixture,
                          public ::testing::WithParamInterface<cudf::io::compression_type> {
  HostCompressTest()
  {
    setenv("LIBCUDF_HOST_COMPRESSION", "ON", 1);
    setenv("LIBCUDF_NVCOMP_POLICY", "ALWAYS", 1);
  }
  ~HostCompressTest() override
  {
    unsetenv("LIBCUDF_HOST_COMPRESSION");
    unsetenv("LIBCUDF_NVCOMP_POLICY");
  }
};

struct HostDecompressTest : public cudf::test::BaseFixture,
                            public ::testing::WithParamInterface<cudf::io::compression_type> {
  HostDecompressTest()
  {
    setenv("LIBCUDF_HOST_DECOMPRESSION", "ON", 1);
    setenv("LIBCUDF_NVCOMP_POLICY", "ALWAYS", 1);
  }
  ~HostDecompressTest() override
  {
    unsetenv("LIBCUDF_HOST_DECOMPRESSION");
    unsetenv("LIBCUDF_NVCOMP_POLICY");
  }
};

/**
 * @brief Derived fixture for GZIP decompression
 */
struct GzipDecompressTest : public DecompressTest<GzipDecompressTest> {
  void device_dispatch(device_span<device_span<uint8_t const>> d_inf_in,
                       device_span<device_span<uint8_t>> d_inf_out,
                       device_span<codec_exec_result> d_inf_stat)
  {
    cudf::io::detail::gpuinflate(d_inf_in,
                                 d_inf_out,
                                 d_inf_stat,
                                 cudf::io::detail::gzip_header_included::YES,
                                 cudf::get_default_stream());
  }

  std::vector<uint8_t> host_dispatch(cudf::io::compression_type comp_type,
                                     cudf::host_span<uint8_t const> compressed,
                                     size_t uncompressed_size)
  {
    CUDF_EXPECTS(comp_type == cudf::io::compression_type::AUTO ||
                   comp_type == cudf::io::compression_type::GZIP,
                 "Invalid compression type");
    std::vector<uint8_t> output(uncompressed_size);
    output.resize(
      cudf::io::detail::decompress(cudf::io::compression_type::GZIP, compressed, output));
    return output;
  }
};

/**
 * @brief Derived fixture for GZIP decompression
 */
struct ZstdDecompressTest : public DecompressTest<ZstdDecompressTest> {
  std::vector<uint8_t> host_dispatch(cudf::io::compression_type comp_type,
                                     cudf::host_span<uint8_t const> compressed,
                                     size_t uncompressed_size)
  {
    CUDF_EXPECTS(uncompressed_size <= cudf::io::detail::get_uncompressed_size(
                                        cudf::io::compression_type::AUTO, compressed),
                 "Underestimating uncompressed size!");
    CUDF_EXPECTS(comp_type == cudf::io::compression_type::AUTO ||
                   comp_type == cudf::io::compression_type::ZSTD,
                 "Invalid compression type");
    return cudf::io::detail::decompress(comp_type, compressed);
  }
};

/**
 * @brief Derived fixture for Snappy decompression
 */
struct SnappyDecompressTest : public DecompressTest<SnappyDecompressTest> {
  void device_dispatch(device_span<device_span<uint8_t const>> d_inf_in,
                       device_span<device_span<uint8_t>> d_inf_out,
                       device_span<codec_exec_result> d_inf_stat)
  {
    cudf::io::detail::gpu_unsnap(d_inf_in, d_inf_out, d_inf_stat, cudf::get_default_stream());
  }

  std::vector<uint8_t> host_dispatch(cudf::io::compression_type comp_type,
                                     cudf::host_span<uint8_t const> compressed,
                                     size_t uncompressed_size)
  {
    CUDF_EXPECTS(uncompressed_size <= cudf::io::detail::get_uncompressed_size(
                                        cudf::io::compression_type::AUTO, compressed),
                 "Underestimating uncompressed size!");
    CUDF_EXPECTS(comp_type == cudf::io::compression_type::AUTO ||
                   comp_type == cudf::io::compression_type::SNAPPY,
                 "Invalid compression type");
    return cudf::io::detail::decompress(comp_type, compressed);
  }
};

/**
 * @brief Derived fixture for Brotli decompression
 */
struct BrotliDecompressTest : public DecompressTest<BrotliDecompressTest> {
  void device_dispatch(device_span<device_span<uint8_t const>> d_inf_in,
                       device_span<device_span<uint8_t>> d_inf_out,
                       device_span<codec_exec_result> d_inf_stat)
  {
    cuda::device_buffer<std::byte> d_scratch{cudf::get_default_stream(),
                                             cudf::get_current_device_resource_ref(),
                                             cudf::io::detail::get_gpu_debrotli_scratch_size(1),
                                             cuda::no_init};

    cudf::io::detail::gpu_debrotli(d_inf_in,
                                   d_inf_out,
                                   d_inf_stat,
                                   cudf::get_default_stream(),
                                   cudf::get_current_device_resource_ref());
  }
};

INSTANTIATE_TEST_CASE_P(GzipDecompressTest,
                        GzipDecompressTest,
                        ::testing::Combine(::testing::Values(hw::CPU, hw::GPU),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::GZIP)));

TEST_P(GzipDecompressTest, HelloWorld)
{
  std::string const uncompressed{"hello world"};
  // NOLINTBEGIN
  constexpr std::array<uint8_t, 31> compressed{
    0x1f, 0x8b, 0x8,  0x0,  0x9,  0x63, 0x99, 0x5c, 0x2,  0xff, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57,
    0x28, 0xcf, 0x2f, 0xca, 0x49, 0x1,  0x0,  0x85, 0x11, 0x4a, 0xd,  0xb,  0x0,  0x0,  0x0};
  // NOLINTEND

  std::vector<uint8_t> input = vector_from_string(uncompressed);
  auto output                = Decompress(
    GetParam(), cudf::host_span<uint8_t const>(compressed.data(), compressed.size()), input.size());
  EXPECT_EQ(output, input);
}

INSTANTIATE_TEST_CASE_P(SnappyDecompressTest,
                        SnappyDecompressTest,
                        ::testing::Combine(::testing::Values(hw::CPU, hw::GPU),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

TEST_P(SnappyDecompressTest, HelloWorld)
{
  std::string const uncompressed{"hello world"};
  // NOLINTBEGIN
  constexpr std::array<uint8_t, 13> compressed = {
    0xb, 0x28, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64};
  // NOLINTEND

  std::vector<uint8_t> input = vector_from_string(uncompressed);
  auto output                = Decompress(
    GetParam(), cudf::host_span<uint8_t const>(compressed.data(), compressed.size()), input.size());
  EXPECT_EQ(output, input);
}

TEST_P(SnappyDecompressTest, ShortLiteralAfterLongCopyAtStartup)
{
  std::string const uncompressed{"Aaaaaaaaaaaah!"};
  // NOLINTBEGIN
  constexpr std::array<uint8_t, 10> compressed = {
    14, 0x0, 'A', 0x0, 'a', (10 - 4) * 4 + 1, 1, 0x4, 'h', '!'};
  // NOLINTEND

  std::vector<uint8_t> input = vector_from_string(uncompressed);
  auto output                = Decompress(
    GetParam(), cudf::host_span<uint8_t const>(compressed.data(), compressed.size()), input.size());
  EXPECT_EQ(output, input);
}

TEST_P(SnappyDecompressTest, MalformedAllOffsetZeroCopies)
{
  // uncompressed_size = 100 (varint = 0x64).
  // Then 25 copies of {0x01, 0x00}: each is "1-byte-offset copy, len=4, offset=0".
  std::vector<uint8_t> compressed{0x64};
  std::for_each(cuda::counting_iterator(0), cuda::counting_iterator(25), [&](auto) {
    compressed.push_back(0x01);
    compressed.push_back(0x00);
  });

  EXPECT_THROW(Decompress(GetParam(), {compressed.data(), compressed.size()}, 100),
               cudf::logic_error);
}

TEST_P(SnappyDecompressTest, MalformedOffsetZeroAfterLiteral)
{
  // uncompressed_size = 100
  // 4-byte literal: tag = (4-1) << 2 = 0x0C, then 4 data bytes.
  // 24 copies of {0x01, 0x00} = (len=4, offset=0). 24*4 = 96 bytes -> total 100.
  std::vector<uint8_t> compressed{0x64, 0x0c, 'A', 'B', 'C', 'D'};
  std::for_each(cuda::counting_iterator(0), cuda::counting_iterator(24), [&](auto) {
    compressed.push_back(0x01);
    compressed.push_back(0x00);
  });

  EXPECT_THROW(Decompress(GetParam(), {compressed.data(), compressed.size()}, 100),
               cudf::logic_error);
}

INSTANTIATE_TEST_CASE_P(
  BrotliDecompressTest,
  BrotliDecompressTest,
  ::testing::Values(std::make_tuple(hw::GPU, cudf::io::compression_type::AUTO),
                    std::make_tuple(hw::GPU, cudf::io::compression_type::BROTLI)));

TEST_P(BrotliDecompressTest, HelloWorld)
{
  std::string const uncompressed{"hello world"};
  // NOLINTBEGIN
  constexpr std::array<uint8_t, 15> compressed = {
    0xb, 0x5, 0x80, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x3};
  // NOLINTEND

  std::vector<uint8_t> input = vector_from_string(uncompressed);
  auto output                = Decompress(
    GetParam(), cudf::host_span<uint8_t const>(compressed.data(), compressed.size()), input.size());
  EXPECT_EQ(output, input);
}

INSTANTIATE_TEST_CASE_P(
  ZstdDecompressTest,
  ZstdDecompressTest,
  ::testing::Values(std::make_tuple(hw::CPU, cudf::io::compression_type::AUTO),
                    std::make_tuple(hw::CPU, cudf::io::compression_type::ZSTD)));

TEST_P(ZstdDecompressTest, HelloWorld)
{
  std::string const uncompressed{"hello world"};
  std::vector<uint8_t> input = vector_from_string(uncompressed);
  auto compressed            = cudf::io::detail::compress(cudf::io::compression_type::ZSTD, input);
  auto output                = Decompress(
    GetParam(), cudf::host_span<uint8_t const>(compressed.data(), compressed.size()), input.size());
  EXPECT_EQ(output, input);
}

struct NvcompConfigTest : public cudf::test::BaseFixture {};

TEST_F(NvcompConfigTest, Compression)
{
  using nvcomp::compression_type;
  auto const& comp_disabled = nvcomp::is_compression_disabled;

  EXPECT_FALSE(comp_disabled(compression_type::DEFLATE, {true, true}));
  EXPECT_FALSE(comp_disabled(compression_type::DEFLATE, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(comp_disabled(compression_type::DEFLATE, {false, false}));

  EXPECT_FALSE(comp_disabled(compression_type::ZSTD, {true, true}));
  EXPECT_FALSE(comp_disabled(compression_type::ZSTD, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(comp_disabled(compression_type::ZSTD, {false, false}));

  EXPECT_FALSE(comp_disabled(compression_type::SNAPPY, {true, true}));
  EXPECT_FALSE(comp_disabled(compression_type::SNAPPY, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(comp_disabled(compression_type::SNAPPY, {false, false}));

  // GZIP compression is only available with nvCOMP 5.3 and later
  if (cudf::io::detail::is_device_compression_supported(cudf::io::compression_type::GZIP)) {
    EXPECT_FALSE(comp_disabled(compression_type::GZIP, {true, true}));
    EXPECT_FALSE(comp_disabled(compression_type::GZIP, {false, true}));
    // stable integrations enabled required
    EXPECT_TRUE(comp_disabled(compression_type::GZIP, {false, false}));
  } else {
    EXPECT_TRUE(comp_disabled(compression_type::GZIP, {true, true}));
  }
}

TEST_F(NvcompConfigTest, Decompression)
{
  using nvcomp::compression_type;
  auto const& decomp_disabled = nvcomp::is_decompression_disabled;

  EXPECT_FALSE(decomp_disabled(compression_type::DEFLATE, {true, true}));
  EXPECT_FALSE(decomp_disabled(compression_type::DEFLATE, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(decomp_disabled(compression_type::DEFLATE, {false, false}));

  EXPECT_FALSE(decomp_disabled(compression_type::ZSTD, {true, true}));
  EXPECT_FALSE(decomp_disabled(compression_type::ZSTD, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(decomp_disabled(compression_type::ZSTD, {false, false}));

  EXPECT_FALSE(decomp_disabled(compression_type::SNAPPY, {true, true}));
  EXPECT_FALSE(decomp_disabled(compression_type::SNAPPY, {false, true}));
  // stable integrations enabled required
  EXPECT_TRUE(decomp_disabled(compression_type::SNAPPY, {false, false}));
}

struct DecompressionScratchSizesTest : public cudf::test::BaseFixture {};

TEST_F(DecompressionScratchSizesTest, MatchesPerElement)
{
  using cudf::io::compression_type;
  using cudf::io::detail::decompression_info;
  auto const stream = cudf::get_default_stream();

  // Mixed and repeated codecs with different dimensions, plus elements with no pages
  std::vector<decompression_info> const infos{
    {compression_type::SNAPPY, 10, 1 << 16, 10 << 16},
    {compression_type::NONE, 5, 1 << 10, 5 << 10},
    {compression_type::ZSTD, 3, 1 << 20, 3 << 20},
    {compression_type::SNAPPY, 0, 0, 0},
    {compression_type::GZIP, 7, 1 << 12, 7 << 12},
    {compression_type::BROTLI, 4, 1 << 14, 4 << 14},
    {compression_type::SNAPPY, 1000, 1 << 20, 1000ul << 20},
    {compression_type::ZLIB, 2, 1 << 8, 2 << 8},
    {compression_type::BROTLI, 0, 0, 0},
    {compression_type::BROTLI, 100, 1 << 10, 100 << 10},
    {compression_type::ZSTD, 50, 1 << 16, 50 << 16},
  };

  auto const check = [&] {
    std::vector<size_t> sizes(infos.size(), std::numeric_limits<size_t>::max());
    cudf::io::detail::get_decompression_scratch_sizes(infos, sizes, stream);
    for (size_t i = 0; i < infos.size(); ++i) {
      auto const expected = infos[i].num_pages == 0
                              ? 0
                              : cudf::io::detail::get_decompression_scratch_size(infos[i], stream);
      EXPECT_EQ(sizes[i], expected) << "element " << i;
    }
    // Elements without pages or compression never need scratch space
    for (size_t i = 0; i < infos.size(); ++i) {
      if (infos[i].num_pages == 0 or infos[i].type == compression_type::NONE) {
        EXPECT_EQ(sizes[i], 0) << "element " << i;
      }
    }
    return sizes;
  };

  {
    // Device decompression with nvCOMP enabled (independent of the inherited environment)
    tmp_env_var const host_decomp{host_decomp_env_var, "OFF"};
    tmp_env_var const nvcomp_policy{nvcomp_policy_env_var, "STABLE"};
    auto const sizes = check();
    // ZSTD is only decompressed on the device through nvCOMP, which needs scratch space
    if (not nvcomp::is_decompression_disabled(nvcomp::compression_type::ZSTD)) {
      for (size_t i = 0; i < infos.size(); ++i) {
        if (infos[i].type == compression_type::ZSTD and infos[i].num_pages > 0) {
          EXPECT_GT(sizes[i], 0) << "element " << i;
        }
      }
    }
  }
  for (auto const& [host, policy] : {std::pair{"ON", "STABLE"}, std::pair{"OFF", "OFF"}}) {
    // Host decompression forced on, or nvCOMP disabled: only the Brotli kernel needs scratch space
    tmp_env_var const host_decomp{host_decomp_env_var, host};
    tmp_env_var const nvcomp_policy{nvcomp_policy_env_var, policy};
    auto const sizes = check();
    for (size_t i = 0; i < infos.size(); ++i) {
      auto const expected = infos[i].type == compression_type::BROTLI and infos[i].num_pages > 0
                              ? cudf::io::detail::get_gpu_debrotli_scratch_size(infos[i].num_pages)
                              : 0;
      EXPECT_EQ(sizes[i], expected) << "element " << i;
    }
  }
}

TEST_F(DecompressionScratchSizesTest, EmptyAndMismatched)
{
  using cudf::io::detail::decompression_info;
  auto const stream = cudf::get_default_stream();

  std::vector<decompression_info> infos;
  std::vector<size_t> sizes;
  EXPECT_NO_THROW(cudf::io::detail::get_decompression_scratch_sizes(infos, sizes, stream));

  infos.push_back({cudf::io::compression_type::SNAPPY, 1, 1 << 10, 1 << 10});
  EXPECT_THROW(cudf::io::detail::get_decompression_scratch_sizes(infos, sizes, stream),
               cudf::logic_error);
}

std::vector<uint8_t> const& roundtrip_input()
{
  static auto const input = [] {
    std::vector<uint8_t> data;
    data.reserve(8 * (8 << 20));
    for (size_t size = 1; size < 8 << 20; size *= 2) {
      // Using number strings to generate data that is compressible, but not trivially so
      for (size_t i = size / 2; i < size; ++i) {
        auto const num_string = std::to_string(i);
        // Keep adding to the test data
        data.insert(data.end(), num_string.begin(), num_string.end());
      }
    }
    return data;
  }();
  return input;
}

std::vector<size_t> all_roundtrip_sizes()
{
  return {size_t{1},
          size_t{2},
          size_t{4},
          size_t{8},
          size_t{22},
          size_t{54},
          size_t{1 << 10},
          size_t{1 << 20},
          size_t{4 << 20}};
}

TEST_P(GzipDecompressTest, MultipleMembers)
{
  // Both decoders must continue into every member of a multi-member GZIP stream
  constexpr size_t member_size = 300'000;
  constexpr size_t max_dist    = 32'768;
  auto const gzip              = cudf::io::compression_type::GZIP;
  auto const& data             = roundtrip_input();
  auto compressed =
    cudf::io::detail::compress(gzip, cudf::host_span<uint8_t const>{data.data(), member_size});
  // A member with extra header data, a stored block of max_dist bytes, and a fixed Huffman block
  // with a match of length 3 that refers back the maximum distance
  compressed.insert(
    compressed.end(),
    {0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 2, 0, 'x', 'y', 0, 0, 0x80, 0xff, 0x7f});
  compressed.insert(compressed.end(), max_dist, 'A');
  compressed.insert(compressed.end(),
                    {3, 0xde, 0xff, 0x0f, 0, 0x7d, 0xa0, 0xdc, 0x41, 3, 0x80, 0, 0});
  auto const last = cudf::io::detail::compress(
    gzip, cudf::host_span<uint8_t const>{data.data() + member_size, member_size});
  compressed.insert(compressed.end(), last.begin(), last.end());

  std::vector<uint8_t> expected(data.begin(), data.begin() + member_size);
  expected.insert(expected.end(), max_dist + 3, 'A');
  expected.insert(expected.end(), data.begin() + member_size, data.begin() + 2 * member_size);
  EXPECT_EQ(Decompress(GetParam(), compressed, expected.size()), expected);
}

TEST_P(GzipDecompressTest, MultipleMembersInvalid)
{
  auto const gzip   = cudf::io::compression_type::GZIP;
  auto const prefix = cudf::io::detail::compress(gzip, vector_from_string("xyz"));
  auto const world  = cudf::io::detail::compress(gzip, vector_from_string("world"));
  struct invalid_case {
    std::vector<uint8_t> second_member;
    size_t output_size;
  };
  std::vector<invalid_case> const cases{
    // A member that starts with a match of length 3 at distance 3, into the previous member
    {{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 3, 0x22, 0, 0x67, 0xba, 0x8e, 0xeb, 3, 0, 0, 0}, 9},
    // The same match in a block that is not the last one, followed by an empty last block
    {{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 2, 0x22, 0xc0, 0, 0x67, 0xba, 0x8e, 0xeb, 3, 0, 0, 0},
     9},
    // The same match followed by a match that copies the bytes the first one could not write
    {{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 3, 0x22, 0x20, 2, 0, 0, 0, 0, 0, 6, 0, 0, 0}, 9},
    // A valid member that no longer fits once the output is full
    {world, 3}};
  for (auto const& [second_member, output_size] : cases) {
    auto compressed = prefix;
    compressed.insert(compressed.end(), second_member.begin(), second_member.end());
    EXPECT_THROW(Decompress(GetParam(), compressed, output_size), cudf::logic_error);
  }
}

// With a harness, the codec calls must allocate only from its temporary resource.
void roundtrip_test(cudf::io::compression_type compression,
                    std::vector<size_t> const& test_sizes,
                    cudf::test::memory_resource_test_harness* harness = nullptr)
{
  auto const stream    = cudf::get_default_stream();
  auto const mr        = cudf::get_current_device_resource_ref();
  auto const run_codec = [&](auto&& codec_call) {
    if (harness == nullptr) { return codec_call(mr); }
    auto const scope = harness->fail_on_current_device_resource_use();
    codec_call(harness->resources());
    harness->synchronize(stream);
  };
  auto const& expected = roundtrip_input();

  auto const max_input_size = cudf::io::detail::compress_max_allowed_chunk_size(compression)
                                .value_or(std::numeric_limits<size_t>::max());
  for (auto const test_size : test_sizes) {
    if (test_size > max_input_size) { continue; }

    auto const test_input = cudf::host_span<uint8_t const>{expected.data(), test_size};

    auto d_comp = cuda::device_buffer<uint8_t>(
      stream,
      mr,
      cudf::io::detail::max_compressed_size(compression, test_input.size()),
      cuda::no_init);
    // Tracks the valid compressed bytes since device_buffer cannot be shrunk yet
    // TODO: Remove this when https://github.com/NVIDIA/cccl/issues/12051 is resolved
    device_span<uint8_t const> compressed = d_comp;
    {
      auto const d_orig = cudf::detail::make_device_buffer_async(test_input, stream, mr);
      auto hd_srcs      = cudf::detail::hostdevice_vector<device_span<uint8_t const>>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_srcs[0] = d_orig;
      hd_srcs.host_to_device_async(stream);

      auto hd_dsts = cudf::detail::hostdevice_vector<device_span<uint8_t>>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_dsts[0] = d_comp;
      hd_dsts.host_to_device_async(stream);

      auto hd_stats = cudf::detail::hostdevice_vector<codec_exec_result>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_stats[0] = codec_exec_result{0, codec_status::FAILURE};
      hd_stats.host_to_device_async(stream);

      run_codec([&](cudf::memory_resources codec_mr) {
        cudf::io::detail::compress(compression, hd_srcs, hd_dsts, hd_stats, stream, codec_mr);
      });
      hd_stats.device_to_host(stream);
      ASSERT_EQ(hd_stats[0].status, codec_status::SUCCESS);
      // TODO: Resize the buffer once https://github.com/NVIDIA/cccl/issues/12051 is resolved.
      compressed = compressed.first(hd_stats[0].bytes_written);
    }

    auto d_got = cuda::device_buffer<uint8_t>(stream, mr, test_input.size(), cuda::no_init);
    {
      auto hd_srcs = cudf::detail::hostdevice_vector<device_span<uint8_t const>>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_srcs[0] = compressed;
      hd_srcs.host_to_device_async(stream);

      auto hd_dsts = cudf::detail::hostdevice_vector<device_span<uint8_t>>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_dsts[0] = d_got;
      hd_dsts.host_to_device_async(stream);

      auto hd_stats = cudf::detail::hostdevice_vector<codec_exec_result>(
        1, stream, cudf::get_current_device_resource_ref());
      hd_stats[0] = codec_exec_result{0, codec_status::FAILURE};
      hd_stats.host_to_device_async(stream);

      run_codec([&](cudf::memory_resources codec_mr) {
        cudf::io::detail::decompress(compression,
                                     hd_srcs,
                                     hd_dsts,
                                     hd_stats,
                                     test_input.size(),
                                     test_input.size(),
                                     stream,
                                     codec_mr);
      });
      hd_stats.device_to_host(stream);
      ASSERT_EQ(hd_stats[0].status, codec_status::SUCCESS);
    }

    auto const got = cudf::detail::make_std_vector(d_got, stream);

    EXPECT_TRUE(std::equal(test_input.begin(), test_input.end(), got.begin(), got.end()));
  }
}

TEST_P(HostCompressTest, HostCompression) { roundtrip_test(GetParam(), all_roundtrip_sizes()); }

INSTANTIATE_TEST_CASE_P(HostCompression,
                        HostCompressTest,
                        ::testing::Values(cudf::io::compression_type::GZIP,
                                          cudf::io::compression_type::SNAPPY,
                                          cudf::io::compression_type::ZSTD));

TEST_P(HostDecompressTest, HostDecompression) { roundtrip_test(GetParam(), all_roundtrip_sizes()); }

INSTANTIATE_TEST_CASE_P(HostDecompression,
                        HostDecompressTest,
                        ::testing::Values(cudf::io::compression_type::GZIP,
                                          cudf::io::compression_type::SNAPPY,
                                          cudf::io::compression_type::ZLIB,
                                          cudf::io::compression_type::ZSTD));

struct DeviceCodecMemoryResourceTest
  : public cudf::test::BaseFixture,
    public ::testing::WithParamInterface<cudf::io::compression_type> {
  tmp_env_var host_comp{host_comp_env_var, "OFF"};
  tmp_env_var host_decomp{host_decomp_env_var, "OFF"};
  tmp_env_var nvcomp_policy{nvcomp_policy_env_var, "ALWAYS"};
};

TEST_P(DeviceCodecMemoryResourceTest, TemporaryAllocations)
{
  if (not cudf::io::detail::is_device_compression_supported(GetParam()) or
      not cudf::io::detail::is_device_decompression_supported(GetParam())) {
    GTEST_SKIP() << "Device codec is disabled";
  }
  auto harness = cudf::test::memory_resource_test_harness{};
  roundtrip_test(GetParam(), {size_t{1} << 20}, &harness);
  harness.expect_resource_usage(0,
                                {.temporary = cudf::test::temporary_allocation_expectation::SOME},
                                cudf::get_default_stream());
}

INSTANTIATE_TEST_CASE_P(DeviceCodecMemoryResource,
                        DeviceCodecMemoryResourceTest,
                        ::testing::Values(cudf::io::compression_type::GZIP,
                                          cudf::io::compression_type::LZ4,
                                          cudf::io::compression_type::SNAPPY,
                                          cudf::io::compression_type::ZSTD));

struct DeviceCompressScratchTest : public cudf::test::BaseFixture {
  tmp_env_var host_comp{host_comp_env_var, "OFF"};
};

TEST_F(DeviceCompressScratchTest, LargeBatch)
{
  // Uses an eighth of the device memory, whatever its size
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(0);
  auto constexpr compression = cudf::io::compression_type::GZIP;
  if (not cudf::io::detail::is_device_compression_supported(compression)) {
    GTEST_SKIP() << "Device GZIP compression is disabled";
  }
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  // The scratch size query assumes that every chunk is as large as the largest one, so one large
  // chunk among many small ones needs a split, while the inputs and outputs stay small
  constexpr size_t large_chunk_size = 1 << 20;
  constexpr size_t small_chunk_size = 1 << 10;
  // Scratch is limited to an eighth of the device memory, so the full batch needs twice that
  auto const num_chunks = rmm::available_device_memory().second / 4 /
                          cudf::io::detail::get_compression_scratch_size(
                            compression, 1, large_chunk_size, large_chunk_size, stream);
  auto const input   = cudf::host_span<uint8_t const>{roundtrip_input().data(), large_chunk_size};
  auto const d_input = cudf::detail::make_device_buffer_async(input, stream, mr);
  auto const chunk_size = [&](size_t i) { return i == 0 ? large_chunk_size : small_chunk_size; };
  auto const comp_size  = [&](size_t i) {
    return cudf::detail::round_up_safe(
      cudf::io::detail::max_compressed_size(compression, chunk_size(i)),
      cudf::io::detail::compress_required_chunk_alignment(compression));
  };
  auto d_comp = cuda::device_buffer<uint8_t>(
    stream, mr, comp_size(0) + (num_chunks - 1) * comp_size(1), cuda::no_init);

  auto hd_srcs =
    cudf::detail::hostdevice_vector<device_span<uint8_t const>>(num_chunks, stream, mr);
  auto hd_dsts  = cudf::detail::hostdevice_vector<device_span<uint8_t>>(num_chunks, stream, mr);
  auto hd_stats = cudf::detail::hostdevice_vector<codec_exec_result>(num_chunks, stream, mr);
  for (size_t i = 0, comp_offset = 0; i < num_chunks; comp_offset += comp_size(i++)) {
    hd_srcs[i]  = device_span<uint8_t const>{d_input.data(), chunk_size(i)};
    hd_dsts[i]  = device_span<uint8_t>{d_comp.data() + comp_offset, comp_size(i)};
    hd_stats[i] = codec_exec_result{0, codec_status::FAILURE};
  }
  hd_srcs.host_to_device_async(stream);
  hd_dsts.host_to_device_async(stream);
  hd_stats.host_to_device_async(stream);

  auto harness = cudf::test::memory_resource_test_harness{};
  cudf::io::detail::compress(compression, hd_srcs, hd_dsts, hd_stats, stream, harness.resources());
  harness.synchronize(stream);
  EXPECT_LT(harness.temporary_mr().get_bytes_counter().peak,
            cudf::io::detail::get_compression_scratch_size(
              compression,
              num_chunks,
              large_chunk_size,
              large_chunk_size + (num_chunks - 1) * small_chunk_size,
              stream));

  hd_stats.device_to_host(stream);
  EXPECT_TRUE(std::ranges::all_of(
    hd_stats, [](auto const& stat) { return stat.status == codec_status::SUCCESS; }));
  for (auto const i : {size_t{0}, num_chunks - 1}) {
    auto const comp =
      cudf::detail::make_std_vector(hd_dsts[i].first(hd_stats[i].bytes_written), stream);
    EXPECT_TRUE(std::ranges::equal(input.first(chunk_size(i)),
                                   cudf::io::detail::decompress(compression, comp)));
  }
}

CUDF_TEST_PROGRAM_MAIN()
