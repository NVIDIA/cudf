/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fragments/constants.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cub/device/device_for.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/random>
#include <cuda/std/utility>

#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

/**
 * @file reads_generator.cu
 * @brief Writes inputs for the `smith_waterman` example.
 */

namespace {

/// Seed of the generator, so the inputs are reproducible
constexpr uint32_t seed = 42;
/// Philox counter word that separates the random streams of the contigs and of the reads
enum random_stream : uint32_t { contig_stream = 0, read_stream = 1 };
/// Probability that a read base is substituted
constexpr double substitution_rate = 0.02;
/// Probability that a base is inserted before a read base
constexpr double insertion_rate = 0.003;
/// Probability that a contig base is skipped in a read
constexpr double deletion_rate = 0.003;
/// Fraction of reads that are random decoys, sampled from no contig
constexpr double decoy_fraction = 0.02;
/// Most contig bases a read may skip, kept free past the read's end on the contig
constexpr int32_t deletion_margin = 16;
/// Default reference length, in bases
constexpr int32_t default_reference_length = 1 << 20;
/// Default contig length, in bases
constexpr int32_t default_contig_length = 1 << 16;
/// Bases with a 2-bit code, in code order
__device__ constexpr cuda::std::array<char, num_nucleotides> nucleotides{'A', 'C', 'G', 'T'};

/// A string of a strings column: pointer to its first byte and its length
using string_pair = cuda::std::pair<char const*, cudf::size_type>;

/**
 * @brief Returns the Philox engine of `row` in random stream `stream`
 *
 * @param stream Random stream
 * @param row Row that draws from the engine
 * @return The engine
 */
__device__ cuda::std::philox4x32 make_rng(random_stream stream, int32_t row)
{
  cuda::std::philox4x32 rng{seed};
  rng.set_counter({0, 0, stream, static_cast<uint32_t>(row)});
  return rng;
}

/**
 * @brief Writes a random base at each position of the concatenated contigs
 */
struct random_contig_base {
  char* bases;  ///< Output bases of all contigs, concatenated

  /**
   * @brief Writes the base at `position`
   *
   * @param position Position in the concatenated contigs
   */
  __device__ void operator()(int32_t position) const
  {
    auto rng = make_rng(contig_stream, position);
    cuda::std::uniform_int_distribution<int> random_code{0, num_nucleotides - 1};
    bases[position] = nucleotides[random_code(rng)];
  }
};

/**
 * @brief Writes each read: a stretch of a random contig with random substitutions and indels, or a
 * random decoy
 */
struct sample_read {
  char const* contigs;    ///< Bases of all contigs, concatenated
  char* reads;            ///< Output bases of all reads, `read_length` per read
  int32_t num_contigs;    ///< Number of contigs
  int32_t contig_length;  ///< Length of each contig
  int32_t read_length;    ///< Length of each read

  /**
   * @brief Writes read `row`
   *
   * @param row Read row
   */
  __device__ void operator()(int32_t row) const
  {
    auto rng = make_rng(read_stream, row);
    cuda::std::uniform_real_distribution<double> uniform{0.0, 1.0};
    cuda::std::uniform_int_distribution<int> random_code{0, num_nucleotides - 1};
    auto* const read = reads + static_cast<int64_t>(row) * read_length;
    if (uniform(rng) < decoy_fraction) {
      for (int32_t i = 0; i < read_length; ++i) {
        read[i] = nucleotides[random_code(rng)];
      }
      return;
    }

    cuda::std::uniform_int_distribution<int32_t> random_contig{0, num_contigs - 1};
    cuda::std::uniform_int_distribution<int32_t> random_origin{
      0, contig_length - read_length - deletion_margin};
    cuda::std::uniform_int_distribution<int> other_code{1, num_nucleotides - 1};
    auto const contig = random_contig(rng);
    auto const* const source =
      contigs + static_cast<int64_t>(contig) * contig_length + random_origin(rng);

    int32_t length = 0;
    for (int32_t base = 0; length < read_length; ++base) {
      auto const draw = uniform(rng);
      if (draw < substitution_rate) {
        auto const code = cuda::std::find(nucleotides.begin(), nucleotides.end(), source[base]) -
                          nucleotides.begin();
        read[length++] = nucleotides[(code + other_code(rng)) % num_nucleotides];
      } else if (draw < substitution_rate + insertion_rate) {
        read[length++] = nucleotides[random_code(rng)];
        if (length < read_length) { read[length++] = source[base]; }
      } else if (draw < substitution_rate + insertion_rate + deletion_rate and
                 base - length < deletion_margin) {
        // Skip the base: the read stays within `deletion_margin` bases past its end on the contig
      } else {
        read[length++] = source[base];
      }
    }
  }
};

/**
 * @brief Points each string of a strings column at its fixed-length slice of a buffer
 */
struct fixed_length_string {
  char const* chars;       ///< Bases of all strings, concatenated
  cudf::size_type length;  ///< Length of each string
  string_pair* strings;    ///< Output (pointer, length) of each string

  /**
   * @brief Writes string `row`
   *
   * @param row String row
   */
  __device__ void operator()(int32_t row) const
  {
    strings[row] = {chars + static_cast<int64_t>(row) * length, length};
  }
};

/**
 * @brief Returns a strings column of `num_rows` strings of `length` bases each, cut from `chars`
 *
 * @param chars Bases of all strings, concatenated
 * @param num_rows Number of strings
 * @param length Length of each string
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return Strings column
 */
std::unique_ptr<cudf::column> make_fixed_length_strings(char const* chars,
                                                        int32_t num_rows,
                                                        cudf::size_type length,
                                                        cuda::stream_ref stream,
                                                        cudf::memory_resources mr)
{
  auto strings =
    cuda::device_buffer<string_pair>(stream, mr.get_temporary_mr(), num_rows, cuda::no_init);
  CUDF_CUDA_TRY(cub::DeviceFor::ForEachN(cuda::counting_iterator<int32_t>{0},
                                         num_rows,
                                         fixed_length_string{chars, length, strings.data()},
                                         stream.get()));
  return cudf::make_strings_column(
    cudf::device_span<string_pair const>{strings.data(), strings.size()},
    stream,
    mr.get_output_mr());
}

/**
 * @brief Generated reads and contigs
 */
struct genome {
  std::unique_ptr<cudf::column> reads;    ///< Read bases
  std::unique_ptr<cudf::column> contigs;  ///< Contig bases
};

/**
 * @brief Generates random contigs and samples reads from them
 *
 * @param num_reads Number of reads
 * @param read_length Read length, in bases
 * @param num_contigs Number of contigs
 * @param contig_length Length of each contig, in bases
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned columns
 * @return Reads and contigs
 */
genome generate(int32_t num_reads,
                int32_t read_length,
                int32_t num_contigs,
                int32_t contig_length,
                cuda::stream_ref stream,
                cudf::memory_resources mr)
{
  auto const reference_length = num_contigs * contig_length;
  auto contig_bases =
    cuda::device_buffer<char>(stream, mr.get_temporary_mr(), reference_length, cuda::no_init);
  CUDF_CUDA_TRY(cub::DeviceFor::ForEachN(cuda::counting_iterator<int32_t>{0},
                                         reference_length,
                                         random_contig_base{contig_bases.data()},
                                         stream.get()));

  auto read_bases = cuda::device_buffer<char>(stream,
                                              mr.get_temporary_mr(),
                                              static_cast<std::size_t>(num_reads) * read_length,
                                              cuda::no_init);
  CUDF_CUDA_TRY(cub::DeviceFor::ForEachN(
    cuda::counting_iterator<int32_t>{0},
    num_reads,
    sample_read{contig_bases.data(), read_bases.data(), num_contigs, contig_length, read_length},
    stream.get()));

  return {make_fixed_length_strings(read_bases.data(), num_reads, read_length, stream, mr),
          make_fixed_length_strings(contig_bases.data(), num_contigs, contig_length, stream, mr)};
}

/**
 * @brief Writes a strings column of bases to a Parquet file, as column `bases`
 *
 * @param bases Bases, one row per sequence
 * @param output Parquet file path
 * @param stream CUDA stream used for device memory operations and kernel launches
 */
void write_bases(cudf::column_view bases, std::string const& output, cuda::stream_ref stream)
{
  auto const table = cudf::table_view{{bases}};
  auto metadata    = cudf::io::table_input_metadata{table};
  metadata.column_metadata.front().set_name("bases");
  auto const options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{output}, table)
                         .metadata(std::move(metadata))
                         .build();
  cudf::io::write_parquet(options, stream);
}

/**
 * @brief Function to print example usage and argument information.
 */
void inline print_usage()
{
  std::cout << std::format(
    "\nUsage: reads_generator <num_reads> <read_length> <reads parquet> <reference parquet>\n"
    "                       [<reference_length> [<contig_length>]]\n\n"
    "Reads are at most {} bases. The reference defaults to {} contigs of {} bases.\n\n"
    "Example usage: reads_generator 1000000 100 reads_1m.parquet reference_1m.parquet\n\n",
    max_read_length,
    default_reference_length / default_contig_length,
    default_contig_length);
}

}  // namespace

/**
 * @brief Main for the reads generator of the Smith-Waterman example
 *
 * Command line parameters:
 * 1. number of reads
 * 2. read length, at most `max_read_length`
 * 3. output reads parquet file name/path: column bases, one row per read
 * 4. output reference parquet file name/path: column bases, one row per contig
 * 5. reference length, rounded up to whole contigs (default: 1 Mbases)
 * 6. contig length (default: 64 Kbases)
 */
int main(int argc, char const** argv)
{
  constexpr int min_args = 5;
  constexpr int max_args = 7;
  if (argc < min_args or argc > max_args) {
    print_usage();
    throw std::invalid_argument("Invalid arguments");
  }

  auto const num_reads        = std::stoi(argv[1]);
  auto const read_length      = std::stoi(argv[2]);
  auto const reference_length = argc > 5 ? std::stoi(argv[5]) : default_reference_length;
  auto const contig_length    = argc > 6 ? std::stoi(argv[6]) : default_contig_length;
  CUDF_EXPECTS(read_length >= kmer_length and read_length <= max_read_length,
               std::format("Read length must be in [{}, {}]", kmer_length, max_read_length),
               std::invalid_argument);
  CUDF_EXPECTS(contig_length > read_length + deletion_margin,
               "Contigs must be longer than the reads",
               std::invalid_argument);
  auto const num_contigs = (reference_length + contig_length - 1) / contig_length;

  auto stream   = cudf::get_default_stream();
  auto const mr = cudf::memory_resources{cudf::get_current_device_resource_ref()};

  auto const data = generate(num_reads, read_length, num_contigs, contig_length, stream, mr);
  write_bases(data.reads->view(), argv[3], stream);
  write_bases(data.contigs->view(), argv[4], stream);

  std::cout << std::format("Wrote {} reads of {} bases to {} and {} contigs of {} bases to {}\n",
                           num_reads,
                           read_length,
                           argv[3],
                           num_contigs,
                           contig_length,
                           argv[4]);
  return 0;
}
