/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scoring.cuh"

#include <cudf/udf_includes.hpp>

#include <cuda/std/optional>
#include <cuda/std/span>

/**
 * @file udfs.cu
 * @brief UDFs compiled ahead of time into the `udfs` fragment: k-mer encoding, candidate scoring
 * and alignment
 *
 * The UDFs follow the cuDF UDF ABI and are `extern "C"`. The scoring functions they call come from
 * the `scoring` fragment, compiled at runtime, which the JIT linker links in.
 */

namespace {

/**
 * @brief Checks that a pair fits the fixed-size DP of the scoring functions
 *
 * @param read Read bases
 * @param window Reference window bases
 * @return `read_too_long_error`, `window_too_long_error` or `SUCCESS`
 */
__device__ cudf::errc check_lengths(cudf::string_view read, cudf::string_view window)
{
  if (read.size_bytes() > max_read_length) { return read_too_long_error; }
  if (window.size_bytes() > window_length) { return window_too_long_error; }
  return cudf::errc::SUCCESS;
}

}  // namespace

extern "C" {

/**
 * @brief Encodes one k-mer of a column of sequences, at 2 bits per base.
 *
 * Row `row` is k-mer number `row % num_starts` of sequence number `row / num_starts`, and the k-mer
 * starts `step` bases after the previous one. The sequences arrive as the offsets and the bases of
 * a strings column, so that one transform can produce every k-mer of every sequence.
 *
 * @param row Row index
 * @param code Output code of the k-mer. It is null if the k-mer runs past the end of its sequence,
 * or if it holds a base other than A, C, G or T.
 * @param sequence Output row of the sequence that the k-mer comes from
 * @param offsets Offsets of the sequences in `bases`, of type INT32 or INT64
 * @param bases Bases of all sequences
 * @param wide_offsets Whether the offsets are INT64
 * @param num_starts Number of k-mer starts per sequence
 * @param step Distance between two k-mer starts, in bases
 * @return `SUCCESS`
 */
__device__ cudf::errc sw_kmer(cudf::size_type row,
                              cuda::std::optional<cuda::std::int32_t>* code,
                              cuda::std::optional<cuda::std::int32_t>* sequence,
                              void* offsets,
                              void* bases,
                              cuda::std::optional<bool> wide_offsets,
                              cuda::std::optional<cuda::std::int32_t> num_starts,
                              cuda::std::optional<cuda::std::int32_t> step)
{
  constexpr int bits_per_base = 2;
  auto const sequence_row     = row / *num_starts;
  auto const offset_at        = [&](cudf::size_type index) -> cuda::std::int64_t {
    return *wide_offsets ? static_cast<cuda::std::int64_t const*>(offsets)[index]
                                : static_cast<cuda::std::int32_t const*>(offsets)[index];
  };
  auto const begin = offset_at(sequence_row) + row % *num_starts * *step;
  *sequence        = sequence_row;
  *code            = cuda::std::nullopt;
  if (begin + kmer_length > offset_at(sequence_row + 1)) { return cudf::errc::SUCCESS; }

  cuda::std::int32_t value = 0;
  for (auto const base : cuda::std::span{static_cast<char const*>(bases) + begin, kmer_length}) {
    auto const base_bits = base_code(base);
    if (base_bits >= num_nucleotides) { return cudf::errc::SUCCESS; }
    value = value << bits_per_base | base_bits;
  }
  *code = value;
  return cudf::errc::SUCCESS;
}

/**
 * @brief Join predicate: keeps a (read, window) pair whose best local alignment score reaches
 * `min_score`
 *
 * @param keep Output whether to keep the pair
 * @param read Read bases
 * @param window Reference window bases
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @param min_score Score to reach
 * @return `read_too_long_error`, `window_too_long_error` or `SUCCESS`
 */
__device__ cudf::errc sw_pass(bool* keep,
                              cudf::string_view read,
                              cudf::string_view window,
                              void* substitution,
                              cuda::std::int32_t min_score)
{
  if (auto const error = check_lengths(read, window); error != cudf::errc::SUCCESS) {
    return error;
  }
  *keep = sw_reaches(read.data(),
                     read.size_bytes(),
                     window.data(),
                     window.size_bytes(),
                     static_cast<cuda::std::int8_t const*>(substitution),
                     min_score);
  return cudf::errc::SUCCESS;
}

/**
 * @brief Scores a (read, window) pair: its best local alignment score
 *
 * @param score Output score
 * @param read Read bases
 * @param window Reference window bases
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @return `read_too_long_error`, `window_too_long_error` or `SUCCESS`
 */
__device__ cudf::errc sw_score_pair(cuda::std::int32_t* score,
                                    cudf::string_view read,
                                    cudf::string_view window,
                                    void* substitution)
{
  if (auto const error = check_lengths(read, window); error != cudf::errc::SUCCESS) {
    return error;
  }
  *score = sw_score(read.data(),
                    read.size_bytes(),
                    window.data(),
                    window.size_bytes(),
                    static_cast<cuda::std::int8_t const*>(substitution));
  return cudf::errc::SUCCESS;
}

/**
 * @brief Aligns a (read, window) pair: its CIGAR, score, and where it starts on the read and the
 * contig
 *
 * Row `row` owns `scratch_stride` bytes of `scratch` for its traceback and CIGAR. The CIGAR output
 * points into that slice; cuDF copies it into the output column.
 *
 * @param row Row index
 * @param cigar Output CIGAR
 * @param score Output alignment score
 * @param read_begin Output first aligned base of the read
 * @param position Output first aligned base on the contig
 * @param read Read bases
 * @param window Reference window bases
 * @param window_start First base of the window on its contig
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @param scratch Scratch of `scratch_stride` bytes per row
 * @return `read_too_long_error`, `window_too_long_error` or `SUCCESS`
 */
__device__ cudf::errc sw_align(cudf::size_type row,
                               cudf::string_view* cigar,
                               cuda::std::int32_t* score,
                               cuda::std::int32_t* read_begin,
                               cuda::std::int32_t* position,
                               cudf::string_view read,
                               cudf::string_view window,
                               cuda::std::int32_t window_start,
                               void* substitution,
                               void* scratch)
{
  if (auto const error = check_lengths(read, window); error != cudf::errc::SUCCESS) {
    return error;
  }
  auto* const slice = static_cast<cuda::std::uint8_t*>(scratch) +
                      static_cast<cuda::std::ptrdiff_t>(row) * scratch_stride;
  auto* const text  = reinterpret_cast<char*>(slice + traceback_bytes);
  auto const length = sw_cigar(read.data(),
                               read.size_bytes(),
                               window.data(),
                               window.size_bytes(),
                               static_cast<cuda::std::int8_t const*>(substitution),
                               slice,
                               text,
                               score,
                               read_begin,
                               position);
  *position += window_start;
  *cigar = cudf::string_view{text, length};
  return cudf::errc::SUCCESS;
}
}  // extern "C"
