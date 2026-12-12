/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scoring.cuh"
#include "scoring_params.cuh"

#include <cudf/udf_includes.hpp>

#include <cuda/ptx>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/span>
#include <cuda/std/utility>

/**
 * @file scoring.cu
 * @brief Smith-Waterman local alignment with affine gaps (Gotoh), one thread per alignment
 *
 * This file is embedded as text and compiled at runtime into the `scoring` fragment. The host
 * generates `scoring_params.cuh`, so the gap penalties `gap_open` and `gap_extend` and the
 * `early_exit` flag are compile-time constants.
 *
 * The DP keeps three scores per cell (i, j) of the read x reference matrix:
 *   score: the best alignment that ends at (i, j)
 *   del:   the best alignment that ends at (i, j) in a deletion, a gap in the read (CIGAR `D`)
 *   ins:   the best alignment that ends at (i, j) in an insertion, a gap in the reference (`I`)
 */

namespace {

/// Bases of a read or a reference stretch
using bases = cuda::std::span<char const>;
/// Substitution scores, indexed [ref base code][read base code]
using substitution_matrix = cuda::std::span<cuda::std::int8_t const, alphabet_size * alphabet_size>;

/// Score of an impossible cell. It is low enough to never win and high enough to fit in INT16.
__device__ constexpr cuda::std::int32_t neg_inf = -16384;
/// Reference columns per register tile of the score pass
constexpr cuda::std::int32_t score_tile = 8;
/// Bits per byte, for packing the substitution profile
constexpr cuda::std::int32_t bits_per_byte = 8;

/// Where the score of a cell came from, in traceback bits [1:0]
enum class score_source : cuda::std::uint8_t {
  diagonal = 0,  ///< A match or mismatch of the read base and the reference base
  del      = 1,  ///< A deletion
  ins      = 2   ///< An insertion
};
/// Traceback bit 2: the deletion was opened at this cell rather than extended
constexpr cuda::std::uint8_t del_opened = 4;
/// Traceback bit 3: the insertion was opened at this cell rather than extended
constexpr cuda::std::uint8_t ins_opened = 8;

/// Kind of full-matrix DP pass
enum class dp_mode {
  anchored,  ///< Alignment anchored at the origin, which stops at the first cell that reaches a
             ///< target score
  global     ///< Global alignment over the whole matrix, which records the traceback directions
};

/// A cell of the DP matrix and its score
struct dp_cell {
  cuda::std::int32_t score;  ///< Score at the cell
  cuda::std::int32_t row;    ///< Read bases consumed
  cuda::std::int32_t col;    ///< Reference bases consumed
};

/**
 * @brief Traceback directions of a DP matrix, packed as two 4-bit directions per byte in
 * column-major order
 */
struct traceback_view {
  static constexpr cuda::std::int32_t direction_bits = 4;    ///< Bits of one direction
  static constexpr cuda::std::uint8_t direction_mask = 0xf;  ///< Mask of one direction

  cuda::std::span<cuda::std::uint8_t> bytes;  ///< Packed directions
  cuda::std::int32_t rows;                    ///< Rows of the matrix

  /**
   * @brief Returns the byte and the bit shift that hold the direction of cell (i, j)
   *
   * @param i Row, from 1
   * @param j Column, from 1
   * @return The byte and the bit shift of the direction within it
   */
  __device__ cuda::std::pair<cuda::std::uint8_t&, cuda::std::int32_t> locate(
    cuda::std::int32_t i, cuda::std::int32_t j) const
  {
    auto const index = (j - 1) * rows + (i - 1);
    return {bytes[index / 2], (index % 2) * direction_bits};
  }

  /**
   * @brief Writes the direction of cell (i, j)
   *
   * @param i Row, from 1
   * @param j Column, from 1
   * @param direction Direction bits
   */
  __device__ void set(cuda::std::int32_t i,
                      cuda::std::int32_t j,
                      cuda::std::uint8_t direction) const
  {
    auto [byte, shift] = locate(i, j);
    byte =
      static_cast<cuda::std::uint8_t>((byte & ~(direction_mask << shift)) | direction << shift);
  }

  /**
   * @brief Returns the direction of cell (i, j)
   *
   * @param i Row, from 1
   * @param j Column, from 1
   * @return Direction bits
   */
  [[nodiscard]] __device__ cuda::std::uint8_t get(cuda::std::int32_t i, cuda::std::int32_t j) const
  {
    auto const [byte, shift] = locate(i, j);
    return (byte >> shift) & direction_mask;
  }
};

/**
 * @brief Returns the `prmt` selector that picks byte `code` of an 8-byte profile, sign-extended to
 * 32 bits
 *
 * @param code Byte index, from 0 to 7
 * @return The `prmt` selector
 */
__device__ cuda::std::uint32_t profile_selector(cuda::std::uint32_t code)
{
  // Selector bit 3 replicates the sign of the selected byte into the other bytes
  constexpr cuda::std::uint32_t replicate_sign = 8;
  auto const sign                              = code | replicate_sign;
  return code | sign << 4 | sign << 8 | sign << 12;
}

/**
 * @brief Returns the substitution score at `selector` of the profile {low, high}, with one `prmt`
 *
 * @param low Profile bytes 0 to 3
 * @param high Profile bytes 4 to 7
 * @param selector Selector from `profile_selector`
 * @return The sign-extended score
 */
__device__ cuda::std::int32_t profile_score(cuda::std::uint32_t low,
                                            cuda::std::uint32_t high,
                                            cuda::std::uint32_t selector)
{
  return cuda::std::bit_cast<cuda::std::int32_t>(cuda::ptx::prmt(low, high, selector));
}

/**
 * @brief Returns the best local alignment score, and optionally the cell where it ends
 *
 * The reference is processed in tiles of `score_tile` columns. Within a tile, the previous row and
 * the substitution scores stay in registers, and only the tile's left edge goes through local
 * memory, once per row instead of once per cell.
 *
 * The pass keeps `opened = score - gap_open` instead of `score`, and adds `gap_open` to every
 * substitution score up front, which saves an operation per cell:
 *   del    = max(del_left - gap_extend, opened_left)
 *   ins    = max(ins_up - gap_extend, opened_up)
 *   score  = max(opened_diagonal + biased_substitution, 0, del, ins)
 *   opened = score - gap_open
 *
 * @tparam TrackEnd Whether to also return the cell where the best score ends
 * @param read Read bases, at most `max_read_length`
 * @param ref Reference bases
 * @param substitution Substitution scores
 * @param stop_at Score at which to return early
 * @return The best score and, if `TrackEnd`, the cell where it ends
 */
template <bool TrackEnd>
__device__ dp_cell
local_score(bases read, bases ref, substitution_matrix substitution, cuda::std::int32_t stop_at)
{
  auto const read_length = static_cast<cuda::std::int32_t>(read.size());
  auto const ref_length  = static_cast<cuda::std::int32_t>(ref.size());

  cuda::std::array<cuda::std::int16_t, max_read_length + 1> opened_left;
  cuda::std::array<cuda::std::int16_t, max_read_length + 1> del_left;
  cuda::std::fill_n(
    opened_left.begin(), read_length + 1, static_cast<cuda::std::int16_t>(-gap_open));
  cuda::std::fill_n(del_left.begin(), read_length + 1, static_cast<cuda::std::int16_t>(neg_inf));

  dp_cell best{0, 0, 0};

  // Scores the tile of columns that starts at `tile_begin`, and returns whether the score reached
  // `stop_at`. Only the last, partial tile needs the bounds checks that `Guard` enables.
  auto const tile = [&]<bool Guard>(cuda::std::int32_t tile_begin) -> bool {
    // Substitution profile of each column: read base codes 0 to 3 in `low`, 4 in `high`
    cuda::std::array<cuda::std::uint32_t, score_tile> low{}, high{};
    cuda::std::array<cuda::std::int32_t, score_tile> opened_up, ins_up;
#pragma unroll
    for (cuda::std::int32_t t = 0; t < score_tile; ++t) {
      if (!Guard || tile_begin + t < ref_length) {
        auto const row =
          substitution.subspan(base_code(ref[tile_begin + t]) * alphabet_size, alphabet_size);
#pragma unroll
        for (cuda::std::int32_t k = 0; k < alphabet_size; ++k) {
          auto const biased = static_cast<cuda::std::uint8_t>(row[k] + gap_open);
          (k < num_nucleotides ? low[t] : high[t]) |= cuda::std::uint32_t{biased}
                                                      << (bits_per_byte * (k % num_nucleotides));
        }
      }
      opened_up[t] = -gap_open;
      ins_up[t]    = neg_inf;
    }

    auto local_best           = best;
    cuda::std::int32_t corner = -gap_open;

    for (cuda::std::int32_t i = 1; i <= read_length; ++i) {
      auto const selector       = profile_selector(base_code(read[i - 1]));
      cuda::std::int32_t opened = opened_left[i];
      cuda::std::int32_t del    = del_left[i];
      auto diagonal             = corner;
      corner                    = opened;
#pragma unroll
      for (cuda::std::int32_t t = 0; t < score_tile; ++t) {
        if (Guard && tile_begin + t >= ref_length) { break; }
        del       = cuda::std::max({del - gap_extend, opened});
        ins_up[t] = cuda::std::max({ins_up[t] - gap_extend, opened_up[t]});
        auto const score =
          cuda::std::max({diagonal + profile_score(low[t], high[t], selector), 0, del, ins_up[t]});
        diagonal     = opened_up[t];
        opened       = score - gap_open;
        opened_up[t] = opened;
        if constexpr (TrackEnd) {
          if (score > local_best.score) { local_best = {score, i, tile_begin + t + 1}; }
        } else {
          local_best.score = cuda::std::max({local_best.score, score});
        }
      }
      opened_left[i] = static_cast<cuda::std::int16_t>(opened);
      del_left[i]    = static_cast<cuda::std::int16_t>(del);
      if (local_best.score >= stop_at) {
        best = local_best;
        return true;
      }
    }
    best = local_best;
    return false;
  };

  cuda::std::int32_t tile_begin = 0;
  for (; tile_begin + score_tile <= ref_length; tile_begin += score_tile) {
    if (tile.template operator()<false>(tile_begin)) { return best; }
  }
  if (tile_begin < ref_length) { tile.template operator()<true>(tile_begin); }
  return best;
}

/**
 * @brief Runs one full-matrix DP pass over `read` (rows) x `ref` (columns)
 *
 * Scores fit in INT16, so the column state of `score` and `del` lives in two fixed-size arrays
 * instead of a full matrix, and `ins` is carried in a register down each column.
 *
 * @tparam Mode Anchored or global alignment
 * @tparam Reverse Whether to walk both sequences backwards from their ends
 * @param read Read bases, at most `max_read_length`
 * @param ref Reference bases
 * @param substitution Substitution scores
 * @param target Score at which an anchored pass stops
 * @param traceback Output traceback directions of a global pass
 * @return For an anchored pass, the first cell that reaches `target`. For a global pass, the
 * bottom-right cell.
 */
template <dp_mode Mode, bool Reverse>
__device__ dp_cell full_dp(bases read,
                           bases ref,
                           substitution_matrix substitution,
                           cuda::std::int32_t target,
                           traceback_view traceback)
{
  auto const read_length = static_cast<cuda::std::int32_t>(read.size());
  auto const ref_length  = static_cast<cuda::std::int32_t>(ref.size());

  cuda::std::array<cuda::std::int8_t, alphabet_size * alphabet_size> local_substitution;
  cuda::std::copy(substitution.begin(), substitution.end(), local_substitution.begin());
  cuda::std::array<cuda::std::uint8_t, max_read_length> query;
  for (cuda::std::int32_t i = 0; i < read_length; ++i) {
    query[i] = base_code(Reverse ? read[read_length - 1 - i] : read[i]);
  }

  // Score of a gap of `length` bases along the edge of the matrix
  auto const edge = [](cuda::std::int32_t length) -> cuda::std::int32_t {
    return length == 0 ? 0 : cuda::std::max({-(gap_open + (length - 1) * gap_extend), neg_inf});
  };

  cuda::std::array<cuda::std::int16_t, max_read_length + 1> score_column;
  cuda::std::array<cuda::std::int16_t, max_read_length + 1> del_column;
  for (cuda::std::int32_t i = 0; i <= read_length; ++i) {
    score_column[i] = static_cast<cuda::std::int16_t>(edge(i));
    del_column[i]   = neg_inf;
  }

  for (cuda::std::int32_t j = 1; j <= ref_length; ++j) {
    auto const ref_code = base_code(Reverse ? ref[ref_length - j] : ref[j - 1]);
    auto const row =
      cuda::std::span{local_substitution}.subspan(ref_code * alphabet_size, alphabet_size);
    cuda::std::int32_t diagonal = score_column[0];
    cuda::std::int32_t up       = edge(j);
    cuda::std::int32_t ins      = neg_inf;
    score_column[0]             = static_cast<cuda::std::int16_t>(up);

    for (cuda::std::int32_t i = 1; i <= read_length; ++i) {
      auto const del_open   = score_column[i] - gap_open;
      auto const del_extend = del_column[i] - gap_extend;
      auto const del        = cuda::std::max({del_open, del_extend});
      auto const ins_open   = up - gap_open;
      auto const ins_extend = ins - gap_extend;
      ins                   = cuda::std::max({ins_open, ins_extend, neg_inf});

      cuda::std::int32_t score = diagonal + row[query[i - 1]];
      auto source              = score_source::diagonal;
      if (del > score) {
        score  = del;
        source = score_source::del;
      }
      if (ins > score) {
        score  = ins;
        source = score_source::ins;
      }
      score = cuda::std::max({score, neg_inf});

      diagonal        = score_column[i];
      score_column[i] = static_cast<cuda::std::int16_t>(score);
      del_column[i]   = static_cast<cuda::std::int16_t>(cuda::std::max({del, neg_inf}));
      up              = score;

      if constexpr (Mode == dp_mode::anchored) {
        if (score == target) { return {score, i, j}; }
      } else {
        traceback.set(i,
                      j,
                      cuda::std::to_underlying(source) | (del_open >= del_extend ? del_opened : 0) |
                        (ins_open >= ins_extend ? ins_opened : 0));
      }
    }
  }

  if constexpr (Mode == dp_mode::global) {
    return {score_column[read_length], read_length, ref_length};
  }
  return {neg_inf, 0, 0};
}

/**
 * @brief Writes the CIGAR of the global alignment that `traceback` records, walking back from the
 * bottom-right cell of the matrix
 *
 * @param traceback Traceback directions of a global pass
 * @param rows Rows of the matrix
 * @param cols Columns of the matrix
 * @param cigar Output CIGAR
 * @return CIGAR length, in bytes
 */
__device__ cuda::std::int32_t write_cigar(traceback_view traceback,
                                          cuda::std::int32_t rows,
                                          cuda::std::int32_t cols,
                                          cuda::std::span<char> cigar)
{
  // The walk finds the runs last to first, so each run is written reversed ("M16" for 61M) and
  // the whole string is reversed at the end.
  constexpr cuda::std::int32_t decimal_base = 10;
  cuda::std::int32_t length                 = 0;
  cuda::std::int32_t run_length             = 0;
  char last_op                              = 0;

  // Appends the current run, reversed
  auto const flush = [&] {
    if (run_length == 0) { return; }
    cigar[length++] = last_op;
    for (; run_length > 0; run_length /= decimal_base) {
      cigar[length++] = static_cast<char>('0' + run_length % decimal_base);
    }
  };

  /// Matrix that the walk is in
  enum class state : cuda::std::uint8_t { score, del, ins };
  auto i       = rows;
  auto j       = cols;
  auto current = state::score;
  while (i > 0 || j > 0) {
    char op;
    if (i == 0) {
      op = 'D';
      --j;
    } else if (j == 0) {
      op = 'I';
      --i;
    } else {
      auto const direction = traceback.get(i, j);
      if (current == state::score) {
        auto const source =
          static_cast<score_source>(direction & (cuda::std::to_underlying(score_source::del) |
                                                 cuda::std::to_underlying(score_source::ins)));
        if (source != score_source::diagonal) {
          current = source == score_source::del ? state::del : state::ins;
          continue;
        }
        op = 'M';
        --i;
        --j;
      } else if (current == state::del) {
        op      = 'D';
        current = (direction & del_opened) ? state::score : state::del;
        --j;
      } else {
        op      = 'I';
        current = (direction & ins_opened) ? state::score : state::ins;
        --i;
      }
    }
    if (op != last_op) {
      flush();
      last_op = op;
    }
    ++run_length;
  }
  flush();

  cuda::std::reverse(cigar.begin(), cigar.begin() + length);
  return length;
}

}  // namespace

extern "C" {

/**
 * @brief Returns the best local alignment score of `read` against `ref`
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @return The best local alignment score
 */
__device__ cuda::std::int32_t sw_score(char const* read,
                                       int read_length,
                                       char const* ref,
                                       int ref_length,
                                       cuda::std::int8_t const* substitution)
{
  return local_score<false>(bases{read, static_cast<cuda::std::size_t>(read_length)},
                            bases{ref, static_cast<cuda::std::size_t>(ref_length)},
                            substitution_matrix{substitution, alphabet_size * alphabet_size},
                            cuda::std::numeric_limits<cuda::std::int32_t>::max())
    .score;
}

/**
 * @brief Returns whether the best local alignment score of `read` against `ref` reaches
 * `min_score`
 *
 * If `early_exit` is set, the score pass stops as soon as the score reaches `min_score`.
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @param min_score Score to reach
 * @return Whether the score reaches `min_score`
 */
__device__ bool sw_reaches(char const* read,
                           int read_length,
                           char const* ref,
                           int ref_length,
                           cuda::std::int8_t const* substitution,
                           cuda::std::int32_t min_score)
{
  auto const stop_at =
    early_exit ? min_score : cuda::std::numeric_limits<cuda::std::int32_t>::max();
  return local_score<false>(bases{read, static_cast<cuda::std::size_t>(read_length)},
                            bases{ref, static_cast<cuda::std::size_t>(ref_length)},
                            substitution_matrix{substitution, alphabet_size * alphabet_size},
                            stop_at)
           .score >= min_score;
}

/**
 * @brief Finds the best local alignment of `read` against `ref` and writes its CIGAR
 *
 * A forward score pass finds where the alignment ends, a reverse pass anchored at that end finds
 * where it starts, and a global pass over only that part of the matrix records the traceback.
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length, at most `window_length`
 * @param substitution Substitution scores, indexed [ref base code][read base code]
 * @param traceback Scratch of `traceback_bytes` bytes
 * @param cigar Output CIGAR, of at least `cigar_bytes` bytes
 * @param score Output alignment score
 * @param read_begin Output first aligned base of the read
 * @param ref_begin Output first aligned base of the reference
 * @return CIGAR length, in bytes
 */
__device__ int sw_cigar(char const* read,
                        int read_length,
                        char const* ref,
                        int ref_length,
                        cuda::std::int8_t const* substitution,
                        cuda::std::uint8_t* traceback,
                        char* cigar,
                        cuda::std::int32_t* score,
                        cuda::std::int32_t* read_begin,
                        cuda::std::int32_t* ref_begin)
{
  auto const read_bases = bases{read, static_cast<cuda::std::size_t>(read_length)};
  auto const ref_bases  = bases{ref, static_cast<cuda::std::size_t>(ref_length)};
  auto const scores     = substitution_matrix{substitution, alphabet_size * alphabet_size};

  // 1. A score-only forward pass finds where the best alignment ends.
  auto const end = local_score<true>(
    read_bases, ref_bases, scores, cuda::std::numeric_limits<cuda::std::int32_t>::max());
  *score      = end.score;
  *read_begin = 0;
  *ref_begin  = 0;
  if (end.score == 0) { return 0; }

  // 2. A score-only reverse pass, anchored at that end, finds where it starts.
  auto const start = full_dp<dp_mode::anchored, true>(
    read_bases.first(end.row), ref_bases.first(end.col), scores, end.score, {});
  *read_begin = end.row - start.row;
  *ref_begin  = end.col - start.col;

  // 3. A global pass over only the aligned part of the matrix records the traceback.
  auto const directions = traceback_view{
    cuda::std::span{traceback, static_cast<cuda::std::size_t>(traceback_bytes)}, start.row};
  full_dp<dp_mode::global, false>(read_bases.subspan(*read_begin, start.row),
                                  ref_bases.subspan(*ref_begin, start.col),
                                  scores,
                                  0,
                                  directions);
  return write_cigar(directions,
                     start.row,
                     start.col,
                     cuda::std::span{cigar, static_cast<cuda::std::size_t>(cigar_bytes)});
}
}  // extern "C"
