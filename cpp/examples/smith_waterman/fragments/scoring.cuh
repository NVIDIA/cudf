/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "constants.hpp"

#include <cuda/std/cstdint>

/**
 * @file scoring.cuh
 * @brief Device functions of the `scoring` fragment, which is compiled at runtime from
 * `scoring.cu`, and the base encoding both fragments share
 */

/**
 * @brief Returns the code of a base: A, C, G, T to 0..3 (either case), anything else to 4
 *
 * @param base Base character
 * @return Base code
 */
__device__ inline cuda::std::uint8_t base_code(char base)
{
  constexpr char lowercase_bit = 0x20;
  switch (base | lowercase_bit) {
    case 'a': return 0;
    case 'c': return 1;
    case 'g': return 2;
    case 't': return 3;
    default: return num_nucleotides;
  }
}

extern "C" {

/**
 * @brief Returns the best local alignment score of `read` against `ref`
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length
 * @param substitution `alphabet_size` x `alphabet_size` substitution scores, indexed
 * [ref base code][read base code]
 * @return Best local alignment score
 */
__device__ cuda::std::int32_t sw_score(char const* read,
                                       int read_length,
                                       char const* ref,
                                       int ref_length,
                                       cuda::std::int8_t const* substitution);

/**
 * @brief Returns whether the best local alignment score of `read` against `ref` reaches
 * `min_score`
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length
 * @param substitution `alphabet_size` x `alphabet_size` substitution scores, indexed
 * [ref base code][read base code]
 * @param min_score Score to reach
 * @return Whether the score reaches `min_score`
 */
__device__ bool sw_reaches(char const* read,
                           int read_length,
                           char const* ref,
                           int ref_length,
                           cuda::std::int8_t const* substitution,
                           cuda::std::int32_t min_score);

/**
 * @brief Finds the best local alignment of `read` against `ref` and writes its CIGAR
 *
 * @param read Read bases
 * @param read_length Read length, at most `max_read_length`
 * @param ref Reference bases
 * @param ref_length Reference length, at most `window_length`
 * @param substitution `alphabet_size` x `alphabet_size` substitution scores, indexed
 * [ref base code][read base code]
 * @param traceback Scratch of `traceback_bytes` bytes
 * @param cigar Output CIGAR, at least `cigar_bytes` bytes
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
                        cuda::std::int32_t* ref_begin);
}  // extern "C"
