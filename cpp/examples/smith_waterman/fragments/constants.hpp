/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/errc.hpp>

/**
 * @file constants.hpp
 * @brief Constants shared by the UDF fragments and the host code
 */

/// Longest read the alignment UDFs accept, in bases: the height of their fixed-size DP column
constexpr int max_read_length = 128;
/// Length of a reference window, in bases
constexpr int window_length = 256;
/// Base codes: A, C, G, T, then one code for any other character
constexpr int alphabet_size = 5;
/// Bases with a 2-bit code: A, C, G, T
constexpr int num_nucleotides = 4;
/// Seed length, in bases: at 2 bits per base, a k-mer fits an INT32
constexpr int kmer_length = 12;

/// Bytes of per-row traceback scratch: one 4-bit direction per DP cell
constexpr int traceback_bytes = max_read_length * window_length / 2;
/// Bytes of per-row CIGAR scratch: at most one run per base, of up to 3 digits and an operation
constexpr int cigar_bytes = 4 * (max_read_length + window_length);
/// Bytes of scratch each row of the alignment UDF owns
constexpr int scratch_stride = traceback_bytes + cigar_bytes;

/// Error the scoring UDFs report for a read longer than `max_read_length`. User error codes lie
/// at or above `USER_RESERVED`.
constexpr auto read_too_long_error =
  static_cast<cudf::errc>(static_cast<cudf::error_int>(cudf::errc::USER_RESERVED) + 1);
/// Error the scoring UDFs report for a window longer than `window_length`
constexpr auto window_too_long_error =
  static_cast<cudf::errc>(static_cast<cudf::error_int>(cudf::errc::USER_RESERVED) + 2);
