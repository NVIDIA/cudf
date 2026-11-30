/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

/**
 * Regex flags setting, closely following cudf::strings::regex_flags.
 *
 * These types can be or'd to combine them. The values are chosen to
 * leave room for future flags and to match the Python flag values.
 */
public enum RegexFlag {
  DEFAULT(0),   // default
  MULTILINE(8), // the '^' and '$' honor new-line characters
  DOTALL(16),   // the '.' matching includes new-line characters
  ASCII(256),   // use only ASCII for built-in character classes and word boundaries
  /**
   * EXT_NEWLINE(512): Extends line delimiters to include the following Unicode characters
   * - NEXT_LINE ('\u0085')
   * - LINE_SEPARATOR ('\u2028')
   * - PARAGRAPH_SEPARATOR ('\u2029')
   * - CARRIAGE_RETURN ('\r')
   * - NEW_LINE ('\n')
   */
  EXT_NEWLINE(512);

  final int nativeId; // Native id, for use with libcudf.
  private RegexFlag(int nativeId) { // Only constant values should be used
    this.nativeId = nativeId;
  }
}
