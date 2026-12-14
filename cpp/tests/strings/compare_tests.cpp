/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <string>
#include <vector>

struct StringsCompareTest : public cudf::test::BaseFixture {};

TEST_F(StringsCompareTest, Alignments)
{
  // String comparison loads whole words when both strings have at least 8 bytes in common.
  // Compare pairs of strings at every combination of starting byte offsets (mod 4) with lengths
  // around that threshold. Each pair is equal, one is a prefix of the other, or the pair differs
  // at one byte position, optionally followed by a second difference in the opposite direction.
  // Filler rows place each tested string at the intended offset.
  std::string const base = "abcdefghijklmnopqrstuvwxyz";
  std::vector<std::string> lhs;
  std::vector<std::string> rhs;
  std::size_t lhs_bytes = 0;
  std::size_t rhs_bytes = 0;
  auto const add_pair   = [&](int lhs_offset, int rhs_offset, std::string l, std::string r) {
    auto const lhs_pad = (lhs_offset - static_cast<int>(lhs_bytes % 4) + 4) % 4;
    auto const rhs_pad = (rhs_offset - static_cast<int>(rhs_bytes % 4) + 4) % 4;
    lhs.push_back(std::string(lhs_pad, 'x'));
    rhs.push_back(std::string(rhs_pad, 'x'));
    lhs_bytes += lhs_pad + l.size();
    rhs_bytes += rhs_pad + r.size();
    lhs.push_back(std::move(l));
    rhs.push_back(std::move(r));
  };
  for (int lhs_offset = 0; lhs_offset < 4; ++lhs_offset) {
    for (int rhs_offset = 0; rhs_offset < 4; ++rhs_offset) {
      for (std::size_t size = 7; size <= 17; ++size) {
        auto const str = base.substr(0, size);
        add_pair(lhs_offset, rhs_offset, str, str);
        add_pair(lhs_offset, rhs_offset, str, str + "a");
        add_pair(lhs_offset, rhs_offset, str + "a", str);
        for (std::size_t pos = 0; pos < size; ++pos) {
          for (int delta : {-1, 1, 128}) {  // 128 checks that bytes compare as unsigned
            auto other = str;
            other[pos] = static_cast<char>(static_cast<unsigned char>(other[pos]) + delta);
            add_pair(lhs_offset, rhs_offset, str, other);
            // a later mismatch in the opposite direction must not change the result
            for (std::size_t pos2 = pos + 1; pos2 < size; ++pos2) {
              auto other2 = other;
              other2[pos2] =
                static_cast<char>(static_cast<unsigned char>(other2[pos2]) + (delta > 0 ? -1 : 1));
              add_pair(lhs_offset, rhs_offset, str, other2);
            }
          }
        }
      }
    }
  }

  std::vector<bool> less(lhs.size());
  std::vector<bool> greater(lhs.size());
  std::vector<bool> equal(lhs.size());
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    auto const cmp = lhs[i].compare(rhs[i]);  // compares bytes as unsigned char
    less[i]        = cmp < 0;
    greater[i]     = cmp > 0;
    equal[i]       = cmp == 0;
  }

  auto const lhs_col  = cudf::test::strings_column_wrapper(lhs.begin(), lhs.end());
  auto const rhs_col  = cudf::test::strings_column_wrapper(rhs.begin(), rhs.end());
  auto const out_type = cudf::data_type(cudf::type_id::BOOL8);
  auto const check    = [&](cudf::binary_operator op, std::vector<bool> const& expected) {
    auto const result = cudf::binary_operation(lhs_col, rhs_col, op, out_type);
    auto const expected_col =
      cudf::test::fixed_width_column_wrapper<bool>(expected.begin(), expected.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_col, result->view());
  };
  check(cudf::binary_operator::LESS, less);
  check(cudf::binary_operator::GREATER, greater);
  check(cudf::binary_operator::EQUAL, equal);
}
