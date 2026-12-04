/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/detail/row_operator/lexicographic.cuh>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <thrust/transform.h>

#include <initializer_list>
#include <type_traits>
#include <utility>

namespace {

namespace lex = cudf::detail::row::lexicographic;

// Correct output alone cannot detect accidentally re-enabling the regressing specialization.
static_assert(
  std::is_same_v<
    decltype(std::declval<lex::self_comparator const&>().less<false, false>(cudf::nullate::NO{})),
    lex::less_comparator<lex::device_row_comparator<false,
                                                    cudf::nullate::NO,
                                                    lex::sorting_physical_element_comparator<>>>>);

template <typename Comparator>
struct ordered_row_pairs {
  Comparator compare;

  __device__ bool operator()(cudf::size_type pair) const { return compare(pair / 2, pair % 2); }
};

struct scale_observing_ordering {
  numeric::scale_type scale;

  template <typename T>
  __device__ cudf::detail::weak_ordering operator()(T lhs, T rhs) const
  {
    if constexpr (cudf::is_fixed_point<T>()) {
      if (lhs.scale() == scale && rhs.scale() == scale)
        return cudf::detail::compare_elements(lhs.value(), rhs.value());
    }
    // Custom comparators must still receive logical decimal values, not storage values.
    return cudf::detail::weak_ordering::GREATER;
  }
};

}  // namespace

template <typename T>
struct EqualScaleOrderingTest : cudf::test::BaseFixtureWithHarness {};
TYPED_TEST_SUITE(EqualScaleOrderingTest, cudf::test::FixedPointTypes);

// Same-table comparisons can skip rescaling, but only for built-in comparators.
// Custom comparators may depend on the decimal type, scale, and their own stored state.
TYPED_TEST(EqualScaleOrderingTest, CustomComparatorPreservesDecimalTypeAndScale)
{
  using Rep         = cudf::device_storage_type_t<TypeParam>;
  auto const stream = this->stream();
  auto const mr     = this->resources();
  auto const scale  = numeric::scale_type{-3};
  auto const input  = cudf::test::fixed_point_column_wrapper<Rep>{{-7, 42}, scale, stream, mr};
  auto const self   = lex::self_comparator{cudf::table_view{{input}}, {}, {}, stream, mr};
  auto const check  = [&](auto compare, std::initializer_list<bool> expected) {
    auto output =
      cudf::test::fixed_width_column_wrapper<bool>{{false, false, false, false}, stream, mr};
    thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                      cuda::counting_iterator<cudf::size_type>{0},
                      cuda::counting_iterator<cudf::size_type>{4},
                      cudf::mutable_column_view{output}.data<bool>(),
                      ordered_row_pairs{compare});
    auto const reference = cudf::test::fixed_width_column_wrapper<bool>{expected, stream, mr};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      reference, output, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
  };
  check(self.less<false>(cudf::nullate::NO{}, scale_observing_ordering{scale}),
        {false, true, false, false});
  check(self.less_equivalent<false>(cudf::nullate::NO{}, scale_observing_ordering{scale}),
        {true, true, false, true});
}
