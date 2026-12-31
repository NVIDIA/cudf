/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "join_common_utils.cuh"
#include "join_common_utils.hpp"
#include "mixed_filter_join_common_utils.cuh"
#include "mixed_join_kernels_semi.cuh"

#include <cudf/ast/detail/expression_parser.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/cuco_helpers.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/preprocessed_table.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/join/join.hpp>
#include <cudf/join/mixed_join.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/mr/polymorphic_allocator.hpp>

#include <cuco/detail/utility/math.cuh>
#include <cuco/operator.hpp>
#include <cuco/types.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

#include <cstddef>
#include <memory>
#include <optional>

namespace cudf {
namespace detail {

namespace {

/**
 * @brief Marks the left rows with at least one right row satisfying both the equality and the
 * conditional predicates.
 *
 * The hash table and the other temporaries are released on return, before the caller allocates the
 * output indices.
 */
cuda::device_buffer<bool> compute_left_table_keep_mask(table_view const& left_equality,
                                                       table_view const& right_equality,
                                                       table_view const& left_conditional,
                                                       table_view const& right_conditional,
                                                       ast::expression const& binary_predicate,
                                                       null_equality compare_nulls,
                                                       cuda::stream_ref stream,
                                                       cudf::memory_resources mr)
{
  // If evaluating the expression may produce null outputs we create a nullable
  // output column and follow the null-supporting expression evaluation code
  // path.
  auto const has_nulls = cudf::nullate::DYNAMIC{
    cudf::has_nulls(left_equality) or cudf::has_nulls(right_equality) or
    binary_predicate.may_evaluate_null(left_conditional, right_conditional, stream)};

  auto const parser = ast::detail::expression_parser{
    binary_predicate, left_conditional, right_conditional, has_nulls, stream, mr.as_temporary()};
  CUDF_EXPECTS(parser.output_type().id() == type_id::BOOL8,
               "The expression must produce a boolean output.");

  // TODO: The non-conditional join impls start with a dictionary matching,
  // figure out what that is and what it's needed for (and if conditional joins
  // need to do the same).
  auto& left         = left_equality;
  auto& right        = right_equality;
  auto const temp_mr = mr.get_temporary_mr();
  auto left_view     = table_device_view::create(left, stream, mr.as_temporary());
  auto right_view    = table_device_view::create(right, stream, mr.as_temporary());
  auto left_conditional_view =
    table_device_view::create(left_conditional, stream, mr.as_temporary());
  auto right_conditional_view =
    table_device_view::create(right_conditional, stream, mr.as_temporary());

  auto const preprocessed_right =
    cudf::detail::row::equality::preprocessed_table::create(right, stream, mr.as_temporary());
  auto const preprocessed_left =
    cudf::detail::row::equality::preprocessed_table::create(left, stream, mr.as_temporary());
  auto const row_comparator =
    cudf::detail::row::equality::two_table_comparator{preprocessed_left, preprocessed_right};
  auto const equality_left = row_comparator.equal_to<false>(has_nulls, compare_nulls);

  // Create hash table containing all keys found in right table
  // TODO: To add support for nested columns we will need to flatten in many
  // places. However, this probably isn't worth adding any time soon since we
  // won't be able to support AST conditions for those types anyway.
  auto const right_nulls    = cudf::nullate::DYNAMIC{cudf::has_nulls(right)};
  auto const row_hash_right = cudf::detail::row::hash::row_hasher{preprocessed_right};

  // Since we may see multiple rows that are identical in the equality tables
  // but differ in the conditional tables, the equality comparator used for
  // insertion must account for both sets of tables. An alternative solution
  // would be to use a multimap, but that solution would store duplicates where
  // equality and conditional rows are equal, so this approach is preferable.
  // One way to make this solution even more efficient would be to only include
  // the columns of the conditional table that are used by the expression, but
  // that requires additional plumbing through the AST machinery and is out of
  // scope for now.
  auto const row_comparator_right =
    cudf::detail::row::equality::two_table_comparator{preprocessed_right, preprocessed_right};
  auto const equality_right_equality =
    row_comparator_right.equal_to<false>(right_nulls, compare_nulls);
  auto const preprocessed_right_condtional =
    cudf::detail::row::equality::preprocessed_table::create(
      right_conditional, stream, mr.as_temporary());
  auto const row_comparator_conditional_right = cudf::detail::row::equality::two_table_comparator{
    preprocessed_right_condtional, preprocessed_right_condtional};
  auto const right_conditional_nulls = cudf::nullate::DYNAMIC{cudf::has_nulls(right_conditional)};
  // `compare_nulls` governs the equality tables. This comparator only deduplicates identical
  // right conditional rows, so it must remain reflexive when those rows contain nulls. Treating
  // nulls as unequal would insert every otherwise identical null row into the linear-probing set.
  auto const equality_right_conditional =
    row_comparator_conditional_right.equal_to<false>(right_conditional_nulls, null_equality::EQUAL);

  hash_set_type row_set{{static_cast<std::size_t>(right.num_rows())},
                        cudf::detail::CUCO_DESIRED_LOAD_FACTOR,
                        cuco::empty_key{JoinNoMatch},
                        {equality_right_equality, equality_right_conditional},
                        {row_hash_right.device_hasher(right_nulls)},
                        {},
                        {},
                        rmm::mr::polymorphic_allocator<char>{temp_mr},
                        {stream.get()}};

  auto iter = cuda::counting_iterator<cudf::size_type>{0};

  // skip rows that are null here.
  if ((compare_nulls == null_equality::EQUAL) or (not nullable(right))) {
    row_set.insert_async(iter, iter + right.num_rows(), stream.get());
  } else {
    cuda::counting_iterator<cudf::size_type> stencil(0);
    auto const [row_bitmask, _] = cudf::detail::bitmask_and(right, stream, mr.as_temporary());
    row_is_valid pred{row_bitmask.data()};

    // insert valid rows
    row_set.insert_if_async(iter, iter + right.num_rows(), stencil, pred, stream.get());
  }

  detail::grid_1d const config(left.num_rows() * hash_set_type::cg_size, DEFAULT_JOIN_BLOCK_SIZE);
  auto const shmem_size_per_block =
    parser.shmem_per_thread *
    cuco::detail::int_div_ceil(config.num_threads_per_block, hash_set_type::cg_size);

  auto const row_hash  = cudf::detail::row::hash::row_hasher{preprocessed_left};
  auto const hash_left = row_hash.device_hasher(has_nulls);

  hash_set_ref_type const row_set_ref = row_set.ref(cuco::contains).rebind_hash_function(hash_left);

  // Vector used to indicate indices from the left table which are present in output
  auto left_table_keep_mask =
    cuda::device_buffer<bool>(stream, temp_mr, left.num_rows(), cuda::no_init);

  launch_mixed_join_semi(has_nulls,
                         *left_conditional_view,
                         *right_conditional_view,
                         *left_view,
                         *right_view,
                         equality_left,
                         row_set_ref,
                         cudf::device_span<bool>(left_table_keep_mask),
                         parser.device_expression_data,
                         config,
                         shmem_size_per_block,
                         stream);

  return left_table_keep_mask;
}

}  // anonymous namespace

std::unique_ptr<cuda::device_buffer<size_type>> mixed_join_semi(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls,
  join_kind join_type,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS((join_type != join_kind::INNER_JOIN) and (join_type != join_kind::LEFT_JOIN) and
                 (join_type != join_kind::FULL_JOIN),
               "Inner, left, and full joins should use mixed_join.");

  CUDF_EXPECTS(left_conditional.num_rows() == left_equality.num_rows(),
               "The left conditional and equality tables must have the same number of rows.");
  CUDF_EXPECTS(right_conditional.num_rows() == right_equality.num_rows(),
               "The right conditional and equality tables must have the same number of rows.");

  auto const right_num_rows{right_conditional.num_rows()};
  auto const left_num_rows{left_conditional.num_rows()};

  // We can immediately filter out cases where the right table is empty. In
  // some cases, we return all the rows of the left table with a corresponding
  // null index for the right table; in others, we return an empty output.
  if (right_num_rows == 0) {
    switch (join_type) {
      // Anti and semi return all the row indices from left
      // with a corresponding NULL from the right.
      case join_kind::LEFT_ANTI_JOIN:
        return get_trivial_left_join_indices(left_conditional, 0, stream, mr).first;
      // Inner and left semi joins return empty output because no matches can exist.
      case join_kind::LEFT_SEMI_JOIN:
        return std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr());
      default: CUDF_FAIL("Invalid join kind."); break;
    }
  } else if (left_num_rows == 0) {
    switch (join_type) {
      // Anti and semi joins both return empty sets.
      case join_kind::LEFT_ANTI_JOIN:
      case join_kind::LEFT_SEMI_JOIN:
        return std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr());
      default: CUDF_FAIL("Invalid join kind."); break;
    }
  }

  auto const left_table_keep_mask = compute_left_table_keep_mask(left_equality,
                                                                 right_equality,
                                                                 left_conditional,
                                                                 right_conditional,
                                                                 binary_predicate,
                                                                 compare_nulls,
                                                                 stream,
                                                                 mr.as_temporary());

  return gather_join_matches(
    left_table_keep_mask, join_type == join_kind::LEFT_SEMI_JOIN, stream, mr);
}

}  // namespace detail

std::unique_ptr<cuda::device_buffer<size_type>> mixed_left_semi_join(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::mixed_join_semi(left_equality,
                                 right_equality,
                                 left_conditional,
                                 right_conditional,
                                 binary_predicate,
                                 compare_nulls,
                                 join_kind::LEFT_SEMI_JOIN,
                                 stream,
                                 mr);
}

std::unique_ptr<cuda::device_buffer<size_type>> mixed_left_anti_join(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::mixed_join_semi(left_equality,
                                 right_equality,
                                 left_conditional,
                                 right_conditional,
                                 binary_predicate,
                                 compare_nulls,
                                 join_kind::LEFT_ANTI_JOIN,
                                 stream,
                                 mr);
}

}  // namespace cudf
