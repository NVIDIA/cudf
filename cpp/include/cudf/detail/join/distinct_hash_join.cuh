/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/row_operator/common_utils.cuh>
#include <cudf/detail/row_operator/preprocessed_table.cuh>
#include <cudf/hashing.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>

#include <cuco/extent.cuh>
#include <cuco/pair.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_set.cuh>
#include <cuco/storage.cuh>
#include <cuda/atomic>
#include <cuda/stream>

#include <cstddef>
#include <memory>
#include <utility>

namespace cudf::detail {

using cudf::detail::row::lhs_index_type;
using cudf::detail::row::rhs_index_type;

/**
 * @brief A custom comparator used for the right table insertion
 */
struct always_not_equal {
  __device__ constexpr bool operator()(
    cuco::pair<hash_value_type, rhs_index_type> const&,
    cuco::pair<hash_value_type, rhs_index_type> const&) const noexcept
  {
    // All right table keys are distinct thus `false` no matter what
    return false;
  }
};

/**
 * @brief A comparator adapter wrapping the two table comparator
 */
template <typename Equal>
struct comparator_adapter {
  comparator_adapter(Equal const& d_equal) : _d_equal{d_equal} {}

  __device__ constexpr auto operator()(
    cuco::pair<hash_value_type, lhs_index_type> const& lhs,
    cuco::pair<hash_value_type, rhs_index_type> const& rhs) const noexcept
  {
    if (lhs.first != rhs.first) { return false; }
    return _d_equal(lhs.second, rhs.second);
  }

 private:
  Equal _d_equal;
};

/**
 * @brief A comparator adapter wrapping the two table comparator
 */
template <typename Equal>
struct primitive_comparator_adapter {
  primitive_comparator_adapter(Equal const& d_equal) : _d_equal{d_equal} {}

  __device__ constexpr auto operator()(
    cuco::pair<hash_value_type, lhs_index_type> const& lhs,
    cuco::pair<hash_value_type, rhs_index_type> const& rhs) const noexcept
  {
    if (lhs.first != rhs.first) { return false; }
    return _d_equal(static_cast<size_type>(lhs.second), static_cast<size_type>(rhs.second));
  }

 private:
  Equal _d_equal;
};

/**
 * @brief Distinct hash join that builds a hash table with the right table on construction and
 * probes results in subsequent `*_join` member functions.
 *
 * This class enables the distinct hash join scheme that builds with the right table once and
 * probes with many left tables (possibly in parallel).
 */
class distinct_hash_join {
 public:
  distinct_hash_join()                                     = delete;
  ~distinct_hash_join()                                    = default;
  distinct_hash_join(distinct_hash_join const&)            = delete;
  distinct_hash_join(distinct_hash_join&&)                 = delete;
  distinct_hash_join& operator=(distinct_hash_join const&) = delete;
  distinct_hash_join& operator=(distinct_hash_join&&)      = delete;

  /**
   * @brief Hasher adapter used by distinct hash join
   */
  struct hasher {
    template <typename T>
    __device__ constexpr hash_value_type operator()(
      cuco::pair<hash_value_type, T> const& key) const noexcept
    {
      return key.first;
    }
  };

  /**
   * @brief Constructor that internally builds the hash table from the given `right` table.
   *
   * @throw cudf::logic_error if the number of columns in `right` table is 0.
   *
   * @param right The right table, from which the hash table is built
   * @param compare_nulls Controls whether null join-key values should match or not.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param mr Memory resources: the output resource backs the hash table and preprocessed right
   * table, which live as long as this object; the temporary resource backs construction scratch.
   */
  distinct_hash_join(cudf::table_view const& right,
                     cudf::null_equality compare_nulls,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr);

  /**
   * @copydoc distinct_hash_join(cudf::table_view const&, null_equality, cuda::stream_ref,
   * cudf::memory_resources)
   *
   * @param load_factor The hash table occupancy ratio in (0,1]. A value of 0.5 means 50% occupancy.
   */
  distinct_hash_join(cudf::table_view const& right,
                     cudf::null_equality compare_nulls,
                     double load_factor,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr);

  /**
   * @copydoc cudf::distinct_hash_join::inner_join
   */
  std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
            std::unique_ptr<rmm::device_uvector<size_type>>>
  inner_join(cudf::table_view const& left,
             cuda::stream_ref stream,
             cudf::memory_resources mr) const;

  /**
   * @copydoc cudf::distinct_hash_join::left_join
   */
  std::unique_ptr<rmm::device_uvector<size_type>> left_join(cudf::table_view const& left,
                                                            cuda::stream_ref stream,
                                                            cudf::memory_resources mr) const;

 private:
  using probing_scheme_type = cuco::linear_probing<1, hasher>;
  using cuco_storage_type   = cuco::storage<1>;

  /// Hash table type
  using hash_table_type = cuco::static_set<cuco::pair<hash_value_type, rhs_index_type>,
                                           cuco::extent<std::size_t>,
                                           cuda::thread_scope_device,
                                           always_not_equal,
                                           probing_scheme_type,
                                           rmm::mr::polymorphic_allocator<char>,
                                           cuco_storage_type>;

  bool _has_nested_columns;  ///< True if nested columns are present in right and left tables
  cudf::null_equality _nulls_equal;  ///< Whether to consider nulls as equal
  cudf::table_view _right;           ///< Input table to build the hash map
  cudf::memory_resources _mr;        ///< Resources backing this object's allocations
  std::shared_ptr<cudf::detail::row::equality::preprocessed_table>
    _preprocessed_right;        ///< Input table preprocssed for row operators
  hash_table_type _hash_table;  ///< Hash table built on `_right`
};
}  // namespace cudf::detail
