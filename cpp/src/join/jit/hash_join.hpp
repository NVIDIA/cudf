/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/join/hash_join_jit.hpp>

namespace cudf::detail {

// Experimental complete count/allocate/emit path, exposed only to tests and benchmarks.
[[nodiscard]] CUDF_EXPORT std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                                    std::unique_ptr<cuda::device_buffer<size_type>>>
block_local_join_jit(bool left_outer,
                     join_udf const& udf,
                     join_input const& left,
                     join_input const& right,
                     std::span<__int128_t const> key_bounds,
                     cuda::stream_ref stream,
                     memory_resources mr);

}  // namespace cudf::detail
