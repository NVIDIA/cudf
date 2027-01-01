/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/pch.cuh"
#include "join/jit/hash_join_kernel.cuh"

#pragma nv_hdrstop
#include <cudf/detail/kernel_instance.cuh>

extern "C" {
using left_filter_type  = CUDF_JOIN_LEFT_FILTER_TYPE;
using right_filter_type = CUDF_JOIN_RIGHT_FILTER_TYPE;
using predicate_type    = CUDF_JOIN_PREDICATE_TYPE;

__device__ left_filter_type __cudf_join_left_filter;
__device__ right_filter_type __cudf_join_right_filter;
__device__ predicate_type __cudf_join_predicate;

__global__ void __cudf_kernel(cudf::detail::jit_join_phase phase, cudf::detail::jit_join_args args)
{
  CUDF_KERNEL_INSTANCE::run(
    phase, args, __cudf_join_left_filter, __cudf_join_right_filter, __cudf_join_predicate);
}
}
