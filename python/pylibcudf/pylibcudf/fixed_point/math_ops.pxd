# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pylibcudf.libcudf.fixed_point.math_ops cimport decimal_intermediate
from pylibcudf.libcudf.round cimport rounding_method
from pylibcudf.libcudf.types cimport error_policy

from pylibcudf.column cimport Column
from pylibcudf.scalar cimport Scalar
from pylibcudf.types cimport DataType

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource


cpdef Column divide_decimal(
    Column lhs,
    Column rhs,
    DataType output_type,
    error_policy policy,
    rounding_method round_method = *,
    decimal_intermediate intermediate = *,
    object stream = *,
    DeviceMemoryResource mr = *
)

cpdef Column divide_decimal_column_scalar(
    Column lhs,
    Scalar rhs,
    DataType output_type,
    error_policy policy,
    rounding_method round_method = *,
    decimal_intermediate intermediate = *,
    object stream = *,
    DeviceMemoryResource mr = *
)

cpdef Column divide_decimal_scalar_column(
    Scalar lhs,
    Column rhs,
    DataType output_type,
    error_policy policy,
    rounding_method round_method = *,
    decimal_intermediate intermediate = *,
    object stream = *,
    DeviceMemoryResource mr = *
)
