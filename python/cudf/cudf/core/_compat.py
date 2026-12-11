# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
from packaging import version

PANDAS_GE_31 = version.parse(pd.__version__) >= version.parse("3.1.0")
PYARROW_GE_26 = version.parse(pa.__version__) >= version.parse("26.0.0")


def uses_arrow_validity(dtype: object) -> bool:
    """Whether stored Arrow values use the physical null bitmap."""
    return PANDAS_GE_31 and isinstance(dtype, pd.ArrowDtype)


def distinguish_arrow_nan(dtype: object) -> bool:
    """Whether pandas preserves NaNs when creating new Arrow values."""
    return (
        uses_arrow_validity(dtype) and pd.options.future.distinguish_nan_and_na
    )


def uses_masked_float_validity(dtype: object) -> bool:
    """Whether stored pandas floating values use the physical null bitmap."""
    return PANDAS_GE_31 and isinstance(
        dtype, (pd.Float32Dtype, pd.Float64Dtype)
    )


def uses_float_validity(dtype: object) -> bool:
    return uses_masked_float_validity(dtype) or (
        PANDAS_GE_31
        and isinstance(dtype, pd.ArrowDtype)
        and pa.types.is_floating(dtype.pyarrow_dtype)
    )


def distinguish_masked_float_nan(dtype: object) -> bool:
    return (
        uses_masked_float_validity(dtype)
        and pd.options.future.distinguish_nan_and_na
    )
