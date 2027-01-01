# SPDX-FileCopyrightText: Copyright (c) 2018-2023, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

# Pandas NAType enforces a single instance exists at a time
# instantiating this class will yield the existing instance
# of pandas._libs.missing.NAType, id(cudf.NA) == id(pd.NA).
from pandas import NA, NaT

__all__ = ["NA", "NaT", "isna"]


def isna(obj: object) -> bool:
    """Detect missing values in a host scalar.

    Parameters
    ----------
    obj : scalar
        Python, NumPy, or pandas scalar to check.

    Returns
    -------
    bool
        True for missing values such as None, NaN, NA, or NaT.

    Raises
    ------
    TypeError
        If the input is not a scalar.

    Examples
    --------
    >>> cudf.isna(float("nan"))
    True
    >>> cudf.isna(0)
    False
    """
    # cudf.api.types.is_scalar also accepts Arrow and device scalars.
    if not pd.api.types.is_scalar(obj):  # noqa: TID251
        raise TypeError("cudf.isna only supports host scalar inputs")
    return pd.isna(obj)
