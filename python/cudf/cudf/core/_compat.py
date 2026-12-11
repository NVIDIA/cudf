# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
from packaging import version

PANDAS_GE_31 = version.parse(pd.__version__) >= version.parse("3.1.0")
PYARROW_GE_26 = version.parse(pa.__version__) >= version.parse("26.0.0")


def distinguish_arrow_nan(dtype: object) -> bool:
    """Whether pandas preserves valid NaNs in an Arrow extension array."""
    return (
        isinstance(dtype, pd.ArrowDtype)
        and PANDAS_GE_31
        and pd.options.future.distinguish_nan_and_na
    )
