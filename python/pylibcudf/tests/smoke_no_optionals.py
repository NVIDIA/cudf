# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke test verifying pylibcudf imports and runs core ops without optional extras."""

import importlib.util

import pylibcudf as plc


def main() -> None:
    # rmm currently pulls numpy in transitively, so assert pyarrow (the primary
    # optional interop dependency) is absent in a bare pylibcudf wheel install.
    assert importlib.util.find_spec("pyarrow") is None, (
        "Unexpected optional dependency installed: pyarrow"
    )

    dt = plc.DataType(plc.TypeId.INT32)
    s = plc.Scalar.from_py(2, dt)
    col = plc.filling.sequence(
        4, plc.Scalar.from_py(0, dt), plc.Scalar.from_py(1, dt)
    )
    res = plc.binaryop.binary_operation(
        col, s, plc.binaryop.BinaryOperator.ADD, dt
    )
    tbl = plc.Table([col, res])
    assert tbl.num_columns() == 2
    assert tbl.num_rows() == 4


if __name__ == "__main__":
    main()
