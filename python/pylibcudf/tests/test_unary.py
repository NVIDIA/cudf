# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pylibcudf as plc


def test_bit_cast_shares_input_data():
    col = plc.Column.from_iterable_of_py([1, 2, 3])
    result = plc.unary.bit_cast(col, plc.DataType(plc.TypeId.UINT64))

    assert result.type().id() == plc.TypeId.UINT64
    assert col.data().ptr != 0
    assert result.data().ptr == col.data().ptr


def test_is_supported_cast():
    assert plc.unary.is_supported_cast(
        plc.DataType(plc.TypeId.INT8), plc.DataType(plc.TypeId.UINT64)
    )
    assert plc.unary.is_supported_cast(
        plc.DataType(plc.TypeId.DURATION_MILLISECONDS),
        plc.DataType(plc.TypeId.UINT64),
    )
    assert not plc.unary.is_supported_cast(
        plc.DataType(plc.TypeId.INT32), plc.DataType(plc.TypeId.TIMESTAMP_DAYS)
    )
    assert not plc.unary.is_supported_cast(
        plc.DataType(plc.TypeId.INT32), plc.DataType(plc.TypeId.STRING)
    )
