# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pytest

import rmm
from rmm.pylibrmm.stream import Stream

import pylibcudf as plc


def test_bit_cast_shares_input_data():
    col = plc.Column.from_iterable_of_py([1, 2, 3])
    result = plc.unary.bit_cast(col, plc.DataType(plc.TypeId.UINT64))

    assert result.type().id() == plc.TypeId.UINT64
    assert col.data().ptr != 0
    assert result.data().ptr == col.data().ptr


def test_bit_cast_deprecated_stream_and_mr():
    col = plc.Column.from_iterable_of_py([1, 2, 3])
    dtype = plc.DataType(plc.TypeId.UINT64)
    message = "parameter of bit_cast is unused and deprecated"

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        plc.unary.bit_cast(col, dtype)
        plc.unary.bit_cast(col, dtype, stream=None, mr=None)

    with pytest.warns(FutureWarning, match=f"stream {message}"):
        plc.unary.bit_cast(col, dtype, stream=Stream())

    with pytest.warns(FutureWarning, match=f"mr {message}"):
        plc.unary.bit_cast(col, dtype, mr=rmm.mr.CudaMemoryResource())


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
