# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import operator

import cupy as cp
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from rmm.statistics import get_statistics, statistics

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.mark.parametrize(
    "expected",
    [
        pd.RangeIndex(1, 2, name="a"),
        pd.Index([1], dtype=np.int8, name="a"),
        pd.MultiIndex.from_arrays([[1]], names=["a"]),
    ],
)
@pytest.mark.parametrize("binop", [lambda df: df == df, lambda df: df - 1])
def test_dataframe_binop_preserves_column_metadata(expected, binop):
    df = cudf.DataFrame([1], columns=expected)
    result = binop(df).columns
    pd.testing.assert_index_equal(result, expected, exact=True)


def test_dataframe_series_dot():
    pser = pd.Series(range(2))
    gser = cudf.from_pandas(pser)

    expected = pser @ pser
    actual = gser @ gser

    assert_eq(expected, actual)
    # 1-D dot/matmul on Series produces a 0-D scalar; cudf must return a
    # numpy scalar (e.g. ``np.int64``) to match pandas, not a Python int.
    assert type(actual) is type(expected)

    pdf = pd.DataFrame([[1, 2], [3, 4]], columns=list("ab"))
    gdf = cudf.from_pandas(pdf)

    expected = pser @ pdf
    actual = gser @ gdf

    assert_eq(expected, actual)

    assert_exceptions_equal(
        lfunc=pdf.dot,
        rfunc=gdf.dot,
        lfunc_args_and_kwargs=([pser], {}),
        rfunc_args_and_kwargs=([gser], {}),
    )

    assert_exceptions_equal(
        lfunc=pdf.dot,
        rfunc=gdf.dot,
        lfunc_args_and_kwargs=([pdf], {}),
        rfunc_args_and_kwargs=([gdf], {}),
    )

    pser = pd.Series(range(2), index=["a", "k"])
    gser = cudf.from_pandas(pser)

    pdf = pd.DataFrame([[1, 2], [3, 4]], columns=list("ab"), index=["a", "k"])
    gdf = cudf.from_pandas(pdf)

    expected = pser @ pdf
    actual = gser @ gdf

    assert_eq(expected, actual)

    actual = gdf @ [2, 3]
    expected = pdf @ [2, 3]

    assert_eq(expected, actual)

    actual = pser @ [12, 13]
    expected = gser @ [12, 13]

    assert_eq(expected, actual)


def test_dataframe_binop_with_datetime_index():
    rng = np.random.default_rng(seed=0)
    df = pd.DataFrame(
        rng.random(size=(2, 2)),
        columns=pd.Index(["2000-01-03", "2000-01-04"], dtype="datetime64[ns]"),
    )
    ser = pd.Series(
        rng.random(2),
        index=pd.Index(
            [
                "2000-01-04",
                "2000-01-03",
            ],
            dtype="datetime64[ns]",
        ),
    )
    gdf = cudf.from_pandas(df)
    gser = cudf.from_pandas(ser)
    expected = df - ser
    got = gdf - gser
    assert_eq(expected, got)


def test_dataframe_binop_and_where():
    rng = np.random.default_rng(seed=0)
    df = pd.DataFrame(rng.random(size=(2, 2)), columns=pd.Index([True, False]))
    gdf = cudf.from_pandas(df)

    expected = df > 1
    got = gdf > 1

    assert_eq(expected, got)

    expected = df[df > 1]
    got = gdf[gdf > 1]

    assert_eq(expected, got)


def test_dataframe_binop_with_mixed_string_types():
    rng = np.random.default_rng(seed=0)
    df1 = pd.DataFrame(rng.random(size=(3, 3)), columns=pd.Index([0, 1, 2]))
    df2 = pd.DataFrame(
        rng.random(size=(6, 6)),
        columns=pd.Index([0, 1, 2, "VhDoHxRaqt", "X0NNHBIPfA", "5FbhPtS0D1"]),
    )
    gdf1 = cudf.from_pandas(df1)
    gdf2 = cudf.from_pandas(df2)

    expected = df2 + df1
    got = gdf2 + gdf1

    assert_eq(expected, got)


def test_dataframe_binop_with_mixed_date_types():
    rng = np.random.default_rng(seed=0)
    df = pd.DataFrame(
        rng.random(size=(2, 2)),
        columns=pd.Index(["2000-01-03", "2000-01-04"], dtype="datetime64[ns]"),
    )
    ser = pd.Series(rng.random(size=3), index=[0, 1, 2])
    gdf = cudf.from_pandas(df)
    gser = cudf.from_pandas(ser)
    expected = df - ser
    got = gdf - gser
    assert_eq(expected, got)


@pytest.mark.parametrize(
    "df1",
    [
        pd.DataFrame({"a": [10, 11, 12]}, index=["a", "b", "z"]),
        pd.DataFrame({"z": ["a"]}),
        pd.DataFrame({"a": [], "b": []}),
    ],
)
@pytest.mark.parametrize(
    "df2",
    [
        pd.DataFrame(),
        pd.DataFrame({"a": ["a", "a", "c", "z", "A"], "z": [1, 2, 3, 4, 5]}),
    ],
)
def test_dataframe_error_equality(df1, df2, comparison_op):
    gdf1 = cudf.from_pandas(df1)
    gdf2 = cudf.from_pandas(df2)

    assert_exceptions_equal(
        comparison_op, comparison_op, ([df1, df2],), ([gdf1, gdf2],)
    )


@pytest.mark.parametrize(
    "other",
    [
        1.0,
        pd.Series([1.0]),
        pd.Series([1.0, 2.0]),
        pd.Series([1.0, 2.0, 3.0]),
        pd.Series([1.0], index=["x"]),
        pd.Series([1.0, 2.0], index=["x", "y"]),
        pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"]),
        pd.DataFrame({"x": [1.0]}),
        pd.DataFrame({"x": [1.0], "y": [2.0]}),
        pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]}),
    ],
)
def test_arithmetic_binops_df(arithmetic_op, other):
    # Avoid 1**NA cases: https://github.com/pandas-dev/pandas/issues/29997
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    pdf[pdf == 1.0] = 2
    gdf[gdf == 1.0] = 2
    try:
        d = arithmetic_op(pdf, other)
    except Exception:
        if isinstance(other, (pd.Series, pd.DataFrame)):
            cudf_other = cudf.from_pandas(other)

        # that returns before we enter this try-except.
        assert_exceptions_equal(
            lfunc=arithmetic_op,
            rfunc=arithmetic_op,
            lfunc_args_and_kwargs=([pdf, other], {}),
            rfunc_args_and_kwargs=([gdf, cudf_other], {}),
        )
    else:
        if isinstance(other, (pd.Series, pd.DataFrame)):
            other = cudf.from_pandas(other)
        g = arithmetic_op(gdf, other)
        assert_eq(d, g)


@pytest.mark.parametrize(
    "other",
    [
        1.0,
        pd.Series([1.0, 2.0], index=["x", "y"]),
        pd.DataFrame({"x": [1.0]}),
        pd.DataFrame({"x": [1.0], "y": [2.0]}),
        pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]}),
    ],
)
def test_comparison_binops_df(comparison_op, other):
    # Avoid 1**NA cases: https://github.com/pandas-dev/pandas/issues/29997
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    pdf[pdf == 1.0] = 2
    gdf[gdf == 1.0] = 2
    try:
        d = comparison_op(pdf, other)
    except Exception:
        if isinstance(other, (pd.Series, pd.DataFrame)):
            cudf_other = cudf.from_pandas(other)

        # that returns before we enter this try-except.
        assert_exceptions_equal(
            lfunc=comparison_op,
            rfunc=comparison_op,
            lfunc_args_and_kwargs=([pdf, other], {}),
            rfunc_args_and_kwargs=([gdf, cudf_other], {}),
        )
    else:
        if isinstance(other, (pd.Series, pd.DataFrame)):
            other = cudf.from_pandas(other)
        g = comparison_op(gdf, other)
        assert_eq(d, g)


@pytest.mark.parametrize(
    "other",
    [
        pd.Series([1.0]),
        pd.Series([1.0, 2.0]),
        pd.Series([1.0, 2.0, 3.0]),
        pd.Series([1.0], index=["x"]),
        pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"]),
    ],
)
def test_comparison_binops_df_reindexing(request, comparison_op, other):
    # Avoid 1**NA cases: https://github.com/pandas-dev/pandas/issues/29997
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    pdf[pdf == 1.0] = 2
    gdf[gdf == 1.0] = 2
    try:
        d = comparison_op(pdf, other)
    except Exception:
        if isinstance(other, (pd.Series, pd.DataFrame)):
            cudf_other = cudf.from_pandas(other)

        # that returns before we enter this try-except.
        assert_exceptions_equal(
            lfunc=comparison_op,
            rfunc=comparison_op,
            lfunc_args_and_kwargs=([pdf, other], {}),
            rfunc_args_and_kwargs=([gdf, cudf_other], {}),
        )
    else:
        request.applymarker(
            pytest.mark.xfail(
                condition=pdf.columns.difference(other.index).size > 0,
                reason="""
                Currently we will not match pandas for equality/inequality
                operators when there are columns that exist in a Series but not
                the DataFrame because pandas returns True/False values whereas
                we return NA. However, this reindexing is deprecated in pandas
                so we opt not to add support. This test should start passing
                once pandas removes the deprecated behavior in 2.0.  When that
                happens, this test can be merged with the two tests above into
                a single test with common parameters.
                """,
            )
        )

        if isinstance(other, (pd.Series, pd.DataFrame)):
            other = cudf.from_pandas(other)
        g = comparison_op(gdf, other)
        assert_eq(d, g)


def test_binops_df_invalid():
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    with pytest.raises(TypeError):
        gdf + np.array([1, 2])


def test_bitwise_binops_df(bitwise_op):
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    d = bitwise_op(pdf, pdf + 1)
    g = bitwise_op(gdf, gdf + 1)
    assert_eq(d, g)


def test_binops_series(binary_op):
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    pdf = pdf + 1.0
    gdf = gdf + 1.0
    d = binary_op(pdf.x, pdf.y)
    g = binary_op(gdf.x, gdf.y)
    assert_eq(d, g)


def test_bitwise_binops_series(bitwise_op):
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    d = bitwise_op(pdf.x, pdf.y + 1)
    g = bitwise_op(gdf.x, gdf.y + 1)
    assert_eq(d, g)


@pytest.mark.parametrize("unaryop", [operator.neg, operator.inv, operator.abs])
@pytest.mark.parametrize(
    "col_name,assign_col_name", [(None, False), (None, True), ("abc", True)]
)
def test_unaryops_df(unaryop, col_name, assign_col_name):
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    if assign_col_name:
        pdf.columns.name = col_name
    gdf = cudf.from_pandas(pdf)
    d = unaryop(pdf - 5)
    g = unaryop(gdf - 5)
    assert_eq(d, g)


def test_df_abs():
    rng = np.random.default_rng(seed=0)
    disturbance = pd.Series(rng.random(10))
    pdf = pd.DataFrame({"x": range(10), "y": range(10)})
    pdf = pdf - 5 + disturbance
    d = np.abs(pdf)
    g = cudf.from_pandas(pdf).abs()
    assert_eq(d, g)


def test_scale_df():
    gdf = cudf.DataFrame({"x": range(10), "y": range(10)})
    got = (gdf - 5).scale()
    expect = cudf.DataFrame(
        {"x": np.linspace(0.0, 1.0, 10), "y": np.linspace(0.0, 1.0, 10)}
    )
    assert_eq(expect, got)


@pytest.mark.parametrize(
    "psr",
    [
        pd.Series([4, 2, 3]),
        pd.Series([4, 2, 3], index=["a", "b", "c"]),
        pd.Series([4, 2, 3], index=["a", "b", "d"]),
        pd.Series([4, 2], index=["a", "b"]),
        pd.Series([4, 2, 3]),
        pd.Series([4, 2, 3, 4, 5], index=["a", "b", "d", "0", "12"]),
    ],
)
@pytest.mark.parametrize("colnames", [["a", "b", "c"], [0, 1, 2]])
def test_df_sr_binop(psr, colnames, binary_op):
    data = [[3.0, 2.0, 5.0], [3.0, None, 5.0], [6.0, 7.0, np.nan]]
    data = dict(zip(colnames, data, strict=True))

    gsr = cudf.Series(psr).astype("Float64")

    gdf = cudf.DataFrame(data).astype("Float64")
    pdf = gdf.to_pandas()

    psr = gsr.to_pandas()

    try:
        expect = binary_op(pdf, psr)
    except ValueError:
        with pytest.raises(ValueError):
            binary_op(gdf, gsr)
        with pytest.raises(ValueError):
            binary_op(psr, pdf)
        with pytest.raises(ValueError):
            binary_op(gsr, gdf)
    else:
        got = binary_op(gdf, gsr)
        assert_eq(expect, got)

        expect = binary_op(psr, pdf)
        got = binary_op(gsr, gdf)
        assert_eq(expect, got)


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="Column-wise extension-array dispatch starts in pandas 3.1",
)
@pytest.mark.parametrize(
    "left_dtype", ["float32", "Float32", "float64", "Float64"]
)
@pytest.mark.parametrize(
    "right_dtype",
    [
        "Float64",
        "Int64",
        pd.ArrowDtype(pa.int64()),
        pd.ArrowDtype(pa.float32()),
    ],
)
@pytest.mark.parametrize("values", [[5, None], [5, 0], [5, 2]])
@pytest.mark.parametrize("op", [operator.add, operator.mul, operator.pow])
@pytest.mark.parametrize("labels", [["a", "b"], ["a", "c"]])
def test_dataframe_series_nullable_column_alignment(
    left_dtype, right_dtype, values, op, labels
):
    pdf = pd.DataFrame(
        {"a": [1.0, 2.0], "b": [3.0, 4.0]},
        index=pd.Index(["row_a", "row_b"], name="rows"),
        dtype=left_dtype,
    )
    psr = pd.Series(values, index=labels, dtype=right_dtype)

    expected = op(pdf, psr)
    result = op(cudf.from_pandas(pdf), cudf.from_pandas(psr))

    assert_eq(expected, result)


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.mul,
        operator.floordiv,
        operator.truediv,
        operator.mod,
        operator.pow,
        # comparison ops will temporarily XFAIL
        # see PR  https://github.com/NVIDIA/cudf/pull/7491
        pytest.param(operator.eq, marks=pytest.mark.xfail),
        pytest.param(operator.lt, marks=pytest.mark.xfail),
        pytest.param(operator.le, marks=pytest.mark.xfail),
        pytest.param(operator.gt, marks=pytest.mark.xfail),
        pytest.param(operator.ge, marks=pytest.mark.xfail),
        pytest.param(operator.ne, marks=pytest.mark.xfail),
    ],
)
def test_df_sr_binop_col_order(op):
    colnames = [0, 1, 2]
    data = [[0, 2, 5], [3, None, 5], [6, 7, np.nan]]
    data = dict(zip(colnames, data, strict=True))

    gdf = cudf.DataFrame(data)
    pdf = pd.DataFrame.from_dict(data)

    gsr = cudf.Series([1, 2, 3, 4, 5], index=["a", "b", "d", "0", "12"])
    psr = gsr.to_pandas()

    expect = op(pdf, psr).astype("float")
    out = op(gdf, gsr).astype("float")
    got = out[expect.columns]

    assert_eq(expect, got)


def test_different_shapes_and_columns(arithmetic_op):
    # Empty frame on the right side
    pd_frame = arithmetic_op(pd.DataFrame({"x": [1, 2]}), pd.DataFrame({}))
    cd_frame = arithmetic_op(cudf.DataFrame({"x": [1, 2]}), cudf.DataFrame({}))
    assert_eq(cd_frame, pd_frame)

    # Empty frame on the left side
    pd_frame = pd.DataFrame({}) + pd.DataFrame({"x": [1, 2]})
    cd_frame = cudf.DataFrame({}) + cudf.DataFrame({"x": [1, 2]})
    assert_eq(cd_frame, pd_frame)

    # Note: the below rely on a discrepancy between cudf and pandas
    # While pandas inserts columns in alphabetical order, cudf inserts in the
    # order of whichever column comes first. So the following code will not
    # work if the names of columns are reversed i.e. ('y', 'x') != ('x', 'y')

    # More rows on the left side
    pd_frame = pd.DataFrame({"x": [1, 2, 3]}) + pd.DataFrame({"y": [1, 2]})
    cd_frame = cudf.DataFrame({"x": [1, 2, 3]}) + cudf.DataFrame({"y": [1, 2]})
    assert_eq(cd_frame, pd_frame)

    # More rows on the right side
    pd_frame = pd.DataFrame({"x": [1, 2]}) + pd.DataFrame({"y": [1, 2, 3]})
    cd_frame = cudf.DataFrame({"x": [1, 2]}) + cudf.DataFrame({"y": [1, 2, 3]})
    assert_eq(cd_frame, pd_frame)


def test_different_shapes_and_same_columns(arithmetic_op):
    pd_frame = arithmetic_op(
        pd.DataFrame({"x": [1, 2]}), pd.DataFrame({"x": [1, 2, 3]})
    )
    cd_frame = arithmetic_op(
        cudf.DataFrame({"x": [1, 2]}), cudf.DataFrame({"x": [1, 2, 3]})
    )
    # cast x as float64 so it matches pandas dtype
    cd_frame["x"] = cd_frame["x"].astype(np.float64)
    assert_eq(cd_frame, pd_frame)


def test_different_shapes_and_columns_with_unaligned_indices(
    request, arithmetic_op
):
    if arithmetic_op is operator.pow:
        # Outside pandas-compatible mode, aligning the unaligned indices keeps
        # the integer operands (with nulls), and cudf's INT_POW computes in
        # int64 and overflows where pandas computes float pow
        msg = "int64 INT_POW overflows where pandas computes float pow"
        request.applymarker(pytest.mark.xfail(reason=msg))

    # Test with a RangeIndex
    pdf1 = pd.DataFrame({"x": [4, 3, 2, 1], "y": [7, 3, 8, 6]})
    # Test with an Index
    pdf2 = pd.DataFrame(
        {"x": [1, 2, 3, 7], "y": [4, 5, 6, 7]}, index=[0, 1, 3, 4]
    )
    # Test with an Index in a different order
    pdf3 = pd.DataFrame(
        {"x": [4, 5, 6, 7], "y": [1, 2, 3, 7], "z": [0, 5, 3, 7]},
        index=[0, 3, 5, 3],
    )
    gdf1 = cudf.DataFrame(pdf1)
    gdf2 = cudf.DataFrame(pdf2)
    gdf3 = cudf.DataFrame(pdf3)

    pd_frame = arithmetic_op(arithmetic_op(pdf1, pdf2), pdf3)
    cd_frame = arithmetic_op(arithmetic_op(gdf1, gdf2), gdf3)
    # cast x and y as float64 so it matches pandas dtype
    cd_frame["x"] = cd_frame["x"].astype(np.float64)
    cd_frame["y"] = cd_frame["y"].astype(np.float64)

    # Sort both frames by index and then by all columns to ensure consistent ordering
    pd_sorted = pd_frame.sort_index().sort_values(list(pd_frame.columns))
    cd_sorted = cd_frame.sort_index().sort_values(list(cd_frame.columns))
    assert_eq(cd_sorted, pd_sorted)

    pdf1 = pd.DataFrame({"x": [1, 1]}, index=["a", "a"])
    pdf2 = pd.DataFrame({"x": [2]}, index=["a"])
    gdf1 = cudf.DataFrame(pdf1)
    gdf2 = cudf.DataFrame(pdf2)
    pd_frame = arithmetic_op(pdf1, pdf2)
    cd_frame = arithmetic_op(gdf1, gdf2)

    # Sort both frames consistently for comparison
    pd_sorted = pd_frame.sort_index().sort_values(list(pd_frame.columns))
    cd_sorted = cd_frame.sort_index().sort_values(list(cd_frame.columns))
    assert_eq(pd_sorted, cd_sorted)


@pytest.mark.parametrize(
    "pdf2",
    [
        pd.DataFrame({"a": [3, 2, 1]}, index=[3, 2, 1]),
        pd.DataFrame([3, 2]),
    ],
)
def test_df_different_index_shape(pdf2, comparison_op):
    df1 = cudf.DataFrame([1, 2, 3], index=[1, 2, 3])

    pdf1 = df1.to_pandas()
    df2 = cudf.DataFrame(pdf2)

    assert_exceptions_equal(
        lfunc=comparison_op,
        rfunc=comparison_op,
        lfunc_args_and_kwargs=([pdf1, pdf2],),
        rfunc_args_and_kwargs=([df1, df2],),
    )


@pytest.mark.parametrize("nulls", ["none", "some"])
@pytest.mark.parametrize("fill_value", [None, 27])
@pytest.mark.parametrize("other", ["df", "scalar"])
def test_operator_func_dataframe(
    arithmetic_op_method, nulls, fill_value, other
):
    num_rows = 100
    num_cols = 3

    def gen_df():
        rng = np.random.default_rng(seed=0)
        data = rng.random((num_rows, num_cols)) * 10000
        if nulls == "some":
            data.ravel()[
                rng.choice(
                    num_rows * num_cols,
                    size=int(num_rows * num_cols / 2),
                    replace=False,
                )
            ] = np.nan
        return pd.DataFrame(data, columns=["A", "B", "C"])

    pdf1 = gen_df()
    pdf2 = gen_df() if other == "df" else 59.0
    gdf1 = cudf.DataFrame(pdf1)
    gdf2 = cudf.DataFrame(pdf2) if other == "df" else 59.0

    got = getattr(gdf1, arithmetic_op_method)(gdf2, fill_value=fill_value)
    expect = getattr(pdf1, arithmetic_op_method)(pdf2, fill_value=fill_value)[
        list(got._data)
    ]

    assert_eq(expect, got)


@pytest.mark.parametrize("nulls", ["none", "some"])
@pytest.mark.parametrize("other", ["df", "scalar"])
def test_logical_operator_func_dataframe(comparison_op_method, nulls, other):
    num_rows = 100
    num_cols = 3

    def gen_df():
        rng = np.random.default_rng(seed=0)
        data = rng.random((num_rows, num_cols)) * 10000
        if nulls == "some":
            data.ravel()[
                rng.choice(
                    num_rows * num_cols,
                    size=int(num_rows * num_cols / 2),
                    replace=False,
                )
            ] = np.nan
        return pd.DataFrame(data, columns=["A", "B", "C"])

    pdf1 = gen_df()
    pdf2 = gen_df() if other == "df" else 59.0
    gdf1 = cudf.DataFrame(pdf1, nan_as_null=False)
    gdf2 = cudf.DataFrame(pdf2, nan_as_null=False) if other == "df" else 59.0

    got = getattr(gdf1, comparison_op_method)(gdf2)
    expect = getattr(pdf1, comparison_op_method)(pdf2)[list(got._data)]

    assert_eq(expect, got)


@pytest.mark.parametrize("data", [None, [-9, 7], [12, 18]])
@pytest.mark.parametrize("scalar", [1, 3, 12, np.nan])
def test_empty_column(binary_op, data, scalar):
    pdf = pd.DataFrame(columns=["a", "b"])
    if data is not None:
        pdf["a"] = data

    gdf = cudf.DataFrame(pdf)
    got = binary_op(gdf, scalar)
    expected = binary_op(pdf, scalar)

    if data is not None:
        expected = expected.fillna(None)
    # pandas can still hold an all NA columns with object dtype,
    # cuDF cannot, and uses StringDtype instead.
    assert_eq(expected, got, check_dtype=False)


DOT_OTHER_FACTORIES = [
    lambda: cudf.DataFrame([[9, 10], [11, 12], [13, 14], [15, 16]]),
    lambda: cudf.DataFrame(
        [[9.4, 10.5], [11.6, 12.7], [13.8, 14.9], [15.1, 16.2]]
    ),
    lambda: cudf.Series([5, 6, 7, 8]),
    lambda: cudf.Series([5.6, 6.7, 7.8, 8.9]),
    lambda: np.array([5, 6, 7, 8]),
    # rapids-pre-commit-hooks: disable-next-line
    lambda: [25.5, 26.6, 27.7, 28.8],
]


@pytest.mark.parametrize(
    "df",
    [
        lambda: cudf.DataFrame(
            [[1, 2, 3, 4], [5, 6, 7, 8], [10, 11, 12, 13], [14, 15, 16, 17]]
        ),
        lambda: cudf.DataFrame(
            [
                [1.2, 2.3, 3.4, 4.5],
                [5.6, 6.7, 7.8, 8.9],
                [7.43, 4.2, 23.2, 23.2],
                [9.1, 2.4, 4.5, 65.34],
            ]
        ),
        lambda: cudf.Series([14, 15, 16, 17]),
        lambda: cudf.Series([14.15, 15.16, 16.17, 17.18]),
    ],
)
def test_binops_dot(df):
    df = df()
    pdf = df.to_pandas()

    for other_factory in DOT_OTHER_FACTORIES:
        other = other_factory()
        host_other = (
            other.to_pandas() if hasattr(other, "to_pandas") else other
        )

        expected = pdf @ host_other
        got = df @ other

        assert_eq(expected, got)


def test_binop_dot_preserve_index():
    ser = cudf.Series(range(2), index=["A", "B"])
    df = cudf.DataFrame(np.eye(2), columns=["A", "B"], index=["A", "B"])
    result = ser @ df
    expected = ser.to_pandas() @ df.to_pandas()
    assert_eq(result, expected)


@pytest.mark.parametrize("dtype", ["Float32", "Int16", "float[pyarrow]"])
@pytest.mark.parametrize("lhs_type", ["DataFrame", "Series"])
def test_binop_dot_nullable_extension_dtype(dtype, lhs_type):
    cols = ["a", "b"]
    lhs = pd.DataFrame([[1, 2], [3, 4], [5, 6]], columns=cols, dtype="int32")
    if lhs_type == "Series":
        lhs = pd.Series([1, 2], index=cols, dtype="int32")
    rhs = pd.DataFrame([[1, 0], [0, 1]], index=cols, dtype=dtype)

    expected = lhs.dot(rhs)
    result = cudf.from_pandas(lhs).dot(cudf.from_pandas(rhs))

    assert_eq(result, expected)


def test_binop_dot_nullable_extension_dtype_vector():
    # pandas returns an object result for a DataFrame, so compare the values.
    pdf = pd.DataFrame({"a": pd.Series([1, 2], dtype="Int32"), "b": [3, 4]})
    vector = np.array([1, 1])

    result = cudf.from_pandas(pdf).dot(vector)
    assert result.to_pandas().tolist() == pdf.dot(vector).tolist()
    assert_eq(cudf.from_pandas(pdf["a"]).dot(vector), pdf["a"].dot(vector))


@pytest.mark.parametrize("other_type", ["DataFrame", "Series"])
def test_binop_dot_nullable_extension_dtype_with_nulls_not_supported(
    other_type,
):
    df = cudf.DataFrame([[1, 2], [3, 4]], columns=["a", "b"], dtype="int32")
    if other_type == "DataFrame":
        other = cudf.DataFrame(
            [[1, None], [0, 1]], index=["a", "b"], dtype="Int32"
        )
    else:
        other = cudf.Series([1, None], index=["a", "b"], dtype="Int32")
    with pytest.raises(NotImplementedError, match="nullable extension"):
        df.dot(other)


@pytest.mark.parametrize("method", ["add", "rsub"])
@pytest.mark.parametrize("width", [0, 8])
def test_dataframe_broadcast_device_scalar_once(monkeypatch, method, width):
    expected = pd.DataFrame(
        np.arange(3 * width, dtype="int16").reshape(3, width)
    )
    actual = cudf.from_pandas(expected)
    device = cp.array(2, dtype="int16")
    asnumpy = cp.asnumpy
    copies = 0

    def counted(value, *args, **kwargs):
        nonlocal copies
        if value is device:
            copies += 1
        return asnumpy(value, *args, **kwargs)

    monkeypatch.setattr(cp, "asnumpy", counted)
    result = getattr(actual, method)(device)
    assert copies == int(width > 0)
    assert_eq(getattr(expected, method)(np.int16(2)), result)


@pytest.mark.parametrize("cls", [cudf.Series, cudf.DataFrame])
def test_binops_masked_zero_dimensional_array(cls):
    obj = cls([10])
    with pytest.raises(NotImplementedError, match="Masked scalar"):
        obj.add(np.ma.array(2, mask=True))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (pd.ArrowDtype(pa.bool_()), "Int64"),
        (pd.ArrowDtype(pa.int64()), "boolean"),
        ("boolean", pd.ArrowDtype(pa.int64())),
        ("Int64", pd.ArrowDtype(pa.bool_())),
    ],
)
@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.pow,
    ],
)
@pytest.mark.parametrize("labels", [["a", "b"], ["b", "c"]])
def test_dataframe_series_arrow_boolean_arithmetic_raises(
    left_dtype, right_dtype, op, labels
):
    left_is_bool = cudf.dtype(left_dtype).kind == "b"
    right_is_bool = cudf.dtype(right_dtype).kind == "b"
    values = [True, False, None] if left_is_bool else [1, 0, None]
    pdf = pd.DataFrame(
        {name: pd.Series(values, dtype=left_dtype) for name in "ab"}
    )
    psr = pd.Series(
        [True if right_is_bool else 1, None], index=labels, dtype=right_dtype
    )
    with pytest.raises(TypeError):
        op(pdf, psr)
    with pytest.raises(TypeError):
        op(cudf.from_pandas(pdf), cudf.from_pandas(psr))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("left_dtype", ["int64", "Int64"])
@pytest.mark.parametrize("labels", [["a", "b"], ["b", "c"]])
@pytest.mark.parametrize(
    "op", [operator.add, operator.mul, operator.floordiv, operator.pow]
)
def test_dataframe_series_boolean_arithmetic(left_dtype, labels, op):
    pdf = pd.DataFrame({"a": [1, 0, 2], "b": [1, 0, 2]}, dtype=left_dtype)
    psr = pd.Series([True, None], index=labels, dtype="boolean")
    expected = op(pdf, psr)
    actual = op(cudf.from_pandas(pdf), cudf.from_pandas(psr))
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize(
    "op", [operator.sub, operator.truediv, operator.floordiv, operator.pow]
)
def test_dataframe_series_boolean_unsupported_arithmetic(op):
    pdf = pd.DataFrame({"a": [True, False, None]}, dtype="boolean")
    psr = pd.Series([True], index=["a"], dtype="boolean")
    with pytest.raises((TypeError, NotImplementedError)) as expected:
        op(pdf, psr)
    with pytest.raises(type(expected.value)):
        op(cudf.from_pandas(pdf), cudf.from_pandas(psr))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable Series broadcast"
)
@pytest.mark.parametrize("nullable", [False, True])
def test_frame_series_broadcast_memory(nullable):
    dtype = "Int64" if nullable else "float64"
    values = np.arange(16384, dtype="int64")
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({i: values for i in range(32)}, dtype=dtype)
        other = cudf.Series(range(32), dtype=dtype, index=frame.columns)
        with statistics():
            result = (
                frame + other if nullable else frame.add(other, fill_value=0)
            )
            counts = get_statistics()
        # Temporary GPU columns should not occupy another entire result frame.
        assert counts.peak_bytes - counts.current_bytes < values.nbytes * 4
        if not nullable:
            operands, _, _ = frame._make_operands_and_index_for_binop(
                other, "__add__", fill_value=0
            )
            assert all(
                np.isscalar(right) for _, right, _, _ in operands.values()
            )
        assert result.iloc[-1, -1] == values[-1] + 31


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize(
    "op", [operator.and_, operator.or_, operator.xor, operator.eq, operator.ne]
)
@pytest.mark.parametrize("value", [None, True, False])
def test_arrow_boolean_series_broadcast(op, value):
    frame = pd.DataFrame({"a": [True, False, None]}, dtype="bool[pyarrow]")
    series = pd.Series([value], index=frame.columns, dtype="bool[pyarrow]")
    assert_eq(
        op(cudf.from_pandas(frame), cudf.from_pandas(series)),
        op(frame, series),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
def test_integer_frame_boolean_series_broadcast(op):
    frame = pd.DataFrame({"a": [1, 0, 2]})
    series = pd.Series([True], index=frame.columns, dtype="boolean")
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(
            op(cudf.from_pandas(frame), cudf.from_pandas(series)),
            op(frame, series),
        )


@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "UInt8"])
def test_native_integer_frame_boolean_series_broadcast(op, dtype):
    values = [2, 3, 0] if dtype == "int64" else [2, None, 0]
    frame = pd.DataFrame({"a": values}, dtype=dtype)
    series = pd.Series(True, index=frame.columns, dtype="boolean")
    actual = op(cudf.from_pandas(frame), cudf.from_pandas(series))
    assert_eq(actual, op(frame, 1))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
def test_empty_broadcast_unused_fill():
    frame = pd.DataFrame({"a": []}, dtype="Float64")
    series = pd.Series([None], index=frame.columns, dtype="Int64")
    actual = cudf.from_pandas(frame).add(
        cudf.from_pandas(series), fill_value=0.5
    )
    assert_eq(actual, frame.add(series, fill_value=0.5))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("missing_left", [False, True])
def test_broadcast_fill_before_promotion(missing_left):
    frame = pd.DataFrame(
        {"a": [None, 1]}, dtype="Int64" if missing_left else "Float64"
    )
    series = pd.Series(
        [2.0 if missing_left else None],
        index=frame.columns,
        dtype="Float64" if missing_left else "Int64",
    )
    for lhs, rhs in [
        (frame, series),
        (cudf.from_pandas(frame), cudf.from_pandas(series)),
    ]:
        with pytest.raises(TypeError):
            lhs.add(rhs, fill_value=0.5)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv"])
@pytest.mark.parametrize("width", [8, 64])
def test_arrow_broadcast_division_overflow(op, width):
    dtype = f"int{width}[pyarrow]"
    minimum = -(2 ** (width - 1))
    left, right = (minimum, -1) if op == "floordiv" else (-1, minimum)
    frame = pd.DataFrame({"a": [left]}, dtype=dtype)
    series = pd.Series([right], index=frame.columns, dtype=dtype)
    for lhs, rhs in [
        (frame, series),
        (cudf.from_pandas(frame), cudf.from_pandas(series)),
    ]:
        with pytest.raises(pa.ArrowInvalid):
            getattr(lhs, op)(rhs)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv"])
def test_arrow_broadcast_division_shared_nulls(op):
    frame = pd.DataFrame({"a": [None]}, dtype="int64[pyarrow]")
    series = pd.Series([None], index=frame.columns, dtype="int64[pyarrow]")
    expected = getattr(frame, op)(series, fill_value=0)
    actual = getattr(cudf.from_pandas(frame), op)(
        cudf.from_pandas(series), fill_value=0
    )
    assert_eq(actual, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("missing_left", [False, True])
@pytest.mark.parametrize("dtype", ["Float32", "float32[pyarrow]"])
def test_broadcast_fill_rounds_before_promotion(missing_left, dtype):
    value = -float(np.float32(0.1))
    wide = "Float64" if dtype == "Float32" else "double[pyarrow]"
    frame = pd.DataFrame(
        {"a": [None if missing_left else value]},
        dtype=dtype if missing_left else wide,
    )
    series = pd.Series(
        [value if missing_left else None],
        index=frame.columns,
        dtype=wide if missing_left else dtype,
    )
    expected = frame.add(series, fill_value=0.1)
    actual = cudf.from_pandas(frame).add(
        cudf.from_pandas(series), fill_value=0.1
    )
    assert actual.iloc[0, 0] == expected.iloc[0, 0] == 0


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
def test_broadcast_fill_rounds_alignment_nulls():
    frame = pd.DataFrame({"a": [-float(np.float32(0.1))]}, dtype="Float64")
    series = pd.Series([2], dtype="Float32", index=["b"])
    expected = frame.add(series, fill_value=0.1)
    actual = cudf.from_pandas(frame).add(
        cudf.from_pandas(series), fill_value=0.1
    )
    assert actual["a"].iloc[0] == expected["a"].iloc[0] == 0
    assert_eq(actual, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv"])
def test_arrow_broadcast_floordiv_filled_alignment_overflow(op):
    value, dtype, other_dtype, fill = (
        (-128, "int8[pyarrow]", "int16[pyarrow]", -1)
        if op == "floordiv"
        else (-1, "int16[pyarrow]", "int8[pyarrow]", -128)
    )
    frame = pd.DataFrame({"a": [value, None]}, dtype=dtype)
    series = pd.Series([2], dtype=other_dtype, index=["b"])
    for lhs, rhs in (
        (frame, series),
        (cudf.from_pandas(frame), cudf.from_pandas(series)),
    ):
        with pytest.raises(pa.ArrowInvalid):
            getattr(lhs, op)(rhs, fill_value=fill)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv"])
@pytest.mark.parametrize(
    "dividend,divisor,fill",
    [
        (-128, None, -1),
        (None, -1, -128),
        (-128, None, 1),
        (None, 7, 2),
        (None, None, -1),
    ],
)
def test_arrow_broadcast_floordiv_filled(op, dividend, divisor, fill):
    first = (dividend, "int8[pyarrow]")
    second = (divisor, "int16[pyarrow]")
    if op == "rfloordiv":
        first, second = second, first
    frame = pd.DataFrame({"a": [first[0]]}, dtype=first[1])
    series = pd.Series([second[0]], index=frame.columns, dtype=second[1])
    actual = cudf.from_pandas(frame)
    other = cudf.from_pandas(series)
    if dividend == -128 and fill == -1 or divisor == -1 and fill == -128:
        for lhs, rhs in ((frame, series), (actual, other)):
            with pytest.raises(pa.ArrowInvalid):
                getattr(lhs, op)(rhs, fill_value=fill)
    else:
        assert_eq(
            getattr(actual, op)(other, fill_value=fill),
            getattr(frame, op)(series, fill_value=fill),
        )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("distinguish", [True, False])
def test_broadcast_fill_preserves_arithmetic_nulls(distinguish):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        frame = pd.DataFrame({"a": [None, 0.0, 2.0]}, dtype="Float64")
        series = pd.Series([None], index=frame.columns, dtype="Float64")
        expected = frame.truediv(series, fill_value=0)
        actual = cudf.from_pandas(frame).truediv(
            cudf.from_pandas(series), fill_value=0
        )
        assert_eq(actual.isna(), expected.isna())
        assert_eq(actual, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
def test_numpy_frame_null_arrow_boolean_broadcast(op):
    frame = pd.DataFrame({"a": [False, True]})
    series = pd.Series([None], index=frame.columns, dtype="bool[pyarrow]")
    assert_eq(
        op(cudf.from_pandas(frame), cudf.from_pandas(series)),
        op(frame, series),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
def test_broadcast_fill_numpy_nan_before_arrow_promotion():
    with (
        pd.option_context("future.distinguish_nan_and_na", True),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        frame = pd.DataFrame(
            {
                "numpy": [np.nan, 1.0],
                "arrow": pd.Series([np.nan, None], dtype="double[pyarrow]"),
                "shared": [np.nan, 1.0],
            }
        )
        series = pd.Series(
            [2, 2, None], index=frame.columns, dtype="double[pyarrow]"
        )
        expected = frame.add(series, fill_value=0)
        actual = cudf.from_pandas(frame).add(
            cudf.from_pandas(series), fill_value=0
        )
        assert_eq(actual.isna(), expected.isna())
        assert_eq(actual, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["pow", "rpow"])
@pytest.mark.parametrize(
    "dtype,base,exponent,error",
    [
        ("int8", 2, -1, "negative"),
        ("uint16", 256, 2, "overflow"),
        ("int64", 2, 2**32, "overflow"),
        ("int8", 2, 3, None),
        ("int8", -2, 7, None),
        ("uint64", 0, 2**63, None),
        ("int8", None, -1, None),
    ],
)
def test_arrow_broadcast_power(op, dtype, base, exponent, error):
    left, right = (base, exponent) if op == "pow" else (exponent, base)
    dtype += "[pyarrow]"
    frame = pd.DataFrame({"a": [left, None]}, dtype=dtype)
    series = pd.Series([right], index=frame.columns, dtype=dtype)
    actual = cudf.from_pandas(frame)
    other = cudf.from_pandas(series)
    if error:
        for lhs, rhs in ((frame, series), (actual, other)):
            with pytest.raises(pa.ArrowInvalid, match=error):
                getattr(lhs, op)(rhs)
    else:
        assert_eq(getattr(actual, op)(other), getattr(frame, op)(series))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
def test_arrow_broadcast_null_dividend_noninteger_divisor():
    frame = pd.DataFrame({"a": ["x"]})
    series = pd.Series([None], index=frame.columns, dtype="int8[pyarrow]")
    for lhs, rhs in (
        (frame, series),
        (cudf.from_pandas(frame), cudf.from_pandas(series)),
    ):
        with pytest.raises(TypeError):
            lhs.rfloordiv(rhs)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["add", "sub", "rsub", "mul"])
@pytest.mark.parametrize("width", [8, 64])
def test_arrow_broadcast_checked_arithmetic(op, width):
    dtype = f"int{width}[pyarrow]"
    maximum = 2 ** (width - 1) - 1
    value, other = {
        "add": (maximum, 1),
        "sub": (maximum, -1),
        "rsub": (maximum, -2),
        "mul": (-maximum - 1, -1),
    }[op]
    series = pd.Series([other], index=["a"], dtype=dtype)
    frame = pd.DataFrame({"a": [0, value]}, dtype=dtype)
    for lhs, rhs in (
        (frame, series),
        (cudf.from_pandas(frame), cudf.from_pandas(series)),
    ):
        with pytest.raises(pa.ArrowInvalid, match="overflow"):
            getattr(lhs, op)(rhs)
    in_range = -maximum if op == "mul" else maximum - 1
    frame = pd.DataFrame({"a": [None, in_range]}, dtype=dtype)
    assert_eq(
        getattr(cudf.from_pandas(frame), op)(cudf.from_pandas(series)),
        getattr(frame, op)(series),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv"])
@pytest.mark.parametrize(
    "values,other",
    [
        ([7], -1),
        ([8, None], None),
        ([None, 7], -1),
        ([0, None], None),
        ([None, None], 0),
    ],
)
def test_arrow_broadcast_division_missing_fill(op, values, other):
    frame = pd.DataFrame({"a": values}, dtype="int8[pyarrow]")
    series = pd.Series([other], index=["a"], dtype="int8[pyarrow]")
    assert_eq(
        getattr(cudf.from_pandas(frame), op)(
            cudf.from_pandas(series), fill_value=pd.NA
        ),
        getattr(frame, op)(series, fill_value=pd.NA),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("dtype", ["float32[pyarrow]", "float64[pyarrow]"])
def test_arrow_broadcast_signed_zero(dtype):
    frame = pd.DataFrame({"a": [1.0], "b": [1.0]}, dtype=dtype)
    series = pd.Series([0.0, -0.0], index=frame.columns, dtype=dtype)
    assert_eq(
        cudf.from_pandas(frame) / cudf.from_pandas(series), frame / series
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
def test_arrow_broadcast_arithmetic_missing_labels():
    frame = pd.DataFrame({"a": [127, None]}, dtype="int8[pyarrow]")
    series = pd.Series([1], dtype="int8[pyarrow]", index=["b"])
    actual = cudf.from_pandas(frame)
    other = cudf.from_pandas(series)
    assert_eq(actual + other, frame + series)
    for lhs, rhs in ((frame, series), (actual, other)):
        with pytest.raises(pa.ArrowInvalid, match="overflow"):
            lhs.add(rhs, fill_value=1)
        with pytest.raises(TypeError):
            lhs.add(rhs, fill_value=pd.NA)
