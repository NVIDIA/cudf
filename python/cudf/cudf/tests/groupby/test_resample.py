# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


def assert_resample_results_equal(lhs, rhs, **kwargs):
    assert_eq(
        lhs.sort_index(),
        rhs.sort_index(),
        check_dtype=False,
        check_freq=False,
        check_index_type=False,
        **kwargs,
    )


@pytest.mark.parametrize("ts_resolution", ["ns", "s", "ms"])
def test_series_downsample_simple(ts_resolution):
    # Series with and index of 5min intervals:

    index = pd.date_range(start="2001-01-01", periods=10, freq="1min")
    psr = pd.Series(range(10), index=index)
    gsr = cudf.from_pandas(psr)
    gsr.index = gsr.index.astype(f"datetime64[{ts_resolution}]")
    assert_resample_results_equal(
        psr.resample("3min").sum(),
        gsr.resample("3min").sum(),
        check_index=False,
    )


def test_series_upsample_simple():
    # Series with and index of 5min intervals:

    index = pd.date_range(start="2001-01-01", periods=10, freq="1min")
    psr = pd.Series(range(10), index=index)
    gsr = cudf.from_pandas(psr)
    assert_resample_results_equal(
        psr.resample("3min").sum(),
        gsr.resample("3min").sum(),
        check_index=False,
    )


def test_series_resample_preserves_frequency():
    index = pd.DatetimeIndex(
        pd.date_range("2020-01-01", freq="D", periods=3).to_numpy()
    )
    psr = pd.Series(range(3), index=index)
    gsr = cudf.from_pandas(psr)

    expected = psr.resample("D").max()
    result = gsr.resample("D").max()

    assert_eq(result, expected, check_dtype=False, check_index_type=False)


@pytest.mark.parametrize("rule", ["2s", "10s"])
def test_series_resample_ffill(rule):
    date_idx = pd.date_range("1/1/2012", periods=10, freq="5s")
    rng = np.random.default_rng(seed=0)
    ts = pd.Series(rng.integers(0, 500, len(date_idx)), index=date_idx)
    gts = cudf.from_pandas(ts)
    assert_resample_results_equal(
        ts.resample(rule).ffill(), gts.resample(rule).ffill()
    )


@pytest.mark.parametrize("rule", ["2s", "10s"])
def test_series_resample_bfill(rule):
    date_idx = pd.date_range("1/1/2012", periods=10, freq="5s")
    rng = np.random.default_rng(seed=0)
    ts = pd.Series(rng.integers(0, 500, len(date_idx)), index=date_idx)
    gts = cudf.from_pandas(ts)
    assert_resample_results_equal(
        ts.resample(rule).bfill(), gts.resample(rule).bfill()
    )


@pytest.mark.parametrize("rule", ["2s", "10s"])
def test_series_resample_asfreq(rule):
    date_range = pd.date_range("1/1/2012", periods=100, freq="5s")
    rng = np.random.default_rng(seed=0)
    ts = pd.Series(rng.integers(0, 500, len(date_range)), index=date_range)
    gts = cudf.from_pandas(ts)
    assert_resample_results_equal(
        ts.resample(rule).asfreq(), gts.resample(rule).asfreq()
    )


def test_dataframe_resample_aggregation_simple():
    rng = np.random.default_rng(seed=0)
    pdf = pd.DataFrame(
        rng.standard_normal(size=(1000, 3)),
        index=pd.date_range("1/1/2012", freq="s", periods=1000),
        columns=["A", "B", "C"],
    )
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("3min").mean(), gdf.resample("3min").mean()
    )


def test_dataframe_resample_multiagg():
    rng = np.random.default_rng(seed=0)
    pdf = pd.DataFrame(
        rng.standard_normal(size=(1000, 3)),
        index=pd.date_range("1/1/2012", freq="s", periods=1000),
        columns=["A", "B", "C"],
    )
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("3min").agg(["sum", "mean", "std"]),
        gdf.resample("3min").agg(["sum", "mean", "std"]),
    )


def test_dataframe_resample_on():
    rng = np.random.default_rng(seed=0)
    # test resampling on a specified column
    pdf = pd.DataFrame(
        {
            "x": rng.standard_normal(size=(1000)),
            "y": pd.date_range("1/1/2012", freq="s", periods=1000),
        }
    )
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("3min", on="y").mean(),
        gdf.resample("3min", on="y").mean(),
    )


def test_dataframe_resample_on_empty_column_name():
    pdf = pd.DataFrame(
        {
            "": pd.date_range("2020-01-01", periods=3, freq="h"),
            "value": [1, 2, 3],
        }
    )
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("D", on="").sum(),
        gdf.resample("D", on="").sum(),
    )


def test_dataframe_resample_level_zero():
    pdf = pd.DataFrame(
        {"value": [1, 2, 3]},
        index=pd.MultiIndex.from_arrays(
            [
                pd.date_range("2020-01-01", periods=3, freq="h"),
                [0, 0, 1],
            ],
            names=["timestamp", "group"],
        ),
    )
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("D", level=0).sum(),
        gdf.resample("D", level=0).sum(),
    )


def test_dataframe_resample_level():
    rng = np.random.default_rng(seed=0)
    # test resampling on a specific level of a MultIndex
    pdf = pd.DataFrame(
        {
            "x": rng.standard_normal(size=1000),
            "y": pd.date_range("1/1/2012", freq="s", periods=1000),
        }
    )
    pdi = pd.MultiIndex.from_frame(pdf)
    pdf = pd.DataFrame({"a": rng.standard_normal(size=1000)}, index=pdi)
    gdf = cudf.from_pandas(pdf)
    assert_resample_results_equal(
        pdf.resample("3min", level="y").mean(),
        gdf.resample("3min", level="y").mean(),
    )


@pytest.mark.parametrize(
    "in_freq, sampling_freq",
    [
        ("1ns", "1us"),
        ("1us", "10us"),
        ("ms", "100us"),
        ("ms", "1s"),
        ("s", "1min"),
        ("1min", "30s"),
        ("1D", "10D"),
        ("10D", "1D"),
    ],
)
def test_resampling_frequency_conversion(in_freq, sampling_freq):
    rng = np.random.default_rng(seed=0)
    # Pandas resample preserves the input column's unit; verify cuDF
    # matches that behavior across sampling frequencies.
    pdf = pd.DataFrame(
        {
            "x": rng.standard_normal(size=100),
            "y": pd.date_range("1/1/2012", freq=in_freq, periods=100),
        }
    )
    gdf = cudf.from_pandas(pdf)
    expect = pdf.resample(sampling_freq, on="y").mean()
    got = gdf.resample(sampling_freq, on="y").mean()
    assert_resample_results_equal(expect, got)

    assert got.index.dtype == pdf["y"].dtype


def test_resampling_downsampling_ms():
    pdf = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", periods=5, freq="1ns"),
            "sign": range(5),
        }
    )
    gdf = cudf.from_pandas(pdf)
    expected = pdf.resample("10ms", on="time").mean()
    result = gdf.resample("10ms", on="time").mean()
    result.index = result.index.astype("datetime64[ns]")
    assert_eq(result, expected, check_freq=False)


@pytest.mark.parametrize("input_unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("freq", ["D", "h", "30min"])
@pytest.mark.parametrize(
    "agg", ["mean", "sum", "min", "max", "first", "last", "count", "var"]
)
def test_resample_empty_preserves_input_unit_and_freq(input_unit, freq, agg):
    # Resample on an empty datetime index must preserve the input column's
    # unit (pandas behavior; cuDF previously collapsed to [s] for D/h offsets)
    # and must keep the offset attached to the result index.
    idx = pd.DatetimeIndex([], dtype=f"datetime64[{input_unit}]", name="t")
    pser = pd.Series([], index=idx, dtype=float)
    gser = cudf.from_pandas(pser)

    expected = getattr(pser.resample(freq), agg)()
    actual = getattr(gser.resample(freq), agg)()

    assert actual.index.dtype == expected.index.dtype
    assert_eq(actual, expected, check_dtype=False, check_index_type=False)


def test_resample_size_matches_pandas_with_empty_buckets():
    # GroupBy.size bypasses _Resampler.agg, so the freq has to be re-attached
    # by the size override; empty buckets must come back as 0 (not NaN), and
    # the result must be sorted by bin label like pandas.
    idx = pd.date_range("2020-01-01", periods=4, freq="1h")
    pser = pd.Series(range(4), index=idx)
    gser = cudf.from_pandas(pser)

    expected = pser.resample("30min").size()
    actual = gser.resample("30min").size()

    assert_eq(actual, expected, check_dtype=False, check_index_type=False)

    # Empty case
    idx_empty = pd.DatetimeIndex([], dtype="datetime64[us]", name="t")
    pser_empty = pd.Series([], index=idx_empty, dtype=float)
    gser_empty = cudf.from_pandas(pser_empty)

    expected_empty = pser_empty.resample("h").size()
    actual_empty = gser_empty.resample("h").size()

    assert_eq(
        actual_empty,
        expected_empty,
        check_dtype=False,
        check_index_type=False,
    )


def test_resampler_scalar_selection_keeps_bins_and_scan_index():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-06"])
    frame = pd.DataFrame({"value": [1, 2, 4]}, index=index)
    expected = frame.resample("2D")["value"]
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame).resample("2D")["value"]
        for method in ("sum", "mean", "size", "cumsum"):
            pd.testing.assert_series_equal(
                getattr(actual, method)().to_pandas(),
                getattr(expected, method)(),
            )


@pytest.mark.parametrize(
    "values, operation, kwargs",
    [
        ([2, 3], "count", {}),
        ([2, 3], "nunique", {}),
        (["a", "b"], "sum", {}),
        (["a", "b"], "sum", {"min_count": 1}),
    ],
)
def test_scalar_resampler_empty_bin_identity(values, operation, kwargs):
    pdf = pd.DataFrame(
        {"x": values}, index=pd.to_datetime(["2025-01-01", "2025-01-03"])
    )
    with cudf.option_context("mode.pandas_compatible", True):
        gdf = cudf.from_pandas(pdf)
        actual = getattr(gdf.resample("D")["x"], operation)(**kwargs)
    expected = getattr(pdf.resample("D")["x"], operation)(**kwargs)
    assert_eq(actual, expected)


@pytest.mark.parametrize("compatible", [False, True])
def test_resampler_aggregate_named_outputs_without_func(compatible):
    frame = pd.DataFrame(
        {"x": [1, 3], "y": [2, 4]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    frame.columns.name = "metric"
    kwargs = {"x": ("x", "sum"), "lowest": ("y", "min")}
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.from_pandas(frame).resample("D").aggregate(**kwargs)
        expected = frame.resample("D").aggregate(**kwargs)
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("reduction", ["any", "all"])
@pytest.mark.parametrize("min_count", [0, 1, 3])
def test_selected_resampler_bool_min_count(reduction, min_count):
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-03"])
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame(
            {"x": pd.array([True, False, None], dtype="boolean")}, index=dates
        )
        selected = frame.resample("D")["x"]
        result = getattr(selected, reduction)(min_count=min_count)
    empty = reduction == "all" if min_count == 0 else None
    observed = reduction == "any" if min_count <= 2 else None
    assert result.to_arrow().to_pylist() == [observed, empty, empty]


@pytest.mark.parametrize("operation", ["first", "last", "min", "max"])
@pytest.mark.parametrize("has_gap", [False, True])
def test_resample_integer_dtype_after_fill(operation, has_gap):
    index = pd.date_range(
        "2024-01-01", periods=2, freq="2D" if has_gap else "D"
    )
    frame = pd.DataFrame(
        {
            "integer": np.array([1, 2], dtype="uint16"),
            "boolean": [False, True],
            "nullable": pd.array([1, 2], dtype="Int16"),
            "arrow": pd.array([1, 2], dtype="int64[pyarrow]"),
        },
        index=index,
    )
    expected = getattr(frame.resample("D"), operation)()
    with cudf.option_context("mode.pandas_compatible", True):
        gdf = cudf.from_pandas(frame)
        actual = getattr(gdf.resample("D"), operation)()
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)
        pd.testing.assert_frame_equal(
            actual.ffill().to_pandas(), expected.ffill()
        )
        selected = getattr(gdf.resample("D")["integer"], operation)()
        assert selected.dtype == expected["integer"].dtype
    with cudf.option_context("mode.pandas_compatible", False):
        assert (
            getattr(gdf.resample("D"), operation)()["integer"].dtype
            == frame["integer"].dtype
        )


@pytest.mark.parametrize("operation", ["cummin", "cummax"])
def test_resample_scan_keeps_uint64_precision(operation):
    frame = pd.DataFrame(
        {"x": np.array([2**53 + 1, 2**53 + 3], dtype="uint64")},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    expected = frame.resample("D")["x"].agg(operation)
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(frame).resample("D")["x"].agg(operation)
    assert_eq(expected, result)
    assert result.to_arrow().to_pylist() == [2**53 + 1, 2**53 + 3]


@pytest.mark.parametrize("selection", ["scalar", "named"])
@pytest.mark.parametrize("with_empty_bin", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_selected_resample_undefined_sum(selection, with_empty_bin, dtype):
    dates = [
        "2024-01-01",
        "2024-01-01",
        "2024-01-03" if with_empty_bin else "2024-01-02",
    ]
    frame = pd.DataFrame(
        {"x": pd.array([np.inf, -np.inf, 5], dtype=dtype)},
        index=pd.DatetimeIndex(dates),
    )

    def reduce(obj):
        grouped = obj.resample("D")
        if selection == "named":
            return grouped.agg(total=("x", "sum"), lowest=("x", "min"))
        return grouped["x"].sum()

    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context(
            "future.distinguish_nan_and_na",
            False,
            "future.infer_freq_returns_offset",
            False,
        )
        if PANDAS_GE_31
        else nullcontext(),
    ):
        with np.errstate(invalid="ignore"):
            expected = reduce(frame)
        assert_eq(reduce(cudf.from_pandas(frame)), expected)


@pytest.mark.parametrize(
    "operation, second_value", [("sum", -np.inf), ("prod", 0.0)]
)
@pytest.mark.parametrize("with_empty_bin", [False, True])
def test_resample_all_null_and_undefined_arithmetic(
    operation, second_value, with_empty_bin
):
    final_day = "2024-01-04" if with_empty_bin else "2024-01-03"
    pdf = pd.DataFrame(
        {"v": pd.array([np.inf, second_value, None, 5.0], dtype="Float64")},
        index=pd.DatetimeIndex(
            ["2024-01-01", "2024-01-01", "2024-01-02", final_day]
        ),
    )
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context(
            "future.distinguish_nan_and_na",
            False,
            "future.infer_freq_returns_offset",
            False,
        )
        if PANDAS_GE_31
        else nullcontext(),
        np.errstate(invalid="ignore"),
    ):
        expected = pdf.resample("D")
        got = cudf.from_pandas(pdf).resample("D")
        assert_eq(
            got.agg(result=("v", operation)),
            expected.agg(result=("v", operation)),
        )
        for min_count in (0, 1, 2):
            assert_eq(
                getattr(got["v"], operation)(min_count=min_count),
                getattr(expected["v"], operation)(min_count=min_count),
            )


def test_resample_duration_sum_observed_null_and_empty_bin():
    pdf = pd.DataFrame(
        {"v": pd.array([None, pd.Timedelta(days=3)], dtype="timedelta64[us]")},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        assert_eq(
            cudf.from_pandas(pdf).resample("D").agg(total=("v", "sum")),
            pdf.resample("D").agg(total=("v", "sum")),
        )


@pytest.mark.parametrize("operation", ["cumsum", "cumprod"])
@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
@pytest.mark.parametrize("selection", ["x", ["x"]])
def test_resample_scan_retains_null_rows(operation, dtype, selection):
    frame = pd.DataFrame(
        {"x": pd.array([2, None, 3, None], dtype=dtype)},
        index=pd.DatetimeIndex(
            ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-03"]
        ),
    )
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        expected = frame.resample("D")[selection].agg(operation)
        result = (
            cudf.from_pandas(frame).resample("D")[selection].agg(operation)
        )
        assert_eq(result, expected)


@pytest.mark.parametrize("operation,other", [("sum", -np.inf), ("prod", 0.0)])
@pytest.mark.parametrize(
    "distinguish", [False, True] if PANDAS_GE_31 else [False]
)
@pytest.mark.parametrize("compatible", [False, True])
def test_resample_arrow_undefined_result_mask(
    operation, other, distinguish, compatible
):
    pdf = pd.DataFrame(
        {"v": pd.array([np.inf, other, None, 4.0], dtype="float64[pyarrow]")},
        index=pd.DatetimeIndex(
            ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-04"]
        ),
    )
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        pd.option_context(
            "future.infer_freq_returns_offset",
            False,
            "future.distinguish_nan_and_na",
            distinguish,
        )
        if PANDAS_GE_31
        else nullcontext(),
        np.errstate(invalid="ignore"),
    ):
        expected = pdf.resample("D").agg(total=("v", operation))
        actual = (
            cudf.from_pandas(pdf).resample("D").agg(total=("v", operation))
        )
        assert_eq(actual, expected)
        assert actual["total"].to_arrow().is_valid().to_pylist() == [
            distinguish,
            True,
            True,
            True,
        ]
