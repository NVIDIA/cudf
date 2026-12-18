# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from contextlib import nullcontext

import cupy as cp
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
        index=index.to_numpy(),
    )
    gdf = cudf.from_pandas(frame)
    masked = [None, 2]
    frame["masked"] = masked
    gdf["masked"] = cudf.Series(masked, index=gdf.index, dtype="uint16")

    expected = getattr(frame.resample("D"), operation)().reset_index(drop=True)
    actual = getattr(gdf.resample("D"), operation)().reset_index(drop=True)
    assert actual["masked"].dtype == actual["integer"].dtype
    pd.testing.assert_frame_equal(actual.to_pandas(), expected)
    pd.testing.assert_frame_equal(actual.ffill().to_pandas(), expected.ffill())
    selected = getattr(gdf["integer"].resample("D"), operation)()
    assert selected.dtype == expected["integer"].dtype


@pytest.mark.parametrize("operation", ["cummin", "cummax"])
def test_resample_scan_keeps_uint64_precision(operation):
    frame = pd.DataFrame(
        {"x": np.array([2**53 + 1, 2**53 + 3], dtype="uint64")},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    expected = frame.resample("D")["x"].agg(operation)
    result = cudf.from_pandas(frame).resample("D")["x"].agg(operation)
    assert_eq(expected, result)
    assert result.to_arrow().to_pylist() == [2**53 + 1, 2**53 + 3]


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


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 supports empty dict resampling aggregation",
)
@pytest.mark.parametrize("func", [[], {}])
def test_series_resample_empty_aggregation_column_metadata(func):
    index = pd.date_range("2000", periods=3)
    source = pd.Series([1, 2, 3], index=index, name="a")
    with pd.option_context("future.infer_freq_returns_offset", True):
        assert_eq(
            source.resample("D").agg(func),
            cudf.from_pandas(source).resample("D").agg(func),
        )


@pytest.mark.parametrize("as_series", [False, True])
def test_resampler_sum_empty_bin(as_series):
    source = pd.DataFrame(
        {"x": [1, 3]}, index=pd.date_range("2024-01-01", periods=2, freq="2D")
    )
    if as_series:
        source = source["x"]
    with (
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext()
    ):
        assert_eq(
            cudf.from_pandas(source).resample("D").sum(),
            source.resample("D").sum(),
        )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 resampler tuple selection"
)
@pytest.mark.parametrize("warning_filter", ["always", "error"])
@pytest.mark.parametrize("key", [("a", "b"), (True, True)])
def test_resampler_tuple_warning_precedes_validation(key, warning_filter):
    columns = {"a": [1, 2]}
    if key == ("a", "b"):
        columns["b"] = [3, 4]
    pdf = pd.DataFrame(
        columns, index=pd.date_range("2024-01-01", periods=2).to_numpy()
    )
    with cudf.option_context("mode.pandas_compatible", True):
        gdf = cudf.from_pandas(pdf)
        results = []
        for frame in (pdf, gdf):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter(warning_filter, pd.errors.Pandas4Warning)
                try:
                    selected = frame.resample("2D")[key].sum()
                except (KeyError, pd.errors.Pandas4Warning) as error:
                    outcome = type(error), str(error)
                else:
                    outcome = selected
            results.append(
                (outcome, [(w.category, str(w.message)) for w in caught])
            )
    (expected, expected_warnings), (actual, actual_warnings) = results
    assert actual_warnings == expected_warnings
    if isinstance(expected, tuple):
        assert actual == expected
    else:
        assert_eq(expected, actual, check_freq=False)


@pytest.mark.parametrize("compatible", [False, True])
def test_resampler_select_grouping_column(compatible):
    pdf = pd.DataFrame(
        {"t": pd.DatetimeIndex(["2024-01-01", "2024-01-03"]), "a": [4, 2]}
    )
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        expected = pdf.resample("D", on="t")
        actual = cudf.from_pandas(pdf).resample("D", on="t")
        for keys in (["t", "a"], ["a"]):
            for op in ("min", "count"):
                assert_eq(expected[keys].agg(op), actual[keys].agg(op))
        assert_eq(expected.agg("min"), actual.agg("min"))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("on", [None, "t"])
def test_resampler_all_true_tuple_mask(on):
    pdf = pd.DataFrame(
        {
            (True, True): [2, 3],
            True: [5, 6],
            "a": [7, 8],
            "t": pd.date_range("2024-01-01", periods=2),
        }
    )
    if on is None:
        pdf = pdf.set_index("t")
    with cudf.option_context("mode.pandas_compatible", True):
        results = []
        for frame in (pdf, cudf.from_pandas(pdf)):
            with pytest.warns(pd.errors.Pandas4Warning, match="tuple"):
                results.append(frame.resample("2D", on=on)[(True, True)].min())
        assert_eq(*results)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("use_on", [True, False])
def test_resampler_selection_scan_preserves_rows(use_on):
    dates = pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-03"])
    frame = pd.DataFrame({"x": [1, 2, 4], "when": dates}, index=[8, 4, 2])
    if not use_on:
        frame = frame.set_index("when")
    kwargs = {"on": "when"} if use_on else {}
    with (
        pd.option_context("future.infer_freq_returns_offset", False),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        actual = cudf.from_pandas(frame).resample("D", **kwargs)[["x"]]
        expected = frame.resample("D", **kwargs)[["x"]]
        for method in [
            "cumsum",
            "cummax",
            "cumcount",
            "sum",
            "min",
            "size",
            "all",
            "any",
        ]:
            assert_eq(getattr(actual, method)(), getattr(expected, method)())
        assert_eq(
            actual.agg(["sum", "min", "count", "prod"]),
            expected.agg(["sum", "min", "count", "prod"]),
        )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize(
    "operation", ["count", "nunique", "numeric", "named", "tuple_label"]
)
def test_selected_resampler_empty_bins_use_aggregation(operation):
    index = pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    frame = pd.DataFrame({"x": [1, 4]}, index=index)
    if operation == "tuple_label":
        frame.columns = pd.MultiIndex.from_tuples(
            [("a", "sum")], names=["first", "second"]
        )

    def reduce(obj):
        selected = obj.resample("D")[list(frame.columns)]
        if operation == "numeric":
            return selected.sum(numeric_only=True)
        if operation == "named":
            return selected.agg(total=("x", "sum"), lowest=("x", "min"))
        if operation == "tuple_label":
            return selected.agg({("a", "sum"): "min"})
        return getattr(selected, operation)()

    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", False),
    ):
        pd.testing.assert_frame_equal(
            reduce(cudf.from_pandas(frame)).to_pandas(), reduce(frame)
        )


@pytest.mark.parametrize("selection", [None, "x", ["x"]])
@pytest.mark.parametrize("min_count", [0, 1])
def test_resampler_string_sum_empty_bin(selection, min_count):
    frame = pd.DataFrame(
        {"x": pd.array(["abc", None], dtype="string")},
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-03"]),
    )
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        got = cudf.from_pandas(frame).resample("D")
        expected = frame.resample("D")
        if selection is not None:
            got = got[selection]
            expected = expected[selection]
        assert_eq(
            got.sum(min_count=min_count), expected.sum(min_count=min_count)
        )


@pytest.mark.parametrize("compatible", [False, True])
def test_resampler_aggregate_named_outputs_without_func(compatible):
    frame = pd.DataFrame(
        {"x": [1, 3], "y": [2, 4]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    frame.columns.name = "metric"
    kwargs = {"x": ("x", "sum"), "lowest": ("y", "min")}
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        actual = cudf.from_pandas(frame).resample("D").aggregate(**kwargs)
        expected = frame.resample("D").aggregate(**kwargs)
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


def test_resampler_duplicate_aggregation_keeps_output_identity():
    frame = pd.DataFrame(
        {"x": [1, 3], "y": [2, 4]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )
    funcs = {"x": ["sum", "sum"], "y": ["min", "sum"]}
    with (
        cudf.option_context("mode.pandas_compatible", False),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        selected = cudf.from_pandas(frame).resample("D")[["x", "y"]]
        with pytest.warns(
            UserWarning, match="duplicate columns will be dropped"
        ):
            actual = selected.agg(funcs)
        expected = frame.resample("D")[["x", "y"]].agg(funcs)
        expected = expected.loc[:, ~expected.columns.duplicated(keep="last")]
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("selection", ["x", ["x"]])
@pytest.mark.parametrize("reduction", ["any", "all"])
@pytest.mark.parametrize("min_count", [0, 1, 3])
def test_selected_resampler_bool_min_count(selection, reduction, min_count):
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-03"])
    frame = cudf.DataFrame({"x": [True, False, None]}, index=dates)
    selected = frame.resample("D")[selection]
    result = getattr(selected, reduction)(min_count=min_count)
    if isinstance(selection, list):
        result = result["x"]
    empty = reduction == "all" if min_count == 0 else None
    observed = reduction == "any" if min_count <= 2 else None
    assert result.to_arrow().to_pylist() == [observed, empty, empty]


@pytest.mark.parametrize("selection", ["scalar", "list", "named"])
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
        return grouped["x" if selection == "scalar" else ["x"]].sum()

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
            for actual, reference in (
                (got, expected),
                (got["v"], expected["v"]),
            ):
                assert_eq(
                    getattr(actual, operation)(min_count=min_count),
                    getattr(reference, operation)(min_count=min_count),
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


@pytest.mark.parametrize("min_count", [0, 1, 2])
@pytest.mark.parametrize("op", ["sum", "prod"])
def test_selected_resampler_numeric_only_min_count(op, min_count):
    frame = pd.DataFrame(
        {"x": [None, 5.0], "label": ["x", "y"]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
    )

    def reduce(obj):
        selected = obj.resample("D")[["x", "label"]]
        return getattr(selected, op)(numeric_only=True, min_count=min_count)

    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", False)
        if PANDAS_GE_31
        else nullcontext(),
    ):
        assert_eq(reduce(cudf.from_pandas(frame)), reduce(frame))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize(
    "box", [np.array, cp.array, pd.Index, pd.Series, cudf.Index, cudf.Series]
)
def test_resampler_array_mask_keeps_original_bins(box):
    dates = pd.date_range("2026-01-01", periods=3, freq="h").to_numpy()
    frame = pd.DataFrame({True: [1, 2, 3], False: [4, 5, 6]}, index=dates)
    mask = [True, True, False]
    expected = frame.resample("D")[np.array(mask)].mean()
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame).resample("D")[box(mask)].mean()
    assert_eq(actual, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("op", ["sum", "prod", "mean", "min", "max"])
@pytest.mark.parametrize("retained", [True, False])
def test_resampler_short_mask_missing_values(op, retained):
    frame = pd.DataFrame(
        {
            True: [1.0, 2.0, 3.0],
            False: [4.0, 5.0, 6.0],
            "x": [2.0, np.nan, 8.0],
        },
        index=pd.date_range("2026-01-01", periods=3, freq="h").to_numpy(),
    )
    mask = [True, retained, not retained]
    with cudf.option_context("mode.pandas_compatible", True):
        expected = frame.resample("D")[mask]
        actual = cudf.from_pandas(frame).resample("D")[mask]
        if retained:
            err = AssertionError if op in ("min", "max") else ValueError
            for obj in (expected, actual):
                with pytest.raises(
                    err, match=r"len\(index\) != len\(labels\)"
                ):
                    getattr(obj, op)()
        else:
            assert_eq(getattr(actual, op)(), getattr(expected, op)())


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize(
    "dtype, op, error",
    [
        ("int64", "var", ValueError),
        ("float64", "std", ValueError),
        ("float64", "first", AssertionError),
        ("float64", "last", AssertionError),
        ("int32", "last", AssertionError),
        ("Int64", "first", AssertionError),
        ("category", "last", AssertionError),
        ("datetime64[us]", "first", AssertionError),
        ("timedelta64[us]", "last", AssertionError),
        ("Int64", "sum", ValueError),
        ("int64[pyarrow]", "prod", ValueError),
        ("datetime64[us]", "var", TypeError),
        ("datetime64[us]", "mean", ValueError),
        ("datetime64[us]", "min", AssertionError),
        ("timedelta64[us]", "prod", TypeError),
        ("timedelta64[us]", "sum", ValueError),
        ("timedelta64[us]", "std", ValueError),
    ],
)
def test_masked_resample_length_check(dtype, op, error):
    frame = pd.DataFrame(
        {True: [1, 2, 3], False: [4, 5, 6]},
        dtype=dtype,
        index=pd.date_range("2026-01-01", periods=3, freq="h").to_numpy(),
    )
    with cudf.option_context("mode.pandas_compatible", True):
        for obj in (frame, cudf.from_pandas(frame)):
            selected = obj.resample("D")[[True, True, False]]
            message = (
                "does not support"
                if error is TypeError
                else r"len\(index\) != len\(labels\)"
            )
            with pytest.raises(error, match=message):
                getattr(selected, op)()


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("op, rule", [("first", "2h"), ("last", "D")])
@pytest.mark.parametrize("dtype", ["int64[pyarrow]", "string[python]"])
def test_masked_resample_first_last_missing_endpoint(dtype, op, rule):
    frame = pd.DataFrame(
        {True: [1, 2, 3], False: [4, 5, 6]},
        dtype=dtype,
        index=pd.date_range("2026-01-01", periods=3, freq="h").to_numpy(),
    )
    with cudf.option_context("mode.pandas_compatible", True):
        for obj in (frame, cudf.from_pandas(frame)):
            selected = obj.resample(rule)[[True, True, False]]
            with pytest.raises(IndexError):
                getattr(selected, op)(skipna=False)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize(
    "mask", [[False, False], [True, False, False, False, False]]
)
def test_masked_resample_missing_bins(mask):
    frame = pd.DataFrame(
        {False: range(len(mask)), True: range(len(mask))},
        index=pd.date_range(
            "2026-01-01", periods=len(mask), freq="h"
        ).to_numpy(),
    )
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", True),
    ):
        expected = frame.resample("2h")[mask]
        actual = cudf.from_pandas(frame).resample("2h")[mask]
        restored = type(actual).deserialize(*actual.serialize())
        for obj in (actual, restored):
            assert_eq(obj.size(), expected.size())
        for obj in (expected, actual):
            with pytest.raises(IndexError):
                obj.sum()


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("op", ["sum", "prod"])
@pytest.mark.parametrize("min_count", [1, 3, 4])
@pytest.mark.parametrize("skipna", [True, False])
def test_masked_resample_min_count(op, min_count, skipna):
    frame = pd.DataFrame(
        {True: [1, 2, 3], False: [4, 5, 6]},
        index=pd.date_range("2026-01-01", periods=3, freq="h").to_numpy(),
    )
    with cudf.option_context("mode.pandas_compatible", True):
        expected = frame.resample("D")[[True, True, False]]
        actual = cudf.from_pandas(frame).resample("D")[[True, True, False]]
        assert_eq(
            getattr(actual, op)(min_count=min_count, skipna=skipna),
            getattr(expected, op)(min_count=min_count, skipna=skipna),
        )
        for obj in (expected, actual):
            with pytest.raises(ValueError):
                obj.count()


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]"])
def test_masked_resample_single_row_count(dtype):
    frame = pd.DataFrame(
        {False: [1, None, 3], True: [4, 5, 6]},
        index=pd.date_range("2026-01-01", periods=3, freq="h").to_numpy(),
        dtype=dtype,
    )
    mask = [False, True, False]
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.infer_freq_returns_offset", True),
    ):
        assert_eq(
            cudf.from_pandas(frame).resample("2h")[mask].count(),
            frame.resample("2h")[mask].count(),
        )
