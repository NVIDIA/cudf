# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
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


@pytest.mark.parametrize("closed", ["left", "right"])
@pytest.mark.parametrize("hour", [0, 12])
@pytest.mark.parametrize("method", ["mean", "size", "count"])
@pytest.mark.parametrize("tz", ["UTC", "US/Eastern"])
def test_resample_zoned_days_across_dst(closed, hour, method, tz):
    dates = pd.date_range(
        pd.Timestamp(2024, 11, 2, hour),
        periods=4,
        freq="D",
        tz=tz,
    )
    source = pd.Series([1.0, 2.0], index=dates[[0, -1]])
    actual = cudf.from_pandas(source)
    kwargs = {"rule": "D", "closed": closed, "label": "right"}
    expected = getattr(source.resample(**kwargs), method)()
    result = getattr(actual.resample(**kwargs), method)()
    assert result.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(
        result.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("rule", ["W-MON", "2W-MON", "W-SUN"])
@pytest.mark.parametrize("closed", [None, "left"])
def test_resample_weekly_anchor_day(rule, closed):
    # This range includes both occurrences of 02:30 on October 27.
    index = pd.date_range(
        "2013-09-30 00:30", "2013-11-02", freq="30min", tz="Europe/Paris"
    )
    source = pd.Series(range(len(index)), index=index)
    expected = source.resample(rule, closed=closed).count()
    actual = cudf.from_pandas(source).resample(rule, closed=closed).count()
    assert actual.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("method", ["sum", "prod", "nunique", "mixed"])
def test_resample_zoned_day_empty_bin_identities(frame, method):
    index = pd.DatetimeIndex(["2024-11-02 12:00"], tz="US/Eastern")
    source = pd.Series([1.0], index=index, name="v")
    if frame:
        source = source.to_frame()

    def reduce(obj):
        grouped = obj.resample("D", closed="right", label="right")
        if method == "mixed":
            return grouped.agg(["sum", "prod", "nunique", "count", "mean"])
        if method == "nunique":
            return grouped.nunique()
        return grouped.agg(method)

    expected = reduce(source)
    actual = reduce(cudf.from_pandas(source))
    assert actual.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize("method", ["sum", "prod"])
@pytest.mark.parametrize("min_count", [1, 2])
def test_resample_zoned_day_empty_bin_min_count(method, min_count):
    index = pd.DatetimeIndex(["2024-11-02 12:00"], tz="US/Eastern")
    source = pd.Series([1.0], index=index)

    def reduce(obj):
        return obj.resample("D", closed="right", label="right").agg(
            method, min_count=min_count
        )

    expected = reduce(source)
    actual = reduce(cudf.from_pandas(source))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("min_count", [0, 1, 2])
@pytest.mark.parametrize("tz", [None, "US/Eastern"])
def test_resample_string_sum_empty_bins(frame, min_count, tz):
    index = pd.DatetimeIndex(
        ["2024-11-02", "2024-11-04", "2024-11-04", "2024-11-05"],
        name="when",
        tz=tz,
    )
    source = pd.Series(["a", "b", "c", None], index=index, dtype="string")
    if frame:
        source = source.to_frame(name="text")

    expected = source.resample("D").agg("sum", min_count=min_count)
    actual = (
        cudf.from_pandas(source).resample("D").agg("sum", min_count=min_count)
    )
    assert actual.index.freq == expected.index.freq
    assert actual.index.name == expected.index.name
    assert actual.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize("method", ["sum", "prod"])
@pytest.mark.parametrize("numeric", [True, False])
def test_resample_numeric_only_min_count(method, numeric):
    source = pd.DataFrame(
        {"text": ["a", "b", "c"]},
        index=pd.DatetimeIndex(
            ["2024-11-02 12:00", "2024-11-04 12:00", "2024-11-04 15:00"],
            tz="US/Eastern",
        ),
    )
    if numeric:
        source["v"] = [1.0, 2.0, 3.0]

    def reduce(obj):
        return obj.resample("D").agg(method, min_count=2, numeric_only=True)

    expected = reduce(source)
    actual = reduce(cudf.from_pandas(source))
    assert actual.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize(
    "agg", ["idxmin", "idxmax", ["idxmin", "sum", "idxmax"]]
)
def test_resample_empty_bin_extrema_labels(agg):
    index = pd.DatetimeIndex(
        ["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-03 01:00"]
    )
    source = pd.Series([3, 1, 9], index=index, name="v")
    # pandas resamplers do not expose idxmin or idxmax. Get the labels
    # for observed days from GroupBy, then add the missing day.
    sums = source.resample("D").sum()
    expected = source.groupby(index.normalize()).agg(agg).reindex(sums.index)
    if isinstance(agg, list):
        expected["sum"] = sums
    actual = cudf.from_pandas(source).resample("D").agg(agg)
    assert actual.index.to_arrow().equals(pa.Array.from_pandas(expected.index))
    assert_eq(actual.reset_index(drop=True), expected.reset_index(drop=True))
