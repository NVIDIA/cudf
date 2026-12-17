# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.testing import assert_eq
from cudf.testing._utils import expect_warning_if


@pytest.mark.parametrize("name", ["x", "new", float("nan")])
def test_loc_expansion_preserves_unassigned_columns(name):
    label = float("nan") if pd.isna(name) else "x"
    expected = pd.DataFrame({label: [1, 2], "y": [3, 4]}, index=["a", "b"])
    expected.index.name = "rows"
    expected.columns.name = "fields"
    actual = cudf.from_pandas(expected)
    expected.loc["c", name] = 7
    actual.loc["c", name] = 7
    assert_eq(expected, actual)


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("role", ["existing", "assigned", "unselected"])
@pytest.mark.parametrize(
    "dtype,wide",
    [
        ("int64", 2**53 + 1),
        ("int64", -(2**53 + 1)),
        ("uint64", 2**64 - 1),
    ],
)
@pytest.mark.parametrize("compatible", [False, True])
def test_wide_integers_survive_partial_expansion(
    indexer, role, dtype, wide, compatible
):
    original = wide if role != "assigned" else 1
    column = "b" if role == "unselected" else "a"
    value = np.dtype(dtype).type(wide if role == "assigned" else 7)
    expected = pd.DataFrame(
        {"a": pd.Series([original], dtype=dtype), "b": [2]}
    )
    actual = cudf.from_pandas(expected)
    key = (1, [column]) if indexer == "loc" else (1, column)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with cudf.option_context("mode.pandas_compatible", compatible):
            getattr(actual, indexer)[key] = value
        if compatible and (not PANDAS_GE_31 or role == "unselected"):
            # These cases materialize an actual floating-point column in pandas.
            getattr(expected, indexer)[key] = value
            assert_eq(expected, actual)
        else:
            assert actual["a"].dtype == np.dtype(dtype)
            assert actual["a"].to_arrow().to_pylist() == [
                original,
                None if role == "unselected" else int(value),
            ]


@pytest.mark.parametrize("row", [0, 1])
def test_at_new_column_preserves_wide_integer(row):
    original = cudf.DataFrame({"a": [1]})
    wide = np.uint64(2**64 - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original.at[row, "new"] = wide
    assert original["new"].dtype == np.dtype("uint64")
    assert original["new"].to_arrow().to_pylist() == [None] * row + [int(wide)]


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]"])
@pytest.mark.parametrize(
    "values", [[2**53 + 1], [2**54, 2**54 + 1, 2**54 + 4, None]]
)
def test_wide_integer_incompatible_expansion_is_atomic(indexer, dtype, values):
    actual = cudf.DataFrame(
        {"a": range(len(values)), "b": cudf.Series(values, dtype=dtype)}
    )
    expected = actual.copy(deep=True)
    key = (len(values), ["b"] if indexer == "loc" else "b")
    with pytest.raises(TypeError, match="Cannot promote wide integers"):
        getattr(actual, indexer)[key] = 0.5
    assert_eq(expected, actual)


def test_exactly_representable_wide_integer_can_promote():
    actual = cudf.DataFrame({"a": cudf.Series([2**54, None], dtype="int64")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual.at[2, "a"] = 0.5
    assert actual["a"].to_arrow().to_pylist() == [2**54, None, 0.5]


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize(
    "dtype, value", [("int64", 2**53 + 1), ("uint64", 2**64 - 1)]
)
def test_wide_arrow_scalar_expansion_stays_exact(indexer, dtype, value):
    actual = cudf.DataFrame({"a": cudf.Series([1], dtype=dtype)})
    key = (1, ["a"]) if indexer == "loc" else (1, "a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(actual, indexer)[key] = pa.scalar(
            value, type=pa.from_numpy_dtype(dtype)
        )
    assert actual["a"].dtype == np.dtype(dtype)
    assert actual["a"].to_arrow().to_pylist() == [1, value]


@pytest.mark.parametrize("size", [0, 1])
def test_loc_append_unselected_boolean(size):
    expected = pd.DataFrame(
        {"x": np.arange(size, dtype=float), "flag": np.ones(size, dtype=bool)}
    )
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with expect_warning_if(
            PANDAS_GE_31, pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            frame.loc[size, "x"] = 2.0
    pd.testing.assert_series_equal(actual.dtypes, expected.dtypes)
    pd.testing.assert_frame_equal(actual.to_pandas(), expected)
    assert np.isnan(actual.loc[size, "flag"])


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("compatible", [False, True])
def test_partial_boolean_column_expansion(indexer, compatible):
    actual = cudf.DataFrame({"a": [1, 2]})
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        getattr(actual, indexer)[0, "flag"] = True
        logical = np.dtype("object" if compatible else "bool")
        assert actual.dtypes["flag"] == logical
        restored = cudf.DataFrame.deserialize(*actual.serialize())
        assert restored.dtypes["flag"] == logical
        if compatible:
            assert restored.to_pandas()["flag"].iloc[1] is np.nan
    assert actual["flag"].dtype == np.dtype("bool")
    assert actual["flag"].to_arrow().to_pylist() == [True, None]


@pytest.mark.parametrize("value", [None, pd.NA])
@pytest.mark.parametrize("operation", ["loc", "append", "where", "inplace"])
def test_expanded_boolean_missing_replacement(value, operation):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"x": [1, 2]})
        frame.loc[0, "flag"] = True
        series = frame["flag"]
        with pytest.raises(MixedTypeError, match="requires object storage"):
            if operation == "loc":
                series.loc[[0, 1]] = [value, True]
            elif operation == "append":
                series.loc[2] = value
            else:
                series.where(
                    [False, False],
                    [value, True],
                    inplace=operation == "inplace",
                )
        assert series.to_arrow().to_pylist() == [True, None]


@pytest.mark.parametrize("other", [7, [7, 8]])
@pytest.mark.parametrize("inplace", [False, True])
def test_expanded_boolean_integer_replacement(other, inplace):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"x": [1, 2]})
        frame.loc[0, "flag"] = True
        series = frame["flag"]
        with pytest.raises(MixedTypeError, match="requires object storage"):
            series.where([False, True], other, inplace=inplace)
        assert series.to_arrow().to_pylist() == [True, None]


def test_expanded_boolean_nan_replacement():
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"x": [1, 2]})
        frame.loc[0, "flag"] = True
        series = frame["flag"]
        kept = series.where([True, False], [None, True])
        assert kept.to_arrow().to_pylist() == [True, True]
        series.loc[[0, 1]] = series.iloc[::-1].reset_index(drop=True)
        assert series.to_arrow().to_pylist() == [None, True]
        series.loc[[0, 1]] = [False, np.nan]
        other = series.iloc[::-1].reset_index(drop=True)
        replaced = series.where([False, False], other)
        assert replaced.to_arrow().to_pylist() == [None, False]
        series.loc[2] = np.nan
        assert series.to_arrow().to_pylist() == [False, None, None]


@pytest.mark.parametrize(
    "label", [np.int64(2), np.uint8(2), True, np.bool_(True)]
)
def test_loc_range_extension_integer_and_boolean_labels(label):
    boolean = isinstance(label, (bool, np.bool_))
    source = pd.DataFrame({"v": list(range(1 if boolean else 2))})
    frame = cudf.from_pandas(source)
    if isinstance(label, bool):
        for obj in (source, frame):
            with pytest.raises(KeyError, match="single bool"):
                obj.loc[label] = [4]
    elif isinstance(label, np.bool_):
        with pytest.raises(TypeError, match="object storage"):
            frame.loc[label] = [4]
        assert_eq(source, frame)
    else:
        source.loc[label] = [4]
        frame.loc[label] = [4]
        assert isinstance(frame.index, cudf.RangeIndex)
        assert_eq(source, frame)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("key", [(1, "x"), 1])
def test_loc_append_preserves_dtype_warning_write(monkeypatch, key):
    frame = cudf.DataFrame({"other": [0], "x": [1]})
    seen = []

    def on_warning(message, *args, **kwargs):
        if "incompatible dtype" in str(message):
            seen.append(str(message))
            frame.at[0, "other"] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        frame.loc[key] = [2, 1.5] if key == 1 else 1.5

    assert len(seen) == 1
    assert frame.at[0, "other"] == 7
    assert frame.at[1, "x"] == 1.5


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_series_loc_append_rechecks_row_created_by_warning(monkeypatch):
    series = cudf.Series([1])
    seen = []

    def on_warning(message, *args, **kwargs):
        seen.append(str(message))
        series.loc[1] = 2
        series.loc[0] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        # The hook created an integer cell. Replacing it must now obey
        # the existing-row dtype rules and preserve both callback writes.
        with pytest.raises(TypeError, match="Invalid value"):
            series.loc[1] = 1.5

    assert len(seen) == 1
    assert_eq(series, pd.Series([7, 2]))


def test_loc_expansion_keeps_distinct_column_labels():
    labels = pd.Index([2**53, 2**53 + 1, 1.5], dtype=object)
    frame = cudf.DataFrame([[1, 2, 3]], columns=labels)
    frame.loc[1] = 7
    pd.testing.assert_index_equal(frame.columns, labels)
    assert [col.to_arrow().to_pylist() for col in frame._columns] == [
        [1, 7],
        [2, 7],
        [3, 7],
    ]


@pytest.mark.parametrize("same_key", [False, True])
def test_loc_nan_column_with_wide_labels(same_key):
    nan = float("nan")
    frame = cudf.DataFrame({2**53: [1], 2**53 + 1: [2], nan: [3]})
    frame.loc[0, nan if same_key else float("nan")] = 7
    assert [col.to_arrow().to_pylist() for col in frame._columns] == [
        [1],
        [2],
        [7],
    ]


def test_loc_list_row_updates_nan():
    frame = cudf.DataFrame(
        {"a": [1]}, index=cudf.Index([np.nan], nan_as_null=False)
    )
    frame.loc[np.nan] = [9]
    assert_eq(frame, pd.DataFrame({"a": [9]}, index=[np.nan]))


def test_loc_new_column_mixed_index_is_atomic():
    frame = cudf.DataFrame({"a": [1]})
    with pytest.raises(TypeError, match="object storage"):
        frame.loc["0", "new"] = 7
    assert_eq(frame, pd.DataFrame({"a": [1]}))


def test_loc_new_column_preserves_local_times():
    times = cudf.Series(["2006-03-20 12:00"], dtype="datetime64[s]")
    frame = times.dt.tz_localize("America/New_York").to_frame("ts")
    expected = frame.to_pandas()
    frame.loc[0, "new"] = 1
    expected.loc[0, "new"] = 1
    assert_eq(frame, expected)


def test_loc_new_interval_column():
    expected = pd.DataFrame({"a": [1]})
    actual = cudf.from_pandas(expected)
    for frame in [expected, actual]:
        frame.loc[0, "span"] = pd.Interval(0, 1)
    assert_eq(actual, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 empty column expansion"
)
def test_loc_empty_columns_keep_nullable_index():
    frame = cudf.DataFrame(
        index=cudf.Index([2**53 + 1, None], dtype="int64", name="rows")
    )
    frame.loc[7] = 1
    assert frame.index.to_arrow().to_pylist() == [2**53 + 1, None, 7]
    assert frame.index.name == "rows"


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_expansion_old_null_still_warns():
    series = cudf.Series([1, None], dtype="int64")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(
            pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            series.loc[2] = 0.5
    assert series.to_arrow().to_pylist() == [1, None]


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_warning_handler_adds_columns(monkeypatch):
    frame = cudf.DataFrame({"a": [1]})

    def add_column(*args, **kwargs):
        if len(frame.columns) > 2:
            pytest.fail("repeated expansion warning")
        frame[len(frame.columns)] = 1

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", add_column)
        frame.loc[1] = 1.5
    assert len(frame.columns) == 2
    assert frame.at[1, "a"] == 1.5


def test_loc_append_keeps_writes_during_attrs_copy():
    frame = cudf.DataFrame({"a": [1]})

    class Callback:
        def __deepcopy__(self, memo):
            nonlocal count
            count += 1
            if count == 2:
                frame["a"] = 7
            return self

    count = 0
    frame.attrs["callback"] = Callback()
    frame.loc[1] = [2]
    assert frame._columns[0].to_arrow().to_pylist() == [
        7 if count >= 2 else 1,
        2,
    ]


@pytest.mark.parametrize("first", [False, True])
def test_loc_append_ordered_categorical(first):
    if first and not PANDAS_GE_31:
        pytest.skip("pandas 3.1 retains compatible categories")
    grade = pd.Categorical(
        [] if first else ["low"], categories=["low", "high"], ordered=True
    )
    expected = pd.DataFrame({"grade": grade})
    if not first:
        expected["a"] = 1
    actual = cudf.from_pandas(expected)
    for obj in (expected, actual):
        if first:
            obj.loc[0] = ["high"]
        else:
            obj.loc[1, "a"] = 2
    assert_eq(actual, expected)
    assert actual["grade"].min() == expected["grade"].min()


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 restores extension dtypes"
)
@pytest.mark.parametrize(
    "dtype,value",
    [
        ("Int64", 1),
        ("Int32", None),
        ("Int64", pd.NA),
        ("Int64", np.nan),
        ("boolean", True),
        ("Float32", 1.5),
    ],
)
def test_loc_first_row_keeps_extension_dtype(dtype, value):
    expected = pd.DataFrame({"a": pd.Series([], dtype=dtype)})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[0] = [value]
    assert_eq(actual, expected)


@pytest.mark.parametrize("size", [0, 1])
@pytest.mark.parametrize("value", [1.5, np.pi, 16777217.0])
def test_loc_float32_expansion(size, value):
    expected = pd.DataFrame({"a": pd.Series([1] * size, dtype="Float32")})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with expect_warning_if(
            PANDAS_GE_31 and value == 16777217.0,
            pd.errors.Pandas4Warning,
            match="incompatible dtype",
        ):
            frame.loc[size] = [value]
    pd.testing.assert_frame_equal(
        actual.to_pandas(), expected, check_exact=True
    )


@pytest.mark.parametrize("index", [["r"], ["r", "s"], ["r", "r", "s"]])
def test_loc_new_arrow_string_column(index):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": range(len(index))}, index=index)
        frame.loc["r", "new"] = pa.scalar("x")
    assert frame["new"].to_arrow().to_pylist() == [
        "x" if label == "r" else None for label in index
    ]


@pytest.mark.parametrize("left", [2**53, 2**53 + 1])
@pytest.mark.parametrize("size", [1, 2])
def test_loc_new_wide_interval_column(left, size):
    span = pd.Interval(left, left + 1)
    # pandas expands through float64, collapsing one of these bounds.
    with cudf.option_context("mode.pandas_compatible", False):
        frame = cudf.DataFrame({"a": range(size)})
        frame.loc[0, "span"] = span
    result = frame["span"]
    assert result.dtype.subtype == np.dtype("int64")
    assert result.to_arrow().to_pylist() == [
        {"left": left, "right": left + 1},
        *([None] if size > 1 else []),
    ]
    converted = result.to_pandas()
    assert converted.iloc[0] == span
    if size > 1:
        assert pd.isna(converted.iloc[1])


def test_masked_boolean_without_expansion():
    with cudf.option_context("mode.pandas_compatible", True):
        series = cudf.Series([True, None], dtype="bool")
        assert series.iloc[1] is pd.NA
        assert series.to_pandas().iloc[1] is None
        assert series.to_frame().dtypes.iloc[0] == np.dtype("bool")
        assert (series == True).to_arrow().to_pylist() == [True, None]  # noqa: E712


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_warning_hook_preserves_inplace_changes(monkeypatch):
    series = cudf.Series([1])

    def mutate(*args, **kwargs):
        series.index.name = "new"
        series.iloc[:] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", mutate)
        series.loc[1] = 1.5
    expected = pd.Series([7.0, 1.5], index=pd.RangeIndex(2, name="new"))
    assert_eq(series, expected)


@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("values", [[], (), [1]])
def test_loc_zero_columns_list_assignment(row, values):
    expected = pd.DataFrame(index=[0])
    actual = cudf.from_pandas(expected)
    try:
        expected.loc[row] = values
    except ValueError as error:
        with pytest.raises(ValueError, match=str(error)):
            actual.loc[row] = values
    else:
        actual.loc[row] = values
    assert_eq(expected, actual)


@pytest.mark.parametrize("value", [10**18, 2**53 + 2, np.uint64(2**63)])
def test_loc_new_column_exact_integer(value):
    frame = cudf.DataFrame({"a": [1]}, index=["r"])
    frame.loc["r", "new"] = value
    assert int(frame.at["r", "new"]) == int(value)


@pytest.mark.parametrize("label", [np.uint64(2**63), np.uint64(2**63 + 1)])
def test_loc_wide_label_does_not_overwrite_narrow_index(label):
    series = cudf.Series([1], index=cudf.Index([0], dtype="int8"))
    series.loc[label] = 2
    assert series.index.to_arrow().to_pylist() == [0, int(label)]
    assert series.to_arrow().to_pylist() == [1, 2]


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("value", [1.5, [1.5, 2.5]])
def test_loc_warning_hook_creates_row_before_failed_overwrite(
    monkeypatch, value
):
    frame = cudf.DataFrame({"a": [1.0], "b": [2]})

    def insert_row(*args, **kwargs):
        frame.loc[1] = [3.0, 4]

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", insert_row)
        with pytest.raises(TypeError, match="Invalid value"):
            frame.loc[1] = value
    assert_eq(frame, pd.DataFrame({"a": [1.0, 3.0], "b": [2, 4]}))


def test_loc_expansion_with_column_iterator():
    expected = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[2, iter(["a"])] = 5
    assert_eq(actual, expected)


@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("filled", [True, False])
def test_loc_expanded_boolean_cast(copy, filled):
    expected = pd.DataFrame({"a": [1, 2]})
    actual = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", True):
        for frame in (actual, expected):
            frame.loc[0, "flag"] = True
            if filled:
                frame.loc[1, "flag"] = False
        objects = actual.astype({"flag": object}, copy=copy)
        pd.testing.assert_frame_equal(objects.to_pandas(), expected)
        flags = actual["flag"].astype(np.dtype("object"), copy=copy)
        pd.testing.assert_series_equal(flags.to_pandas(), expected["flag"])
        result = actual.astype({"flag": "bool"}, copy=copy)
        assert_eq(result, expected.astype({"flag": "bool"}))
        assert result.dtypes["flag"] == np.dtype("bool")
        assert actual.copy(deep=copy).dtypes["flag"] == np.dtype("object")
        assert_eq(actual, expected)


@pytest.mark.parametrize("as_series", [False, True])
def test_loc_expanded_boolean_equals(as_series):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        expanded = frame["flag" if as_series else ["flag"]].iloc[:1]
        plain = expanded.astype(bool)
        assert not expanded.equals(plain)
        assert not plain.equals(expanded)
        assert expanded.equals(expanded.copy())
        assert expanded._columns[0].equals(
            plain._columns[0], check_dtypes=False
        )


@pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "empty,ignore_index",
    [(None, True), ("expanded", True), ("expanded", False), ("plain", False)],
)
def test_loc_expanded_boolean_concat(dtype, reverse, empty, ignore_index):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        frame.loc[1, "flag"] = False
        expanded = frame["flag"]
        plain = cudf.Series([False], dtype=dtype)
        inputs = [
            plain.iloc[:0] if empty == "plain" else plain,
            expanded.iloc[:0] if empty == "expanded" else expanded,
        ]
        if reverse:
            inputs.reverse()
        actual = cudf.concat(inputs, ignore_index=ignore_index)
        expected = pd.concat(
            [s.to_pandas() for s in inputs], ignore_index=ignore_index
        )
        assert actual.dtype == np.dtype("bool")
        pd.testing.assert_series_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
@pytest.mark.parametrize("values", [[None], [False, None]])
@pytest.mark.parametrize("as_series", [False, True])
def test_loc_expanded_boolean_concat_distinct_nulls(dtype, values, as_series):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        expanded = frame["flag"]
        other = cudf.Series(values, dtype=dtype, name="flag")
        if not as_series:
            expanded, other = expanded.to_frame(), other.to_frame()
        for inputs in ([expanded, other], [other, expanded]):
            with pytest.raises(MixedTypeError):
                cudf.concat(inputs, ignore_index=True)


@pytest.mark.parametrize(
    "dtype",
    ["bool", "boolean", "Int64", "Float64", "int64[pyarrow]", "bool[pyarrow]"],
)
@pytest.mark.parametrize("op", ["eq", "ne"])
def test_loc_expanded_boolean_comparison(dtype, op):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        values = [True, False] if dtype.startswith("bool") else [1, None]
        plain = cudf.Series(values, name="flag", dtype=dtype)
        expanded = frame["flag"]
        for lhs, rhs in ((plain, expanded), (expanded, plain)):
            expected = getattr(lhs.to_pandas(), op)(rhs.to_pandas())
            actual = getattr(lhs, op)(rhs)
            assert_eq(actual, expected)
        assert expanded.isna().sum() == 1


@pytest.mark.parametrize(
    "left,right",
    [
        ("bool", "expanded"),
        ("boolean", "expanded"),
        ("bool[pyarrow]", "expanded"),
        ("expanded", "bool"),
        ("expanded", "expanded"),
        ("bool", "missing"),
        ("missing", "bool"),
        ("empty", "bool"),
        ("bool", "empty"),
    ],
)
def test_loc_expanded_boolean_frame_concat(left, right):
    def make_frame(kind):
        if kind not in {"expanded", "missing", "empty"}:
            return cudf.DataFrame({"flag": cudf.Series([False], dtype=kind)})
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        frame = frame[["flag"]]
        if kind == "empty":
            return frame.iloc[:0]
        return frame.iloc[1:] if kind == "missing" else frame

    with cudf.option_context("mode.pandas_compatible", True):
        inputs = [make_frame(left), make_frame(right)]
        expected = pd.concat(
            [f.to_pandas() for f in inputs], ignore_index=True
        )
        actual = cudf.concat(inputs, ignore_index=True)
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)
        assert actual.dtypes["flag"] == np.dtype("object")
        assert_eq(actual.astype("bool"), expected.astype("bool"))


def test_loc_expanded_boolean_in_frame_constructor():
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        rows = [
            cudf.Series([False], index=[1], name="plain"),
            frame["flag"].iloc[1:],
        ]
        expected = pd.DataFrame([s.to_pandas() for s in rows])
        actual = cudf.DataFrame(rows)
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


def test_loc_empty_interval_row():
    expected = pd.DataFrame(columns=["span"])
    actual = cudf.DataFrame(columns=["span"])
    for frame in (expected, actual):
        frame.loc[0] = [pd.Interval(0, 1)]
    assert_eq(actual, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("box", [list, np.array, pd.Series])
def test_loc_warning_handler_mutates_column_selector(monkeypatch, box):
    frame = cudf.DataFrame({"a": [1], "b": [2]})
    columns = box(["a"])

    def change_column(*args, **kwargs):
        columns[0] = "b"

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", change_column)
        frame.loc[1, columns] = 1.5

    assert columns[0] == "b"
    assert_eq(frame, pd.DataFrame({"a": [1.0, 1.5], "b": [2.0, np.nan]}))


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("gap", [0, 1])
def test_loc_range_extension_at_dtype_limit(width, gap):
    stop = 2 ** (width - 1)
    with cudf.option_context("default_integer_bitwidth", width):
        series = cudf.Series([1], index=cudf.RangeIndex(stop - 1, stop))
        series.loc[np.uint64(stop + gap)] = 2
        assert series.index.dtype.kind in "iu"
        assert series.index.to_arrow().to_pylist() == [stop - 1, stop + gap]


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_warning_handler_mutates_values(monkeypatch):
    frame = cudf.DataFrame({"a": [1]})
    values = [1.5]

    def change_value(*args, **kwargs):
        values[0] = 2
        frame.at[0, "a"] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", change_value)
        frame.loc[1] = values
    assert values == [2]
    assert_eq(frame, pd.DataFrame({"a": [7.0, 1.5]}))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize(
    "dtype,swap", [("int32", True), ("int64", True), ("int64", False)]
)
def test_loc_warning_handler_changes_promotion(monkeypatch, dtype, swap):
    frame = cudf.DataFrame({"a": np.array([1], dtype=dtype), "b": [2.0]})

    def change_dtypes(*args, **kwargs):
        if swap:
            frame["a"] = frame["a"].astype("float64")
        frame["b"] = frame["b"].astype("int64")

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", change_dtypes)
        with pytest.raises(RuntimeError, match="dtype promotion"):
            frame.loc[1] = [1.5, 2.5]
    assert_eq(frame, pd.DataFrame({"a": [1.0] if swap else [1], "b": [2]}))


@pytest.mark.parametrize("dtypes", [{}, {"a": "float64"}, {"flag": object}])
def test_loc_expanded_boolean_noop_cast_is_independent(dtypes):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        result = frame.astype(dtypes, copy=False)
        result.at[0, "flag"] = False
        assert frame.at[0, "flag"]
        assert not result.at[0, "flag"]
        assert (
            frame.dtypes["flag"] == result.dtypes["flag"] == np.dtype(object)
        )


def test_loc_expanded_boolean_to_numpy():
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        for obj in (frame["flag"], frame[["flag"]]):
            result = obj.to_numpy().ravel()
            assert result.dtype == np.dtype(object)
            assert result[0] is True
            assert np.isnan(result[1])


@pytest.mark.parametrize("dtype", ["int64", "Int8", "UInt8"])
@pytest.mark.parametrize("label", [0.0, 0.5, np.float32(-0.5), 256])
def test_loc_numeric_label_on_integer_index(dtype, label):
    expected = pd.DataFrame(
        {"a": [10, 20, 30]}, index=pd.Index([0, 2, 5], dtype=dtype)
    )
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[label, "new"] = 7
    assert_eq(actual, expected)


@pytest.mark.parametrize("label", [0.0, 0.5, 256])
def test_series_loc_nullable_integer_index(label):
    expected = pd.Series([10, 20, 30], index=pd.Index([0, 2, 5], dtype="Int8"))
    actual = cudf.from_pandas(expected)
    for series in (expected, actual):
        series.loc[label] = 7
    assert_eq(actual, expected)


def test_loc_new_column_float32_index():
    expected = pd.DataFrame(
        {"a": [10]}, index=pd.Index([1.0], dtype="float32")
    )
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[1.0 + 2**-25, "new"] = 7
    assert_eq(actual, expected)


def test_select_dtypes_float64_does_not_match_integer():
    actual = cudf.DataFrame({"i": [1], "f": [1.5]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_eq(
            actual.select_dtypes(include=np.dtype("float64")), actual[["f"]]
        )


@pytest.mark.parametrize("na_value", [None, pd.NA])
def test_loc_expanded_boolean_to_numpy_mixed_missing(na_value):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"x": [1.0, None]})
        frame.loc[0, "flag"] = True
        frame["valid_nan"] = cudf.Series([1.0, np.nan], nan_as_null=False)
        frame["integer"] = cudf.Series([1, None], dtype="Int64")
        frame["text"] = cudf.Series(["a", None], dtype="string")
        frame["complete"] = [1, 2]
        result = frame.to_numpy(na_value=na_value)
    assert result[0].tolist() == [1.0, True, 1.0, 1, "a", 1]
    assert all(value is na_value for value in result[1, :-1])
    assert result[1, -1] == 2


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_loc_expanded_boolean_to_numpy_with_temporal(kind):
    expected = pd.DataFrame(
        {"time": np.array([1, "NaT"], dtype=f"{kind}[ns]")}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(expected)
        for frame in (expected, actual):
            frame.loc[0, "flag"] = True
        result = actual.to_numpy()
        for value in (None, pd.NA, np.nan, -1, "missing"):
            temporal, flag = actual.to_numpy(na_value=value)[1]
            if value is None or value is pd.NA:
                assert temporal is flag is value
            else:
                np.testing.assert_equal(temporal, value)
                np.testing.assert_equal(flag, value)
    assert result[0, 0] == expected.to_numpy()[0, 0]
    assert result[1, 0] is pd.NaT
    assert result[0, 1] is True
    assert np.isnan(result[1, 1])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "rows", [slice(None), slice(1), slice(1, None), slice(0)]
)
def test_loc_expanded_boolean_melt(reverse, rows):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"plain": [False, True]})
        frame.loc[0, "flag"] = True
        source = pd.DataFrame(
            {
                "flag": pd.Series([True, np.nan], dtype=object),
                "plain": [False, True],
            }
        )
        names = ["flag", "plain"] if reverse else ["plain", "flag"]
        expected = source.iloc[rows].melt(value_vars=names)
        actual = frame.iloc[rows].melt(value_vars=names)
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("reverse", [True, False])
def test_loc_empty_expanded_boolean_concat_with_numbers(reverse):
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        inputs = [cudf.Series([42]), frame["flag"].iloc[:0]]
        if reverse:
            inputs.reverse()
        with pytest.raises(MixedTypeError):
            cudf.concat(inputs, ignore_index=True)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("a,b", [("a", "b"), (True, False)])
def test_loc_warning_handler_reorders_columns(monkeypatch, mask, a, b):
    frame = cudf.DataFrame({a: [1], b: [2]})

    def reorder(*args, **kwargs):
        frame[a] = frame.pop(a)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", reorder)
        if mask:
            frame.loc[1, [True, False]] = 1.5
        else:
            frame.loc[1] = [1.5, 2.5]
    assert_eq(
        frame,
        pd.DataFrame({b: [2.0, np.nan if mask else 2.5], a: [1.0, 1.5]}),
    )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("removed", ["a", "b"])
def test_loc_warning_handler_removes_column(monkeypatch, removed):
    frame = cudf.DataFrame(
        {"a": cudf.Series([1, None], dtype="int64"), "b": [2, 3]}
    )

    def remove(*args, **kwargs):
        frame.pop(removed)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", remove)
        if removed == "a":
            with pytest.raises(RuntimeError, match="target columns"):
                frame.loc[2, "a"] = 1.5
            assert_eq(frame, pd.DataFrame({"b": [2, 3]}))
        else:
            frame.loc[2, "a"] = 1.5
            assert frame["a"].to_arrow().to_pylist() == [1.0, None, 1.5]
