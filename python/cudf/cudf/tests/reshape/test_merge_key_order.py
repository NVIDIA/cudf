# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "kwargs", [{}, {"on": "k"}, {"left_on": "k", "right_on": "k"}]
)
def test_merge_unused_suffixes(kwargs):
    left = cudf.DataFrame({"k": [1], "a": [2]})
    right = cudf.DataFrame({"k": [1], "b": [3]})
    assert_eq(
        left.merge(right, suffixes=(), **kwargs),
        left.to_pandas().merge(right.to_pandas(), suffixes=(), **kwargs),
    )
    with pytest.raises(ValueError, match="unpack"):
        left.merge(left, on="k", suffixes=())


def test_merge_missing_suffix():
    frame = cudf.DataFrame({"x": [1]})
    suffixes = cudf.Index([pd.NA, "_r"], dtype="string[pyarrow]")
    with pytest.raises(TypeError, match="boolean value of NA is ambiguous"):
        frame.merge(
            frame, left_index=True, right_index=True, suffixes=suffixes
        )


@pytest.mark.parametrize("how", ["inner", "right"])
@pytest.mark.parametrize("suffixes", [(None, "_r"), ("_l", "_r")])
def test_merge_suffixed_key_dtype(how, suffixes):
    left = pd.DataFrame({"k": [1, 2], "r": [1 + 2**-40, None]})
    right = pd.DataFrame({"r": np.array([1, 2], dtype="float32")})
    kwargs = dict(left_on="k", right_on="r", suffixes=suffixes, how=how)
    result = cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs)
    pd.testing.assert_frame_equal(
        result.to_pandas(), left.merge(right, **kwargs), check_exact=True
    )


@pytest.mark.parametrize("key", [0, "", "k"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_merge_ambiguous_on(key, side):
    frame = cudf.DataFrame({key: [1]}, index=cudf.Index([2], name=key))
    other = cudf.DataFrame({key: [1]})
    left, right = (frame, other) if side == "left" else (other, frame)
    with pytest.raises(
        ValueError, match="both an index level and a column label"
    ):
        left.merge(right, on=key)


def test_merge_unnamed_levels_do_not_shadow_column():
    left = pd.DataFrame({0: [1]}, index=pd.MultiIndex.from_tuples([(1, 2)]))
    right = pd.DataFrame({0: [1]})
    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), on=0),
        left.merge(right, on=0),
    )


@pytest.mark.parametrize("key", [0, ""])
@pytest.mark.parametrize("how", ["left", "right"])
def test_merge_index_only_scalar_key(key, how):
    left = pd.DataFrame({"x": [1]}, index=pd.Index([2], name=key))
    right = pd.DataFrame({key: [2], "y": [3]})
    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), how=how, on=key),
        left.merge(right, how=how, on=key),
    )


@pytest.mark.parametrize("key", [0, ""])
def test_merge_right_scalar_key(key):
    left = pd.DataFrame({key: [1], "v": [2]})
    right = pd.DataFrame({key: [1], "v": [3]})
    assert_eq(
        cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how="right", on=key
        ),
        left.merge(right, how="right", on=key),
    )


@pytest.mark.parametrize("how", ["inner", "right"])
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("payload", [False, True])
def test_merge_named_index_key_order(how, repeated, payload):
    columns = pd.DataFrame({"payload": [1], "k": [7]})
    indexed = pd.DataFrame(
        {"r": [2]} if payload else {}, index=pd.Index([7], name="k")
    )
    left, right = (columns, indexed) if how == "right" else (indexed, columns)
    kwargs = {"on": ["k", "k"] if repeated else "k", "how": how}
    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs),
        left.merge(right, **kwargs),
    )


@pytest.mark.parametrize(
    "left_on, right_on", [(["x", "k"], ["y", "k"]), (["k", "x"], ["k", "y"])]
)
def test_right_merge_mixed_key_order(left_on, right_on):
    left = pd.DataFrame({"x": [1], "k": [2], "a": [3]}).set_index(["x", "k"])
    right = pd.DataFrame({"y": [1], "k": [2], "b": [4]}).set_index("y")
    kwargs = {"how": "right", "left_on": left_on, "right_on": right_on}
    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs),
        left.merge(right, **kwargs),
    )


@pytest.mark.parametrize("how", ["inner", "right"])
@pytest.mark.parametrize("extra", [False, True])
def test_merge_named_level_after_differently_named_key(extra, how):
    keys = ["g", "key"]
    left = pd.DataFrame(
        index=pd.MultiIndex.from_tuples([("g", 1)], names=keys)
    )
    data = {"v": [2]} if extra else {}
    right = pd.DataFrame({**data, "other": ["g"], "key": [1]})
    kwargs = {"left_on": keys, "right_on": ["other", "key"], "how": how}
    expected = left.merge(right, **kwargs)
    actual = cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs)
    assert_eq(expected, actual)


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "key,suffixes", [("k", ("_x", "_y")), (7, ("_l", "")), (7, ("", "_r"))]
)
def test_suffixed_index_join_keeps_payloads(how, reverse, key, suffixes):
    left = pd.DataFrame({key: [99]}, index=pd.Index([1], name="x"))
    right = pd.DataFrame({key: [2]})
    if reverse:
        left, right = right, left
        kwargs = {"left_on": key, "right_index": True}
    else:
        kwargs = {"left_index": True, "right_on": key}
    expected = left.merge(right, how=how, suffixes=suffixes, **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how=how, suffixes=suffixes, **kwargs
        )
    assert_eq(actual, expected)
