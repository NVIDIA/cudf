# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import pyarrow as pa
import pytest
from utils import assert_column_eq

import pylibcudf as plc


def _dictionary(indices, keys):
    return pa.DictionaryArray.from_arrays(
        pa.array(indices, type=pa.int32()), pa.array(keys, type=pa.string())
    )


def test_remove_unused_keys_remaps_indices():
    col = plc.Column.from_arrow(_dictionary([2, 0, 2], ["a", "b", "c"]))

    got = plc.dictionary.update_keys.remove_unused_keys(col)

    assert_column_eq(_dictionary([1, 0, 1], ["a", "c"]), got)


def test_remove_unused_keys_keeps_nulls():
    col = plc.Column.from_arrow(_dictionary([1, None], ["a", "b"]))

    got = plc.dictionary.update_keys.remove_unused_keys(col)

    assert_column_eq(_dictionary([0, None], ["b"]), got)


def test_remove_unused_keys_empty():
    col = plc.Column.from_arrow(_dictionary([], ["a"]))

    got = plc.dictionary.update_keys.remove_unused_keys(col)

    assert_column_eq(_dictionary([], []), got)


def test_remove_unused_keys_non_dictionary_raises():
    col = plc.Column.from_arrow(pa.array(["a"]))

    with pytest.raises(
        TypeError,
        match=re.escape(
            "dictionary_column must be a DICTIONARY32 column, got <type_id.STRING: 23>"
        ),
    ):
        plc.dictionary.update_keys.remove_unused_keys(col)
