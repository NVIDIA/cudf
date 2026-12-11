# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import deque

import pandas as xpd
import pandas._testing as tm
import pytest

pd = xpd._fsproxy_slow


def test_str_cat_iterator_flags():
    series = xpd.Series(["a", "b", "c", "d"])
    other = xpd.Series(["d", "a", "e", "b"], index=[3, 0, 4, 1])
    result = series.str.cat(
        iter([other, series.to_numpy()]), join="outer", na_rep="-"
    )
    expected = pd.Series(["aaa", "bbb", "c-c", "ddd", "-e-"])
    tm.assert_series_equal(result, expected)


@pytest.mark.parametrize("allow_duplicates", [True, False])
def test_concat_opaque_iterable_flags(allow_duplicates, monkeypatch):
    def make_frames(module):
        return deque(
            module.DataFrame({"a": [value]}).set_flags(
                allows_duplicate_labels=allow_duplicates
            )
            for value in (1, 2)
        )

    expected = pd.concat(make_frames(pd), ignore_index=True)
    inputs = make_frames(xpd)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.concat(inputs, ignore_index=True)
    assert (
        result.flags.allows_duplicate_labels
        == expected.flags.allows_duplicate_labels
    )
    assert result.to_dict("list") == expected.to_dict("list")
