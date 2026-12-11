# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
import struct
import zoneinfo

import numpy as np
import pandas as pd
import pytest

import cudf


@pytest.fixture
def tzpath(tmp_path):
    original = zoneinfo.TZPATH
    zoneinfo.reset_tzpath((str(tmp_path), *original))
    try:
        yield tmp_path
    finally:
        zoneinfo.reset_tzpath(original)


@pytest.mark.parametrize(
    "abbreviation,offset,footer",
    [
        ("EST", -5, "EST5EDT,M3.2.0,M11.1.0"),
        ("AEST", 10, "AEST-10AEDT,M10.1.0,M4.1.0/3"),
        ("FIX", 3, "FIX-3"),
    ],
)
def test_timezone_with_only_a_posix_footer(
    tzpath, abbreviation, offset, footer
):
    name = f"Test/{abbreviation}Footer"
    path = tzpath / name
    path.parent.mkdir()
    abbr = abbreviation.encode() + b"\0"
    # Two TZif v2 blocks, each with one type and no explicit transitions.
    block = (
        b"TZif2"
        + bytes(15)
        + struct.pack(">6I", 0, 0, 0, 0, 1, len(abbr))
        + struct.pack(">lBB", offset * 3600, 0, 0)
        + abbr
    )
    path.write_bytes(block * 2 + b"\n" + footer.encode() + b"\n")
    zone = zoneinfo.ZoneInfo(name)
    values = np.array(
        [
            f"{year}-{month}-15"
            for year in (1960, 2024, 2400)
            for month in ("01", "07")
        ],
        dtype="datetime64[s]",
    )
    utc = datetime.timezone.utc
    as_utc = [
        v.replace(tzinfo=zone).astimezone(utc).replace(tzinfo=None)
        for v in values.tolist()
    ]
    as_local = [
        v.replace(tzinfo=utc).astimezone(zone).replace(tzinfo=None)
        for v in values.tolist()
    ]
    actual = cudf.DatetimeIndex(values)
    np.testing.assert_array_equal(
        actual.tz_localize(zone)._column._utc_time.to_numpy(),
        np.array(as_utc, dtype=values.dtype),
    )
    np.testing.assert_array_equal(
        actual.tz_localize("UTC")
        .tz_convert(zone)
        .tz_localize(None)
        ._column.to_numpy(),
        np.array(as_local, dtype=values.dtype),
    )
    if abbreviation != "FIX":
        # The same local times are skipped or repeated 400 years apart.
        changes = (
            ("03-10T02:30", "11-03T01:30")
            if offset < 0
            else ("10-06T02:30", "04-07T02:30")
        )
        local = np.array(
            [
                f"{year}-{change}"
                for year in (1624, 2024, 2424)
                for change in changes
            ],
            dtype="datetime64[s]",
        )
        result = cudf.DatetimeIndex(local).tz_localize(zone)
        assert result._column.null_count == len(local)


def test_historical_moscow_transition():
    index = pd.date_range("2011-03-26 23:00", periods=3, freq="h", tz="UTC")
    expected = index.tz_convert("Europe/Moscow")
    actual = cudf.from_pandas(index).tz_convert("Europe/Moscow")
    pd.testing.assert_index_equal(actual.to_pandas(), expected)
    np.testing.assert_array_equal(
        actual.hour.to_numpy(), expected.hour.to_numpy()
    )
