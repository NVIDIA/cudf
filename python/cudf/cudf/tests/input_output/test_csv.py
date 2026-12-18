# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import codecs
import csv
import gzip
import os
import re
import shutil
from io import BytesIO, StringIO
from itertools import pairwise
from unittest.mock import patch

import cupy as cp
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf import read_csv
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.fixture(scope="module")
def pd_mixed_dataframe():
    return pd.DataFrame(
        {
            "Integer": [2345, 11987, 9027, 9027],
            "Date": ["18/04/1995", "14/07/1994", "07/06/2006", "16/09/2005"],
            "Float": [9.001, 8.343, 6, 2.781],
            "Integer2": [2345, 106, 2088, 789277],
            "Category": ["M", "F", "F", "F"],
            "String": ["Alpha", "Beta", "Gamma", "Delta"],
            "Boolean": [True, False, True, False],
        }
    )


@pytest.fixture(scope="module")
def cudf_mixed_dataframe(pd_mixed_dataframe):
    return cudf.from_pandas(pd_mixed_dataframe)


@pytest.fixture(scope="module")
def gdf_np_dtypes():
    gdf_dtypes = [
        "float",
        "float32",
        "double",
        "float64",
        "int8",
        "short",
        "int16",
        "int",
        "int32",
        "long",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    ]

    np_dtypes = [
        np.float32,
        np.float32,
        np.float64,
        np.float64,
        np.int8,
        np.int16,
        np.int16,
        np.int32,
        np.int32,
        np.int64,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    ]
    return dict(zip(gdf_dtypes, np_dtypes, strict=True))


@pytest.fixture(scope="module")
def numeric_extremes_dataframe(gdf_np_dtypes):
    data = {}
    for typ, np_type in gdf_np_dtypes.items():
        if np.dtype(np_type).kind in "iu":
            itype = np.iinfo(np_type)
            extremes = [0, +1, -1, itype.min, itype.max]
            data[typ] = np.array(extremes * 4).astype(np_type)[:20]
        else:
            ftype = np.finfo(np_type)
            extremes = [
                0.0,
                -0.0,
                +1,
                -1,
                np.nan,
                -np.nan,
                # ftype.min, # TODO enable after fixing truncation issue #6235
                # ftype.max, # TODO enable after fixing truncation issue #6235
                np_type(np.inf),
                -np_type(np.inf),
                ftype.eps,
                ftype.epsneg,
                ftype.tiny,
                -ftype.eps,
                -ftype.epsneg,
                -ftype.tiny,
            ]
            data[typ] = np.array(extremes * 4, dtype=np_type)[:20]
    return pd.DataFrame(data)


def test_csv_reader_numeric_data(numeric_types_as_str, tmp_path):
    fname = tmp_path / "tmp_csvreader_file1.csv"

    df = pd.DataFrame(
        {"col1": [1, 2, 3], "col2": [4, 5, 6]},
    ).astype(numeric_types_as_str)
    df.to_csv(fname, index=False, header=False)

    dtypes = [df[k].dtype for k in df.columns]
    out = read_csv(str(fname), names=list(df.columns.values), dtype=dtypes)

    assert len(out.columns) == len(df.columns)
    assert_eq(df, out)


@pytest.mark.skip(
    reason="Disabled until https://github.com/NVIDIA/cudf/pull/22094 is fixed"
)
@pytest.mark.parametrize("parse_dates", [["date2"], [0], ["date1", 1, "bad"]])
def test_csv_reader_datetime(parse_dates):
    df = pd.DataFrame(
        {
            "col1": [
                "31/10/2010",
                "05/03/2001",
                "20/10/1994",
                "18/10/1990",
                "1/1/1970",
                "2016-04-30T01:02:03.000",
                "2038-01-19 03:14:07",
            ],
            "col2": [
                "18/04/1995",
                "14 / 07 / 1994",
                "07/06/2006",
                "16/09/2005",
                "2/2/1970",
                "2007-4-30 1:6:40.000PM",
                "2038-01-19 03:14:08",
            ],
            "col3": [
                "1 Jan",
                "2 January 1994",
                "Feb 2002",
                "31-01-2000",
                "1-1-1996",
                "15-May-2009",
                "21-Dec-3262",
            ],
        }
    )
    buffer = df.to_csv(index=False, header=False)

    gdf = read_csv(
        StringIO(buffer),
        names=["date1", "date2", "bad"],
        parse_dates=parse_dates,
        dayfirst=True,
    )
    # Need to used `date_format='mixed'`,
    # https://github.com/pandas-dev/pandas/issues/53355
    pdf = pd.read_csv(
        StringIO(buffer),
        names=["date1", "date2", "bad"],
        parse_dates=parse_dates,
        dayfirst=True,
        date_format="mixed",
    )

    assert_eq(gdf, pdf)


@pytest.mark.parametrize("p_arg", ["delimiter", "sep"])
@pytest.mark.parametrize("c_arg", ["sep", "delimiter"])
def test_csv_reader_mixed_data_delimiter_sep(
    tmp_path, p_arg, c_arg, pd_mixed_dataframe
):
    pandas_arg = {p_arg: "|"}
    cudf_arg = {c_arg: "|"}
    fname = tmp_path / "tmp_csvreader_file3.csv"

    pd_mixed_dataframe.to_csv(fname, sep="|", index=False, header=False)

    gdf1 = read_csv(
        str(fname),
        names=["1", "2", "3", "4", "5", "6", "7"],
        dtype=[
            "int64",
            "datetime64[ns]",
            "float64",
            "int64",
            "category",
            "str",
            "bool",
        ],
        dayfirst=True,
        **cudf_arg,
    )
    gdf2 = read_csv(
        str(fname),
        names=["1", "2", "3", "4", "5", "6", "7"],
        dtype=[
            "int64",
            "datetime64[ns]",
            "float64",
            "int64",
            "category",
            "str",
            "bool",
        ],
        dayfirst=True,
        **pandas_arg,
    )

    pdf = pd.read_csv(
        fname,
        names=["1", "2", "3", "4", "5", "6", "7"],
        parse_dates=[1],
        dayfirst=True,
        **pandas_arg,
    )

    assert len(gdf1.columns) == len(pdf.columns)
    assert len(gdf2.columns) == len(pdf.columns)
    assert_eq(gdf1, gdf2)


@pytest.mark.parametrize("use_list", [False, True])
def test_csv_reader_dtype_list(use_list):
    df = pd.DataFrame(
        {"col1": [1, 2, 3], "col2": [4, 5, 6]},
    ).astype(np.float32)
    buffer = df.to_csv(index=False, header=False)

    # PANDAS doesn't list but cudf does (treated as implied ordered dict)
    # Select first column's dtype if non-list; expect the same dtype for all
    if use_list:
        dtypes = [df[k].dtype for k in df.columns]
    else:
        dtypes = df[df.columns[0]].dtype

    gdf = read_csv(StringIO(buffer), dtype=dtypes, names=df.columns)

    assert_eq(gdf, df)


@pytest.mark.parametrize("use_names", [False, True])
def test_csv_reader_dtype_dict(use_names, gdf_np_dtypes):
    # Save with the column header if not explicitly specifying a list of names
    df = pd.DataFrame(
        {
            typ: np.zeros(3, dtype=np_type)
            for typ, np_type in gdf_np_dtypes.items()
        }
    )
    buffer = df.to_csv(index=False, header=not use_names)
    dtypes = df.dtypes.to_dict()
    names = list(gdf_np_dtypes.keys()) if use_names else None
    gdf = read_csv(StringIO(buffer), dtype=dtypes, names=names)
    pdf = pd.read_csv(StringIO(buffer), dtype=dtypes, names=names)

    assert_eq(gdf, pdf)


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
@pytest.mark.parametrize("use_names", [True, False])
def test_csv_reader_dtype_extremes(use_names, numeric_extremes_dataframe):
    # Save with the column header if not explicitly specifying a list of names
    df = numeric_extremes_dataframe
    buffer = df.to_csv(index=False, header=not use_names)
    dtypes = df.dtypes.to_dict()
    names = df.columns.to_list() if use_names else None

    gdf = read_csv(StringIO(buffer), dtype=dtypes, names=names)
    pdf = pd.read_csv(StringIO(buffer), dtype=dtypes, names=names)

    assert_eq(gdf, pdf)


def test_csv_reader_skiprows_skipfooter(tmp_path, pd_mixed_dataframe):
    fname = tmp_path / "tmp_csvreader_file5.csv"

    pd_mixed_dataframe.to_csv(
        fname, columns=["Integer", "Date", "Float"], index=False, header=False
    )

    # Using engine='python' to eliminate pandas warning of using python engine.
    df_out = pd.read_csv(
        fname,
        names=["1", "2", "3"],
        parse_dates=[1],
        dayfirst=True,
        skiprows=1,
        skipfooter=1,
        engine="python",
    )
    out = read_csv(
        str(fname),
        names=["1", "2", "3"],
        dtype=["int64", "datetime64[ns]", "float64"],
        skiprows=1,
        skipfooter=1,
        dayfirst=True,
    )

    assert len(out.columns) == len(df_out.columns)
    assert len(out) == len(df_out)

    assert_eq(df_out, out, check_dtype=False)


def test_csv_reader_negative_vals(tmp_path):
    fname = tmp_path / "tmp_csvreader_file6.csv"

    names = ["0", "1", "2"]
    dtypes = ["float32", "float32", "float32"]
    lines = [
        ",".join(names),
        "-181.5060,-185.37000,-3",
        "-127.6300,-230.54600,-9",
    ]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    zero = [-181.5060, -127.6300]
    one = [-185.370, -230.54600]
    two = [-3, -9]

    df = read_csv(str(fname), names=names, dtype=dtypes, skiprows=1)

    np.testing.assert_allclose(zero, df["0"].to_numpy())
    np.testing.assert_allclose(one, df["1"].to_numpy())
    np.testing.assert_allclose(two, df["2"].to_numpy())


def test_csv_reader_strings(tmp_path):
    fname = tmp_path / "tmp_csvreader_file7.csv"

    names = ["text", "int"]
    dtypes = ["str", "int"]
    lines = [",".join(names), "a,0", "b,0", "c,0", "d,0"]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    df = read_csv(
        str(fname),
        names=names,
        dtype=dtypes,
        skiprows=1,
        decimal=".",
        thousands="'",
    )

    assert len(df.columns) == 2
    assert df["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df["int"].dtype == np.dtype("int64")
    assert df["text"][0] == "a"
    assert df["text"][1] == "b"
    assert df["text"][2] == "c"
    assert df["text"][3] == "d"


def test_csv_reader_strings_quotechars(tmp_path):
    fname = tmp_path / "tmp_csvreader_file8.csv"

    names = ["text", "int"]
    dtypes = ["str", "int"]
    lines = [",".join(names), '"a,\n",0', '"b ""c"" d",0', "e,0", '"f,,!.,",0']

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    df = read_csv(
        str(fname),
        names=names,
        dtype=dtypes,
        skiprows=1,
        quotechar='"',
        quoting=1,
    )

    assert len(df.columns) == 2
    assert df["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df["int"].dtype == np.dtype("int64")
    assert df["text"][0] == "a,\n"
    assert df["text"][1] == 'b "c" d'
    assert df["text"][2] == "e"
    assert df["text"][3] == "f,,!.,"


def test_csv_reader_usecols_int_char(tmp_path, pd_mixed_dataframe):
    fname = tmp_path / "tmp_csvreader_file10.csv"
    pd_mixed_dataframe.to_csv(
        fname,
        columns=["Integer", "Date", "Float", "Integer2"],
        index=False,
        header=False,
    )

    df_out = pd.read_csv(fname, usecols=[0, 1, 3])
    out = read_csv(fname, usecols=[0, 1, 3])

    assert len(out.columns) == len(df_out.columns)
    assert len(out) == len(df_out)
    assert_eq(df_out, out, check_names=False)


@pytest.mark.parametrize(
    "buffer",
    [
        "abc,ABC,abc,abcd,abc\n1,2,3,4,5\n",
        "A,A,A.1,A,A.2,A,A.4,A,A\n1,2,3.1,4,a.2,a,a.4,a,a",
        "A,A,A.1,,Unnamed: 4,A,A.4,A,A\n1,2,3.1,4,a.2,a,a.4,a,a",
    ],
)
@pytest.mark.parametrize("mangle_dupe_cols", [True, False])
def test_csv_reader_mangle_dupe_cols(buffer, mangle_dupe_cols):
    # Default: mangle_dupe_cols=True
    cu_df = read_csv(StringIO(buffer), mangle_dupe_cols=mangle_dupe_cols)
    if mangle_dupe_cols:
        pd_df = pd.read_csv(StringIO(buffer))
    else:
        # Pandas does not support mangle_dupe_cols=False
        head = buffer.split("\n")[0].split(",")
        first_cols = np.unique(head, return_index=True)[1]
        pd_df = pd.read_csv(StringIO(buffer), usecols=first_cols)
    assert_eq(cu_df, pd_df)


def test_csv_reader_float_decimal(tmp_path):
    fname = tmp_path / "tmp_csvreader_file12.csv"

    names = ["basic_32", "basic_64", "round", "decimal_only", "precision"]
    dtypes = ["float32", "float64", "float64", "float32", "float64"]
    lines = [
        ";".join(names),
        "1,2;1234,5678;12345;0,123;-73,98007199999998",
        "3,4;3456,7890;67890;,456;1,7976931348623157e+307",
        "5,6e0;0,5679e2;1,2e10;0,07e-001;0,0",
    ]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    basic_32_ref = [1.2, 3.4, 5.6]
    basic_64_ref = [1234.5678, 3456.7890, 56.79]
    round_ref = [12345, 67890, 12000000000]
    decimal_only_ref = [0.123, 0.456, 0.007]
    precision_ref = [-73.98007199999998, 1.7976931348623157e307, 0.0]

    df = read_csv(
        str(fname),
        names=names,
        dtype=dtypes,
        skiprows=1,
        delimiter=";",
        decimal=",",
    )

    np.testing.assert_allclose(basic_32_ref, df["basic_32"].to_numpy())
    np.testing.assert_allclose(basic_64_ref, df["basic_64"].to_numpy())
    np.testing.assert_allclose(round_ref, df["round"].to_numpy())
    np.testing.assert_allclose(decimal_only_ref, df["decimal_only"].to_numpy())
    np.testing.assert_allclose(precision_ref, df["precision"].to_numpy())


def test_csv_reader_NaN_values():
    names = dtypes = ["float32"]
    empty_cells = '\n""\n'
    default_na_cells = (
        "#N/A\n#N/A N/A\n#NA\n-1.#IND\n"
        "-1.#QNAN\n-NaN\n-nan\n1.#IND\n"
        "1.#QNAN\nN/A\n<NA>\nNA\nNULL\n"
        "NaN\nn/a\nnan\nnull\n"
    )
    custom_na_cells = "NV_NAN\nNotANumber\n"
    all_cells = empty_cells + default_na_cells + custom_na_cells
    custom_na_values = ["NV_NAN", "NotANumber"]

    # test default NA values. empty cells should also yield NaNs
    gdf = read_csv(
        StringIO(default_na_cells + empty_cells), names=names, dtype=dtypes
    )
    pdf = pd.read_csv(
        StringIO(default_na_cells + empty_cells), names=names, dtype=np.float32
    )
    assert_eq(pdf, gdf)

    # custom NA values
    gdf = read_csv(
        StringIO(all_cells),
        names=names,
        dtype=dtypes,
        na_values=custom_na_values,
    )
    pdf = pd.read_csv(
        StringIO(all_cells),
        names=names,
        dtype=np.float32,
        na_values=custom_na_values,
    )
    assert_eq(pdf, gdf)

    # custom NA values
    gdf = read_csv(
        StringIO(empty_cells + default_na_cells + "_NAA_\n"),
        names=names,
        dtype=dtypes,
        na_values="_NAA_",
    )
    pdf = pd.read_csv(
        StringIO(empty_cells + default_na_cells + "_NAA_\n"),
        names=names,
        dtype=np.float32,
        na_values="_NAA_",
    )
    assert_eq(pdf, gdf)

    # data type detection should evaluate the column to int8 (all nulls)
    gdf = read_csv(
        StringIO(all_cells),
        header=None,
        na_values=custom_na_values,
    )
    assert gdf.dtypes.iloc[0] == "int8"
    assert all(gdf["0"][idx] is cudf.NA for idx in range(len(gdf["0"])))

    # data type detection should evaluate the column to StringDtype if some nulls
    gdf = read_csv(StringIO(all_cells), header=None)
    assert gdf.dtypes.iloc[0] == pd.StringDtype(na_value=np.nan)


def test_csv_reader_thousands(tmp_path):
    fname = tmp_path / "tmp_csvreader_file13.csv"

    names = dtypes = [
        "float32",
        "float64",
        "int32",
        "int64",
        "uint32",
        "uint64",
    ]
    lines = [
        ",".join(names),
        "1'234.5, 1'234.567, 1'234'567, 1'234'567'890,\
                1'234'567, 1'234'567'890",
        "12'345.6, 123'456.7, 12'345, 123'456'789, 12'345, 123'456'789",
    ]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    f32_ref = [1234.5, 12345.6]
    f64_ref = [1234.567, 123456.7]
    int32_ref = [1234567, 12345]
    int64_ref = [1234567890, 123456789]
    uint32_ref = [1234567, 12345]
    uint64_ref = [1234567890, 123456789]

    df = read_csv(
        str(fname), names=names, dtype=dtypes, skiprows=1, thousands="'"
    )

    np.testing.assert_allclose(f32_ref, df["float32"].to_numpy())
    np.testing.assert_allclose(f64_ref, df["float64"].to_numpy())
    np.testing.assert_allclose(int32_ref, df["int32"].to_numpy())
    np.testing.assert_allclose(int64_ref, df["int64"].to_numpy())
    np.testing.assert_allclose(uint32_ref, df["uint32"].to_numpy())
    np.testing.assert_allclose(uint64_ref, df["uint64"].to_numpy())


def test_csv_reader_buffer_strings():
    names = ["text", "int"]
    dtypes = ["str", "int"]
    lines = [",".join(names), "a,0", "b,0", "c,0", "d,0"]

    buffer = "\n".join(lines)

    df = read_csv(StringIO(buffer), names=names, dtype=dtypes, skiprows=1)
    assert len(df.columns) == 2
    assert df["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df["int"].dtype == np.dtype("int64")
    assert df["text"][0] == "a"
    assert df["text"][1] == "b"
    assert df["text"][2] == "c"
    assert df["text"][3] == "d"

    df2 = read_csv(
        BytesIO(str.encode(buffer)), names=names, dtype=dtypes, skiprows=1
    )
    assert len(df2.columns) == 2
    assert df2["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df2["int"].dtype == np.dtype("int64")
    assert df2["text"][0] == "a"
    assert df2["text"][1] == "b"
    assert df2["text"][2] == "c"
    assert df2["text"][3] == "d"


@pytest.mark.parametrize(
    "ext, out_comp, in_comp",
    [
        (".geez", "gzip", "gzip"),
        (".beez", "bz2", "bz2"),
        (".gz", "gzip", "infer"),
        (".bz2", "bz2", "infer"),
        (".beez", "bz2", np.str_("bz2")),
        (".data", None, "infer"),
        (".txt", None, None),
        ("", None, None),
    ],
)
def test_csv_reader_compression(
    tmp_path, ext, out_comp, in_comp, pd_mixed_dataframe
):
    fname = tmp_path / f"tmp_csvreader_compression.{ext}"

    df = pd_mixed_dataframe
    df.to_csv(fname, index=False, header=False, compression=out_comp)

    gdf = read_csv(fname, names=list(df.columns.values), compression=in_comp)
    pdf = pd.read_csv(
        fname, names=list(df.columns.values), compression=in_comp
    )

    assert_eq(gdf, pdf)


@pytest.mark.parametrize(
    "names, dtypes, data, trues, falses",
    [
        (
            ["A", "B"],
            ["bool", "bool"],
            "True,True\nFalse,False\nTrue,False",
            None,
            None,
        ),
        (
            ["A", "B"],
            ["int32", "int32"],
            "True,1\nFalse,2\nTrue,3",
            None,
            None,
        ),
        (
            ["A", "B"],
            ["int32", "int32"],
            "YES,1\nno,2\nyes,3\nNo,4\nYes,5",
            ["yes", "Yes", "YES"],
            ["no", "NO", "No"],
        ),
        (["A", "B"], ["int32", "int32"], "foo,bar\nbar,foo", ["foo"], ["bar"]),
        (["x", "y"], None, "True,1\nFalse,0", None, None),
    ],
)
def test_csv_reader_bools(tmp_path, names, dtypes, data, trues, falses):
    fname = tmp_path / "tmp_csvreader_file11.csv"

    lines = [",".join(names), data]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    # Usage of true_values and false_values makes that column into bool type
    df_out = pd.read_csv(
        fname,
        names=names,
        skiprows=1,
        dtype=(dtypes[0] if dtypes else None),
        true_values=trues,
        false_values=falses,
    )

    out = read_csv(
        fname,
        names=names,
        dtype=dtypes,
        skiprows=1,
        true_values=trues,
        false_values=falses,
    )

    assert_eq(df_out, out)


def test_csv_reader_bools_custom():
    names = ["text", "bool"]
    dtypes = {"text": "str", "bool": "bool"}
    trues = ["foo", "1"]
    falses = ["bar", "0"]
    lines = [
        ",".join(names),
        "true,true",
        "false,false",
        "foo,foo",
        "bar,bar",
        "0,0",
        "1,1",
    ]
    buffer = "\n".join(lines)

    df = read_csv(
        StringIO(buffer),
        names=names,
        dtype=dtypes,
        skiprows=1,
        true_values=trues,
        false_values=falses,
    )

    # Note: bool literals give parsing errors as int
    # "0" and "1" give parsing errors as bool in pandas
    expected = pd.read_csv(
        StringIO(buffer),
        names=names,
        dtype=dtypes,
        skiprows=1,
        true_values=trues,
        false_values=falses,
    )
    assert_eq(df, expected, check_dtype=True)


def test_csv_reader_bools_NA():
    names = ["text", "int"]
    dtypes = ["str", "int"]
    trues = ["foo"]
    falses = ["bar"]
    lines = [
        ",".join(names),
        "true,true",
        "false,false",
        "foo,foo",
        "bar,bar",
        "qux,qux",
    ]

    buffer = "\n".join(lines)

    df = read_csv(
        StringIO(buffer),
        names=names,
        dtype=dtypes,
        skiprows=1,
        true_values=trues,
        false_values=falses,
    )
    assert len(df.columns) == 2
    assert df["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df["int"].dtype == np.dtype("int64")
    expected = pd.DataFrame(
        {
            "text": ["true", "false", "foo", "bar", "qux"],
            "int": [1.0, 0.0, 1.0, 0.0, np.nan],
        }
    )
    assert_eq(df, expected)


def test_csv_quotednumbers(tmp_path):
    fname = tmp_path / "tmp_csvreader_file12.csv"

    names = ["integer", "decimal"]
    dtypes = ["int32", "float32"]
    lines = [
        ",".join(names),
        '1,"3.14"',
        '"2","300"',
        '"3",10101.0101',
        '4,"6.28318"',
    ]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    integer_ref = [1, 2, 3, 4]
    decimal_ref = [3.14, 300, 10101.0101, 6.28318]

    df1 = read_csv(str(fname), names=names, dtype=dtypes, skiprows=1)
    df2 = read_csv(str(fname), names=names, dtype=dtypes, skiprows=1)

    assert len(df2.columns) == 2
    np.testing.assert_allclose(integer_ref, df1["integer"].to_numpy())
    np.testing.assert_allclose(decimal_ref, df1["decimal"].to_numpy())
    np.testing.assert_allclose(integer_ref, df2["integer"].to_numpy())
    np.testing.assert_allclose(decimal_ref, df2["decimal"].to_numpy())


def test_csv_reader_nrows(tmp_path):
    fname = tmp_path / "tmp_csvreader_file14.csv"

    names = ["int1", "int2"]
    dtypes = ["int32", "int32"]

    rows = 4000
    read_rows = (rows * 3) // 4
    skip_rows = (rows - read_rows) // 2
    sample_skip = 100

    with open(str(fname), "w") as fp:
        fp.write(",".join(names) + "\n")
        for i in range(rows):
            fp.write(str(i) + ", " + str(2 * i) + " \n")

    # with specified names
    df = read_csv(
        str(fname),
        names=names,
        dtype=dtypes,
        skiprows=skip_rows + 1,
        nrows=read_rows,
    )
    assert df.shape == (read_rows, 2)
    for row in range(0, read_rows // sample_skip, sample_skip):
        assert df["int1"][row] == row + skip_rows
        assert df["int2"][row] == 2 * (row + skip_rows)
    assert df["int2"][read_rows - 1] == 2 * (read_rows - 1 + skip_rows)

    # with column name inference
    df = read_csv(
        str(fname), dtype=dtypes, skiprows=skip_rows + 1, nrows=read_rows
    )
    assert df.shape == (read_rows, 2)
    assert str(skip_rows) in next(iter(df))
    assert str(2 * skip_rows) in list(df)[1]
    for row in range(0, read_rows // sample_skip, sample_skip):
        assert df[next(iter(df))][row] == row + skip_rows + 1
        assert df[list(df)[1]][row] == 2 * (row + skip_rows + 1)
    assert df[list(df)[1]][read_rows - 1] == 2 * (read_rows + skip_rows)

    # nrows larger than the file
    df = read_csv(str(fname), dtype=dtypes, nrows=rows * 2)
    assert df.shape == (rows, 2)
    for row in range(0, rows // sample_skip, sample_skip):
        assert df["int1"][row] == row
        assert df["int2"][row] == 2 * row
    assert df["int2"][rows - 1] == 2 * (rows - 1)

    # nrows + skiprows larger than the file
    df = read_csv(
        str(fname), dtype=dtypes, nrows=read_rows, skiprows=read_rows
    )
    assert df.shape == (rows - read_rows, 2)

    # nrows equal to zero
    df = read_csv(str(fname), dtype=dtypes, nrows=0)
    assert df.shape == (0, 2)

    # with both skipfooter and nrows - should throw
    with pytest.raises(ValueError):
        read_csv(str(fname), nrows=read_rows, skipfooter=1)


def test_csv_reader_gzip_compression_strings(tmp_path):
    fname = tmp_path / "tmp_csvreader_file15.csv"
    fnamez = tmp_path / "tmp_csvreader_file15.csv.gz"

    names = ["text", "int"]
    dtypes = ["str", "int"]
    lines = [",".join(names), "a,0", "b,0", "c,0", "d,0"]

    with open(str(fname), "w") as fp:
        fp.write("\n".join(lines))

    with open(str(fname), "rb") as f_in, gzip.open(str(fnamez), "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    df = read_csv(
        str(fnamez),
        names=names,
        dtype=dtypes,
        skiprows=1,
        decimal=".",
        thousands="'",
        compression="gzip",
    )

    assert len(df.columns) == 2
    assert df["text"].dtype == pd.StringDtype(na_value=np.nan)
    assert df["int"].dtype == np.dtype("int64")
    assert df["text"][0] == "a"
    assert df["text"][1] == "b"
    assert df["text"][2] == "c"
    assert df["text"][3] == "d"


@pytest.mark.parametrize("skip_rows", [0, 4])
@pytest.mark.parametrize("header_row", [0, 2])
def test_csv_reader_skiprows_header(skip_rows, header_row):
    names = ["float_point", "integer"]
    dtypes = ["float64", "int64"]
    lines = [
        ",".join(names),
        "1.2, 1",
        "2.3, 2",
        "3.4, 3",
        "4.5, 4",
        "5.6, 5",
        "6.7, 6",
    ]
    buffer = "\n".join(lines)

    cu_df = read_csv(
        StringIO(buffer), dtype=dtypes, skiprows=skip_rows, header=header_row
    )
    pd_df = pd.read_csv(
        StringIO(buffer), skiprows=skip_rows, header=header_row
    )

    assert cu_df.shape == pd_df.shape
    assert list(cu_df.columns.values) == list(pd_df.columns.values)


def test_csv_reader_dtype_inference():
    names = ["float_point", "integer"]
    lines = [
        ",".join(names),
        "1.2,1",
        "2.3,2",
        "3.4,3",
        "4.5,4",
        "5.6,5",
        "6.7,6",
    ]
    buffer = "\n".join(lines)
    cu_df = read_csv(StringIO(buffer))
    pd_df = pd.read_csv(StringIO(buffer))

    assert cu_df.shape == pd_df.shape
    assert list(cu_df.columns.values) == list(pd_df.columns.values)


def test_csv_reader_dtype_inference_whitespace():
    names = ["float_point", "integer"]
    lines = [
        ",".join(names),
        "  1.2,    1",
        "2.3,2    ",
        "  3.4,   3",
        " 4.5,4",
        "5.6,  5",
        " 6.7,6 ",
    ]
    buffer = "\n".join(lines)
    cu_df = read_csv(StringIO(buffer))
    pd_df = pd.read_csv(StringIO(buffer))

    assert cu_df.shape == pd_df.shape
    assert list(cu_df.columns.values) == list(pd_df.columns.values)


@pytest.mark.parametrize(
    "buffer",
    [
        'c0\n"-1"\n',
        'c0\n"1.5"\n',
        'c0\n"true"\n"false"\n',
        'c0\n"inf"\n"-inf"\n',
        'c0\n1\n"2"\n',
        'c0\n"1"\n2.5\n',
        'c0\n"1" \n',
        'c0\n"1"\nabc\n',
        'c0,c1,c2\n"1","2.5","x"\n',
        'c0\n5"\n12"\n',
        'c0\n "1"\n',
    ],
)
@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_NONE])
def test_csv_reader_dtype_inference_quotes(buffer, quoting):
    cu_df = read_csv(StringIO(buffer), quoting=quoting)
    pd_df = pd.read_csv(StringIO(buffer), quoting=quoting)

    assert_eq(cu_df, pd_df)


def test_csv_reader_empty_dataframe():
    dtypes = ["float64", "int64"]
    buffer = "float_point, integer"
    dtype = dict(zip(buffer.split(","), dtypes, strict=True))

    # should work fine with dtypes
    result = read_csv(StringIO(buffer), dtype=dtype)
    expected = pd.read_csv(StringIO(buffer), dtype=dtype)
    assert_eq(result, expected)

    # should default to string columns without dtypes
    result = read_csv(StringIO(buffer))
    expected = pd.read_csv(StringIO(buffer)).astype(
        pd.StringDtype(na_value=np.nan)
    )
    assert_eq(result, expected)


def test_csv_reader_filenotfound(tmp_path):
    fname = str(tmp_path / "non-existing-filename.csv")
    with pytest.raises(FileNotFoundError):
        read_csv(fname)

    dir_name = tmp_path / "gdf_csv"
    dir_name.mkdir()
    with pytest.raises(FileNotFoundError):
        read_csv(str(dir_name))


@pytest.mark.parametrize(
    "src",
    [
        lambda path: str(path),
        lambda path: path,
        lambda path: BytesIO(path.read_bytes()),
        lambda path: StringIO(path.read_text()),
        lambda path: path.as_uri(),
    ],
    ids=["filepath", "pathlib.Path", "ByteIO", "StringIO", "url"],
)
def test_csv_reader_filepath_or_buffer(tmp_path, src):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}, dtype=np.int32)
    csv_path = tmp_path / "tmp.csv"
    df.to_csv(csv_path, index=False, header=False)
    expect = pd.read_csv(csv_path)
    got = cudf.read_csv(src(csv_path))

    assert_eq(expect, got)


def test_small_zip(tmp_path):
    df = pd.DataFrame(
        {
            "a": [1997] * 2,
            "b": ["Ford"] * 2,
            "c": ["Super, luxurious truck"] * 2,
        }
    )

    fname = tmp_path / "small_zip_file.zip"
    df.to_csv(fname, index=False)

    got = cudf.read_csv(fname)
    assert_eq(df, got)


def test_csv_reader_carriage_return():
    rows = 100
    names = ["int_row", "int_double_row"]
    buffer = ",".join(names) + "\r\n"
    for row in range(rows):
        buffer += str(row) + ", " + str(2 * row) + "\r\n"

    df = read_csv(StringIO(buffer))
    expect = cudf.DataFrame(
        {"int_row": cp.arange(rows), "int_double_row": cp.arange(rows) * 2}
    )

    assert len(df) == rows
    assert_eq(expect, df)


def test_csv_reader_tabs():
    names = ["float_point", "integer", "date"]
    lines = [
        ",".join(names),
        "1.2,\t12,     \t11/22/1995",
        "3.4\t,\t34\t,\t 01/01/2001",
        "\t 5.6,56 \t, 12/12/1970",
        "\t7.8 , 78\t,06/15/2018 \t",
    ]
    buffer = "\n".join(lines)

    df = read_csv(StringIO(buffer), parse_dates=["date"])

    assert df.shape == (4, 3)

    floats = [1.2, 3.4, 5.6, 7.8]
    ints = [12, 34, 56, 78]
    dates = [
        "1995-11-22T00:00:00.000000000",
        "2001-01-01T00:00:00.000000000",
        "1970-12-12T00:00:00.000000000",
        "2018-06-15T00:00:00.000000000",
    ]
    np.testing.assert_allclose(floats, df["float_point"].to_numpy())
    np.testing.assert_allclose(ints, df["integer"].to_numpy())
    for row in range(4):
        assert str(df["date"][row].to_numpy()) == dates[row]


@pytest.mark.parametrize("segment_bytes", [10000, 19999, 30001, 36000])
def test_csv_reader_byte_range(tmp_path, segment_bytes):
    fname = tmp_path / "tmp_csvreader_file16.csv"

    names = ["int1", "int2"]

    rows = 10000
    with open(str(fname), "w") as fp:
        for i in range(rows):
            fp.write(str(i) + ", " + str(2 * i) + " \n")
    file_size = os.stat(str(fname)).st_size

    ref_df = read_csv(str(fname), names=names).to_pandas()

    dfs = []
    for segment in range((file_size + segment_bytes - 1) // segment_bytes):
        dfs.append(
            read_csv(
                str(fname),
                names=names,
                byte_range=(segment * segment_bytes, segment_bytes),
            )
        )
    df = cudf.concat(dfs).to_pandas()

    assert list(df["int1"]) == list(ref_df["int1"])
    assert list(df["int2"]) == list(ref_df["int2"])


def test_csv_reader_byte_range_type_corner_case(tmp_path):
    fname = tmp_path / "tmp_csvreader_file17.csv"

    cudf.datasets.timeseries(
        start="2000-01-01",
        end="2000-01-02",
        dtypes={"name": str, "id": int, "x": float, "y": float},
    ).to_csv(fname, chunksize=100000)

    byte_range = (2_147_483_648, 0)
    with pytest.raises(ValueError, match="Invalid byte range offset"):
        cudf.read_csv(fname, byte_range=byte_range, header=None)


@pytest.mark.parametrize("segment_bytes", [10, 19, 31, 36])
def test_csv_reader_byte_range_strings(segment_bytes):
    names = ["strings"]
    buffer = "\n".join('"' + str(x) + '"' for x in range(1, 100))
    file_size = len(buffer)

    ref_df = read_csv(StringIO(buffer), names=names).to_pandas()

    dfs = []
    for segment in range((file_size + segment_bytes - 1) // segment_bytes):
        dfs.append(
            read_csv(
                StringIO(buffer),
                names=names,
                byte_range=(segment * segment_bytes, segment_bytes),
            )
        )
    df = cudf.concat(dfs).to_pandas()

    assert list(df["strings"]) == list(ref_df["strings"])


@pytest.mark.parametrize(
    "header_row, skip_rows, skip_blanks",
    [
        (1, 0, True),
        ("infer", 2, True),
        (1, 4, True),
        (3, 0, False),
        ("infer", 5, False),
    ],
)
@pytest.mark.parametrize("lineterminator", ["\n", "\r\n"])
def test_csv_reader_blanks_and_comments(
    skip_rows, header_row, skip_blanks, lineterminator
):
    lines = [
        "# first comment line",
        lineterminator,
        "# third comment line",
        "1,2,3",
        "4,5,6",
        "7,8,9",
        lineterminator,
        "# last comment line",
        lineterminator,
        "1,1,1",
    ]
    buffer = lineterminator.join(lines)

    cu_df = read_csv(
        StringIO(buffer),
        comment="#",
        header=header_row,
        skiprows=skip_rows,
        skip_blank_lines=skip_blanks,
    )
    pd_df = pd.read_csv(
        StringIO(buffer),
        comment="#",
        header=header_row,
        skiprows=skip_rows,
        skip_blank_lines=skip_blanks,
    )

    assert cu_df.shape == pd_df.shape
    assert list(cu_df.columns.values) == list(pd_df.columns.values)


def test_csv_reader_prefix():
    lines = ["1, 1, 1, 1"]
    buffer = "\n".join(lines)

    prefix_str = "a_prefix"
    df = read_csv(StringIO(buffer), header=None, prefix=prefix_str)

    column_names = list(df.columns.values)
    for col in range(len(column_names)):
        assert column_names[col] == prefix_str + str(col)


def test_csv_reader_unnamed_cols():
    # first and last columns are unnamed
    buffer = ",1,2,3,\n4,5,6,7,8"

    cu_df = read_csv(StringIO(buffer))
    pd_df = pd.read_csv(StringIO(buffer))

    assert all(pd_df.columns == cu_df.columns)
    assert pd_df.shape == cu_df.shape


def test_csv_reader_header_quotation():
    buffer = '"1,,1","2,\n,2",3\n+4,+5,+6'

    cu_df = read_csv(StringIO(buffer))
    pd_df = pd.read_csv(StringIO(buffer))
    assert cu_df.shape == (1, 3)
    assert_eq(pd_df, cu_df)

    # test cases that fail with pandas
    buffer_pd_fail = '"1,one," , ",2,two" ,3\n4,5,6'
    cu_df = read_csv(StringIO(buffer_pd_fail))
    assert cu_df.shape == (1, 3)


def test_csv_reader_oversized_byte_range():
    buffer = "a,b,c,d,e\n4,5,6,7,8"

    cu_df = read_csv(StringIO(buffer), byte_range=(0, 1024))
    pd_df = pd.read_csv(StringIO(buffer))

    assert all(pd_df.columns == cu_df.columns)
    assert pd_df.shape == cu_df.shape


def test_csv_reader_index_col():
    buffer = "0,1,2\n3,4,5\n6,7,8"
    names = ["int1", "int2", "int3"]

    # using a column name
    cu_df = read_csv(StringIO(buffer), names=names, index_col="int1")
    pd_df = pd.read_csv(StringIO(buffer), names=names, index_col="int1")
    assert_eq(pd_df, cu_df)

    # using a column index
    cu_df = read_csv(StringIO(buffer), header=None, index_col=0)
    pd_df = pd.read_csv(StringIO(buffer), header=None, index_col=0)
    assert_eq(cu_df.index, pd_df.index)

    # using a column index with names
    cu_df = read_csv(StringIO(buffer), header=None, index_col=0, names=names)
    pd_df = pd.read_csv(
        StringIO(buffer), header=None, index_col=0, names=names
    )
    assert_eq(cu_df.index, pd_df.index)

    # passing False to avoid using a column as index (no-op in cuDF)
    cu_df = read_csv(StringIO(buffer), header=None, index_col=False)
    pd_df = pd.read_csv(StringIO(buffer), header=None, index_col=False)
    assert_eq(cu_df.index, pd_df.index)


@pytest.mark.parametrize("index_name", [None, "custom name", 124])
@pytest.mark.parametrize("index_col", [None, 0, "a"])
def test_csv_reader_index_names(index_name, index_col):
    pdf = pd.DataFrame(
        {"a": [1, 2, 3], "b": [10, 11, 12]}, index=["AB", "CD", "EF"]
    )
    pdf.index.name = index_name

    buffer = pdf.to_csv()
    actual = cudf.read_csv(StringIO(buffer), index_col=index_col)
    expected = pd.read_csv(StringIO(buffer), index_col=index_col)
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "names", [["a", "b", "c"], [416, 905, 647], range(3), None]
)
def test_csv_reader_column_names(names):
    buffer = "0,1,2\n3,4,5\n6,7,8"

    df = read_csv(StringIO(buffer), names=names)
    if names is None:
        assert list(df) == ["0", "1", "2"]
    else:
        assert list(df) == list(names)


def test_csv_reader_repeated_column_name():
    buffer = """A,A,A.1,A,A.2,A,A.4,A,A
                1,2,3.1,4,a.2,a,a.4,a,a
                2,4,6.1,8,b.2,b,b.4,b,b"""

    # pandas and cudf to have same repeated column names
    pdf = pd.read_csv(StringIO(buffer))
    gdf = cudf.read_csv(StringIO(buffer))
    assert_eq(pdf.columns, gdf.columns)


def test_csv_reader_bools_false_positives():
    # values that are equal to ["True", "TRUE", "False", "FALSE"]
    # when using ints to detect bool values
    items = [3977, 4329, 24015, 27567]

    buffer = "\n".join(str(i) for i in items)

    df = read_csv(StringIO(buffer), header=None, dtype=["int32"])

    np.testing.assert_array_equal(items, df["0"].to_numpy())


def test_csv_reader_aligned_byte_range(tmp_path):
    fname = tmp_path / "tmp_csvreader_file19.csv"
    nelem = 1000

    input_df = pd.DataFrame(
        {"key": np.arange(0, nelem), "zeros": np.zeros(nelem)}
    )
    input_df.to_csv(fname)

    df = cudf.read_csv(str(fname), byte_range=(0, 4096))
    # read_csv call above used to crash; the assert below is not crucial
    assert np.count_nonzero(df["zeros"].to_pandas().values) == 0


@pytest.mark.parametrize(
    "pdf_dtype, gdf_dtype",
    [(None, None), ("int", "hex"), ("int32", "hex32"), ("int64", "hex64")],
)
def test_csv_reader_hexadecimals(pdf_dtype, gdf_dtype):
    lines = ["0x0", "-0x1000", "0xfedcba", "0xABCDEF", "0xaBcDeF"]
    values = [int(hex_int, 16) for hex_int in lines]

    buffer = "\n".join(lines)

    if gdf_dtype is not None:
        # require explicit `hex` dtype to parse hexadecimals
        pdf = pd.DataFrame(data=values, dtype=pdf_dtype, columns=["hex_int"])
        gdf = read_csv(StringIO(buffer), dtype=[gdf_dtype], names=["hex_int"])
        np.testing.assert_array_equal(
            pdf["hex_int"], gdf["hex_int"].to_numpy()
        )
    else:
        # otherwise, dtype inference returns as object (string)
        pdf = pd.read_csv(StringIO(buffer), names=["hex_int"])
        gdf = read_csv(StringIO(buffer), names=["hex_int"])
        assert_eq(pdf, gdf)


@pytest.mark.parametrize(
    "np_dtype, gdf_dtype",
    [("int", "hex"), ("int32", "hex32"), ("int64", "hex64")],
)
def test_csv_reader_hexadecimal_overflow(np_dtype, gdf_dtype):
    # This tests values which cause an overflow warning that will become an
    # error in pandas. NumPy wraps the overflow silently up to the bounds of a
    # signed int64.
    lines = [
        "0x0",
        "-0x1000",
        "0xfedcba",
        "0xABCDEF",
        "0xaBcDeF",
        "0x9512c20b",
        "0x7fffffff",
        "0x7fffffffffffffff",
        "-0x8000000000000000",
    ]
    values = [int(hex_int, 16) for hex_int in lines]
    buffer = "\n".join(lines)

    gdf = read_csv(StringIO(buffer), dtype=[gdf_dtype], names=["hex_int"])

    expected = np.array(values).astype(np_dtype)
    actual = gdf["hex_int"].to_numpy()
    np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("quoting", [0, 1, 2, 3])
def test_csv_reader_pd_consistent_quotes(quoting):
    names = ["text"]
    dtypes = ["str"]
    lines = ['"a"', '"b ""c"" d"', '"f!\n."']

    buffer = "\n".join(lines)

    gd_df = read_csv(
        StringIO(buffer), names=names, dtype=dtypes, quoting=quoting
    )
    pd_df = pd.read_csv(StringIO(buffer), names=names, quoting=quoting)

    assert_eq(pd_df, gd_df)


def test_read_csv_names_header_combination():
    pdf = pd.DataFrame(
        {
            "firstname": ["Emma", "Ava", "Sophia"],
            "lastname": ["Olivia", "Isabella", "Charlotte"],
            "gender": ["F", "F", "F"],
        }
    )
    buffer = pdf.to_csv(header=True, index=False)
    names = pdf.columns

    gdf = read_csv(StringIO(buffer), names=names, header=0)
    assert_eq(pdf, gdf)

    gdf = read_csv(StringIO(buffer), header=0)
    assert_eq(pdf, gdf)

    gdf = read_csv(StringIO(buffer))
    assert_eq(pdf, gdf)


def test_csv_reader_scientific_type_detection():
    buffer = """1.,1.1,-1.1,1E1,1e1,-1e1,-1e-1,1e-1,1.1e1,1.1e-1,-1.1e-1,-1.1e1
                +1.1,1E+1,1e+1,+1e1,+1e-1,1e-1,+1.1e1,1.1e+1,+1.1e+1,+1.1e1"""
    expected = [
        1.0,
        1.1,
        -1.1,
        10.0,
        10.0,
        -10,
        -0.1,
        0.1,
        11,
        0.11,
        -0.11,
        -11,
        1.1,
        10.0,
        10.0,
        10,
        0.1,
        0.1,
        11,
        11,
        11,
        11,
    ]

    df = read_csv(StringIO(buffer), header=None)

    for dt in df.dtypes:
        assert dt == "float64"
    for col in df:
        assert np.isclose(df[col][0], expected[int(col)])


@pytest.mark.parametrize("lineterminator", ["\n", "\r\n"])
def test_csv_blank_first_row(lineterminator):
    lines = ["colA,colB", "", "1, 1.1", "2, 2.2"]
    buffer = lineterminator.join(lines)

    cu_df = read_csv(StringIO(buffer))

    assert cu_df.shape == (2, 2)
    assert all(cu_df.columns == ["colA", "colB"])


@pytest.mark.parametrize("contents", ["", "\n"])
def test_csv_empty_file(tmp_path, contents):
    fname = tmp_path / "test_csv_empty_file.csv"
    with open(fname, "w") as f:
        f.write(contents)

    col_names = ["col1", "col2", "col3", "col4"]
    in_dtypes = ["int", "str", "float", "short"]
    out_dtypes = ["int64", pd.StringDtype(na_value=np.nan), "float64", "int16"]

    # Empty dataframe if no columns names specified or inferred
    df = read_csv(str(fname))
    assert len(df.columns) == 0

    # No row dataframe if columns names are specified or inferred
    df = read_csv(str(fname), dtype=in_dtypes, names=col_names)
    assert all(df.columns == col_names)
    assert list(df.dtypes) == out_dtypes


@pytest.mark.parametrize("contents", ["", "\n"])
def test_csv_empty_buffer(contents):
    col_names = ["col1", "col2", "col3", "col4"]
    in_dtypes = ["int", "str", "float", "short"]
    out_dtypes = ["int64", pd.StringDtype(na_value=np.nan), "float64", "int16"]

    # Empty dataframe if no columns names specified or inferred
    df = read_csv(StringIO(contents))
    assert len(df.columns) == 0

    # No row dataframe if columns names are specified or inferred
    df = read_csv(StringIO(contents), dtype=in_dtypes, names=col_names)
    assert all(df.columns == col_names)
    assert list(df.dtypes) == out_dtypes


@pytest.mark.parametrize(
    "dtype", [["short", "float", "int"], {"A": "short", "C": "int"}]
)
def test_csv_reader_partial_dtype(dtype):
    names_df = read_csv(
        StringIO("0,1,2"),
        names=["A", "B", "C"],
        dtype=dtype,
        usecols=["A", "C"],
    )
    header_df = read_csv(
        StringIO('"A","B","C"\n0,1,2'), dtype=dtype, usecols=["A", "C"]
    )

    assert_eq(names_df, header_df)
    assert all(names_df.dtypes == ["int16", "int64"])


def test_csv_writer_file_handle(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["xxx", "yyyy", "zzzzz"]})
    gdf = cudf.from_pandas(df)

    gdf_df_fname = tmp_path / "gdf_df_1.csv"
    with open(gdf_df_fname, "w") as f:
        gdf.to_csv(path_or_buf=f, index=False)
    assert os.path.exists(gdf_df_fname)

    gdf2 = pd.read_csv(gdf_df_fname)
    assert_eq(gdf, gdf2)


def test_csv_writer_file_append(tmp_path):
    gdf1 = cudf.DataFrame({"a": [1, 2, 3], "b": ["xxx", "yyyy", "zzzzz"]})
    gdf2 = cudf.DataFrame({"a": [4, 5, 6], "b": ["foo", "bar", "baz"]})

    gdf_df_fname = tmp_path / "gdf_df_append.csv"
    with open(gdf_df_fname, "w") as f:
        gdf1.to_csv(f, index=False)
    with open(gdf_df_fname, "a") as f:
        gdf2.to_csv(f, header=False, index=False)

    result = cudf.read_csv(gdf_df_fname)
    expected = cudf.concat([gdf1, gdf2], ignore_index=True)
    assert_eq(result, expected, check_index_type=True)


def test_csv_writer_buffer():
    gdf = cudf.DataFrame({"a": [1, 2, 3], "b": ["xxx", "yyyy", "zzzzz"]})

    buffer = BytesIO()
    gdf.to_csv(buffer, index=False)

    result = cudf.read_csv(buffer)
    assert_eq(result, gdf)


def test_csv_writer_numeric_data(numeric_types_as_str, tmp_path):
    pdf_df_fname = tmp_path / "pdf_df_1.csv"
    gdf_df_fname = tmp_path / "gdf_df_1.csv"

    df = pd.DataFrame(
        {"col1": [1, 2, 3], "col2": [4, 5, 6]},
    ).astype(numeric_types_as_str)
    gdf = cudf.from_pandas(df)
    df.to_csv(path_or_buf=pdf_df_fname, index=False, lineterminator="\n")
    gdf.to_csv(path_or_buf=gdf_df_fname, index=False)

    assert os.path.exists(pdf_df_fname)
    assert os.path.exists(gdf_df_fname)

    expect = pd.read_csv(pdf_df_fname)
    got = pd.read_csv(gdf_df_fname)
    assert_eq(expect, got)


@pytest.mark.parametrize("chunksize", [None, 1, 2])
@pytest.mark.parametrize("placement", ["column", "index", "multiindex"])
def test_csv_writer_naive_datetime_pandas_format(chunksize, placement):
    times = pd.DatetimeIndex(
        ["2025-01-01", "2025-01-02 12:34:56.123456789", None],
        dtype="datetime64[ns]",
        name="when",
    )
    frame = pd.DataFrame({"when": times, "x": [0, 1, 2]})
    if placement == "index":
        frame = frame.set_index("when")
    elif placement == "multiindex":
        frame = frame.set_index(["when", "x"])
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame).to_csv(
            chunksize=chunksize, na_rep="missing"
        )
    assert actual == frame.to_csv(chunksize=chunksize, na_rep="missing")


@pytest.mark.parametrize("codes", [[0], [0, 1]])
def test_csv_datetime_multiindex_format_uses_referenced_labels(codes):
    levels = [
        pd.to_datetime(["2025-01-01", "2025-01-02 12:00:00"], format="mixed"),
        ["a", "b"],
    ]
    labels = [codes, codes]
    expected = pd.DataFrame(
        {"x": codes}, index=pd.MultiIndex(levels=levels, codes=labels)
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DataFrame(
            {"x": codes}, index=cudf.MultiIndex(levels=levels, codes=labels)
        )
        assert actual.to_csv(chunksize=1) == expected.to_csv(chunksize=1)


def test_csv_sliced_datetime_multiindex_preserves_validity():
    dates = pd.to_datetime(
        ["2025-01-01", None, "2025-01-03 12:00:00.123", None], format="mixed"
    )
    idx = pd.MultiIndex.from_arrays([dates, ["a", "b", "c", "d"]])
    frame = pd.DataFrame({"x": [0, 1, 2, 3]}, index=idx)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = (
            cudf.from_pandas(frame)
            .iloc[1:]
            .to_csv(chunksize=1, na_rep="missing")
        )
    assert actual == frame.iloc[1:].to_csv(chunksize=1, na_rep="missing")


@pytest.mark.parametrize("compression", [None, "zstd"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("fail_first", [False, True])
def test_csv_datetime_write_prepares_one_chunk_at_a_time(
    tmp_path, monkeypatch, remote, fail_first, compression
):
    import fsspec

    import pylibcudf as plc

    from cudf.core.column.datetime import DatetimeColumn

    fs = fsspec.filesystem("memory" if remote else "file")
    path = str(tmp_path / "data.csv")
    fs.pipe(path, b"previous output")
    frame = pd.DataFrame(
        {"when": pd.date_range("2025-01-01", periods=3, freq="12h")}
    )
    events = []
    render = DatetimeColumn.as_string_column
    write = plc.io.csv.write_csv

    def record_render(self, *args, **kwargs):
        events.append(("render", len(self)))
        if fail_first:
            raise MemoryError("formatting failed")
        return render(self, *args, **kwargs)

    def record_write(options):
        events.append(("write", None))
        return write(options)

    monkeypatch.setattr(DatetimeColumn, "as_string_column", record_render)
    monkeypatch.setattr(plc.io.csv, "write_csv", record_write)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame)
        if fail_first:
            with pytest.raises(MemoryError, match="formatting failed"):
                actual.to_csv(
                    path, filesystem=fs, chunksize=1, compression=compression
                )
            assert fs.cat(path) == b"previous output"
        else:
            actual.to_csv(
                path, filesystem=fs, chunksize=1, compression=compression
            )
            assert events == [("render", 1), ("write", None)] * len(frame)
            data = fs.cat(path)
            if compression:
                import zstandard

                with zstandard.ZstdDecompressor().stream_reader(
                    data
                ) as reader:
                    data = reader.read()
            assert data.decode() == frame.to_csv(chunksize=1)


@pytest.mark.parametrize("options", [{"sep": ""}, {"na_rep": object()}])
@pytest.mark.parametrize("remote", [False, True])
def test_csv_writer_invalid_options_preserve_destination(
    tmp_path, remote, options
):
    import fsspec

    fs = fsspec.filesystem("memory" if remote else "file")
    path = str(tmp_path / "existing.csv")
    fs.pipe(path, b"previous output")
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(
            pd.DataFrame({"when": pd.date_range("2025-01-01", periods=2)})
        )
        with pytest.raises(TypeError):
            frame.to_csv(path, filesystem=fs, chunksize=1, **options)
    assert fs.cat(path) == b"previous output"


@pytest.mark.parametrize("chunksize,rows", [(1, 3), (None, 50_001)])
def test_csv_datetime_chunks_reuse_native_file_sink(tmp_path, chunksize, rows):
    import pylibcudf as plc

    path = tmp_path / "dates.csv"
    frame = pd.DataFrame(
        {"when": pd.date_range("2025-01-01", periods=rows, freq="s"), "x": 1}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame)
        with patch.object(plc.io, "SinkInfo", wraps=plc.io.SinkInfo) as sinks:
            actual.to_csv(path, chunksize=chunksize, index=False)
    sinks.open_file.assert_called_once_with(str(path))
    assert path.read_text() == frame.to_csv(chunksize=chunksize, index=False)


@pytest.mark.parametrize("chunksize", [None, 1])
@pytest.mark.parametrize("placement", ["column", "index", "multiindex"])
@pytest.mark.parametrize("arrow", [False, True])
@pytest.mark.parametrize("tz", ["America/New_York", "Asia/Kathmandu"])
def test_csv_writer_timezone_offsets(
    tz, arrow, placement, chunksize, monkeypatch
):
    from cudf.core.column.datetime import DatetimeTZColumn

    times = (
        pd.to_datetime(
            [
                "2024-11-03 04:00:00",
                "2024-11-03 05:30:00.123",
                "2024-11-03 06:30:00.123456",
                "2024-11-03 07:00:00.123456789",
                None,
            ],
            utc=True,
            format="mixed",
        )
        .as_unit("ns")
        .tz_convert(tz)
    )
    values = pd.Series(
        times,
        dtype=pd.ArrowDtype(pa.timestamp("ns", tz)) if arrow else times.dtype,
    )
    frame = pd.DataFrame({"when": values, "value": range(len(times))})
    with cudf.option_context("mode.pandas_compatible", True):
        ticks = pa.array(times).cast(pa.int64())
        actual = cudf.DataFrame(
            {
                "when": cudf.Series(ticks).astype(values.dtype),
                "value": range(len(times)),
            }
        )
        if placement != "column":
            keys = ["when", "value"] if placement == "multiindex" else ["when"]
            actual = actual.set_index(keys)
            frame = frame.set_index(keys)
        expected = frame.to_csv(chunksize=chunksize, na_rep="missing")

        def unexpected_host_conversion(*args, **kwargs):
            pytest.fail("the CSV writer materialized timezone data in pandas")

        monkeypatch.setattr(
            DatetimeTZColumn, "to_pandas", unexpected_host_conversion
        )
        assert actual.to_csv(chunksize=chunksize, na_rep="missing") == expected


@pytest.mark.parametrize("tz", ["UTC", "Africa/Monrovia", "Asia/Colombo"])
@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_NONE])
def test_csv_writer_timezone_single_field(tz, quoting):
    times = pd.DatetimeIndex(["1890-01-01", None], tz="UTC").tz_convert(tz)
    expected = pd.Series(times, name="time").to_frame()
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(expected)
        if quoting == csv.QUOTE_NONE:
            with pytest.raises(csv.Error, match="single empty field"):
                expected.to_csv(index=False, quoting=quoting)
            with pytest.raises(csv.Error, match="single empty field"):
                frame.to_csv(index=False, quoting=quoting)
        else:
            assert frame.to_csv(
                index=False, quoting=quoting
            ) == expected.to_csv(index=False, quoting=quoting)


@pytest.mark.parametrize(
    "ticks, tz",
    [
        (np.iinfo("int64").max, "Asia/Kathmandu"),
        (np.iinfo("int64").min + 1, "America/New_York"),
    ],
)
@pytest.mark.parametrize("arrow", [False, True])
def test_csv_writer_timezone_out_of_bounds(ticks, tz, arrow):
    dtype = (
        pd.ArrowDtype(pa.timestamp("ns", tz))
        if arrow
        else pd.DatetimeTZDtype("ns", tz)
    )
    # pandas 3.0 wraps these values for Arrow dtypes. Its native dtype
    # reports the same overflow as either backend on pandas 3.1.
    expected = pd.DataFrame(
        {"when": pd.array([ticks], dtype=pd.DatetimeTZDtype("ns", tz))}
    )
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        expected.to_csv(index=False)
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.DataFrame(
            {"when": cudf.Series([ticks], dtype="int64").astype(dtype)}
        )
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            frame.to_csv(index=False)


@pytest.mark.parametrize("as_index", [False, True])
@pytest.mark.parametrize("na_rep", ["NaT", "2024-01-01", "missing"])
@pytest.mark.parametrize("tz", ["America/New_York", "UTC", "US/Pacific"])
def test_csv_writer_timezone_categorical_replacement(as_index, na_rep, tz):
    times = pd.DatetimeIndex(["2024-11-03 08:00", None], tz=tz)
    source = pd.DataFrame({"when": pd.Categorical(times), "value": [1, 2]})
    if as_index:
        source = source.set_index("when")
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(source)
        try:
            expected = source.to_csv(na_rep=na_rep)
        except TypeError as err:
            with pytest.raises(TypeError) as got:
                frame.to_csv(na_rep=na_rep)
            assert str(got.value) == str(err)
        else:
            assert frame.to_csv(na_rep=na_rep) == expected


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize(
    "placement, sep, terminator, na_rep",
    [
        ("column", " ", "\n", ""),
        ("index", ",", ":|", ""),
        ("multiindex", ".", "\n", ""),
        ("arrow", " ", "\n", ""),
        ("zoned", "+", "\n", ""),
        ("category", " ", "\n", ""),
        ("missing", ",", "\n", "NA,NA"),
    ],
)
def test_csv_unquoted_datetime_fields_preserve_destination(
    tmp_path, remote, placement, sep, terminator, na_rep
):
    import fsspec

    fs = fsspec.filesystem("memory" if remote else "file")
    path = str(tmp_path / "timestamps.csv")
    times = pd.to_datetime(
        ["2025-01-01", "2025-01-02 12:30:00.123", None], format="mixed"
    )
    if placement == "arrow":
        times = pd.array(times, dtype="timestamp[us][pyarrow]")
    elif placement == "zoned":
        times = times.tz_localize("Asia/Kathmandu")
    elif placement == "category":
        times = pd.Categorical(times)
    pdf = pd.DataFrame({"t": times, "x": [1, 2, 3]})
    if placement in ("index", "multiindex"):
        pdf = pdf.set_index(["t", "x"] if placement == "multiindex" else "t")
    options = dict(
        index=placement in ("index", "multiindex"),
        header=False,
        chunksize=1,
        quoting=csv.QUOTE_NONE,
        sep=sep,
        lineterminator=terminator,
        na_rep=na_rep,
    )
    with pytest.raises(csv.Error, match="need to escape"):
        pdf.to_csv(**options)
    fs.pipe(path, b"original")
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(csv.Error, match="need to escape"):
            cudf.from_pandas(pdf).to_csv(path, filesystem=fs, **options)
    assert fs.cat(path) == b"original"


@pytest.mark.parametrize(
    "sep, terminator", [(" ", "\n"), (",", ":|"), ("9", "\n")]
)
def test_csv_unquoted_datetime_fields_safe_dialect(sep, terminator):
    pdf = pd.DataFrame({"when": pd.date_range("2025-01-01", periods=3)})
    options = dict(
        index=False,
        sep=sep,
        lineterminator=terminator,
        na_rep=sep,
        quoting=csv.QUOTE_NONE,
        chunksize=1,
    )
    with cudf.option_context("mode.pandas_compatible", True):
        assert cudf.from_pandas(pdf).to_csv(**options) == pdf.to_csv(**options)


@pytest.mark.parametrize("terminator", ["-", ":|", "日-"])
@pytest.mark.parametrize("chunksize", [None, 1])
def test_csv_writer_datetime_custom_terminator(terminator, chunksize):
    pdf = pd.DataFrame(
        {
            "時": pd.to_datetime(
                ["2024-01-01", "2024-01-02 01:30", "2024-01-03"],
                format="mixed",
            ),
            "日:": ["ordinary", 'quoted"日', "前日後"],
        }
    )
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(pdf).to_csv(
            index=False,
            header=True,
            lineterminator=terminator,
            chunksize=chunksize,
        )
    assert result == pdf.to_csv(
        index=False,
        header=True,
        lineterminator=terminator,
        chunksize=chunksize,
    )


@pytest.mark.parametrize(
    "quoting, header",
    [(csv.QUOTE_MINIMAL, '"right>edge"'), (csv.QUOTE_NONE, "right>edge")],
)
def test_csv_writer_custom_terminator_header_quote_style(quoting, header):
    frame = cudf.DataFrame({"right>edge": ["value"]})
    assert (
        frame.to_csv(index=False, lineterminator="<>", quoting=quoting)
        == f"{header}<>value<>"
    )


@pytest.mark.parametrize(
    "labels, terminator",
    [
        (["left,right"], "<>"),
        (["first<>second"], "<>"),
        (["line\nbreak"], "<>"),
        (["tailab"], "aba"),
        (["café"], "éé"),
        (["prefixx", "yrow"], "x,y"),
    ],
)
@pytest.mark.parametrize("chunksize", [None, 1])
@pytest.mark.parametrize("remote", [False, True])
def test_csv_writer_rejects_ambiguous_unquoted_header(
    tmp_path, labels, terminator, chunksize, remote
):
    import fsspec

    fs = fsspec.filesystem("memory" if remote else "file")
    path = str(tmp_path / "existing.csv")
    fs.pipe(path, b"original")
    destination = f"memory://{path}" if remote else path
    pdf = pd.DataFrame(
        {label: pd.date_range("2024-01-01", periods=2) for label in labels}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        df = cudf.from_pandas(pdf)
        kwargs = {
            "index": False,
            "quoting": csv.QUOTE_NONE,
            "lineterminator": terminator,
            "chunksize": chunksize,
        }
        with pytest.raises(csv.Error, match="need to escape"):
            df.to_csv(destination, **kwargs)
        assert fs.cat(path) == b"original"
        rows = pdf.to_csv(index=False, header=False, lineterminator="\n")
        assert df.to_csv(header=False, **kwargs) == rows.replace(
            "\n", terminator
        )


@pytest.mark.parametrize(
    "label, terminator", [("left<", "<>"), ("和日", "前日")]
)
def test_csv_writer_unquoted_header_with_partial_terminator(label, terminator):
    pdf = pd.DataFrame({label: ["value"]})
    kwargs = {
        "index": False,
        "quoting": csv.QUOTE_NONE,
        "lineterminator": terminator,
    }
    with cudf.option_context("mode.pandas_compatible", False):
        assert (
            cudf.from_pandas(pdf).to_csv(**kwargs)
            == f"{label}{terminator}value{terminator}"
        )
    with pytest.raises(csv.Error, match="need to escape") as expected:
        pdf.to_csv(**kwargs)
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(csv.Error) as got,
    ):
        cudf.from_pandas(pdf).to_csv(**kwargs)
    assert str(got.value) == str(expected.value)


def test_csv_writer_datetime_data(tmp_path):
    pdf_df_fname = tmp_path / "pdf_df_2.csv"
    gdf_df_fname = tmp_path / "gdf_df_2.csv"

    df = pd.DataFrame(
        {
            "col1": [
                "31/10/2010",
                "05/03/2001",
                "20/10/1994",
                "18/10/1990",
                "1/1/1970",
                "2016-04-30T01:02:03.000",
                "2038-01-19 03:14:07",
            ],
            "col2": [
                "18/04/1995",
                "14 / 07 / 1994",
                "07/06/2006",
                "16/09/2005",
                "2/2/1970",
                "2007-4-30 1:6:40.000PM",
                "2038-01-19 03:14:08",
            ],
            "col3": [
                "1 Jan",
                "2 January 1994",
                "Feb 2002",
                "31-01-2000",
                "1-1-1996",
                "15-May-2009",
                "21-Dec-3262",
            ],
        }
    )
    gdf = cudf.from_pandas(df)
    df.to_csv(path_or_buf=pdf_df_fname, index=False, lineterminator="\n")
    gdf.to_csv(path_or_buf=gdf_df_fname, index=False)

    assert os.path.exists(pdf_df_fname)
    assert os.path.exists(gdf_df_fname)

    expect = pd.read_csv(pdf_df_fname)
    got = pd.read_csv(gdf_df_fname)
    assert_eq(expect, got)


@pytest.mark.parametrize("lineterminator", ["\r", "\n", "\t", np.str_("\n")])
@pytest.mark.parametrize("sep", [",", "/", np.str_(",")])
def test_csv_writer_terminator_sep(lineterminator, sep, cudf_mixed_dataframe):
    df = cudf_mixed_dataframe

    buffer = BytesIO()
    df.to_csv(buffer, lineterminator=lineterminator, sep=sep, index=False)

    got = read_csv(buffer, lineterminator=lineterminator, sep=sep)
    assert_eq(df, got)


@pytest.mark.parametrize(
    "lineterminator", ["\r\n", "ABC", "\t\t", np.str_("\r\n")]
)
def test_csv_writer_multichar_terminator(
    lineterminator, cudf_mixed_dataframe, pd_mixed_dataframe
):
    result = cudf_mixed_dataframe.to_csv(lineterminator=lineterminator)
    expected = pd_mixed_dataframe.to_csv(lineterminator=lineterminator)
    assert result == expected


@pytest.mark.parametrize(
    "columns",
    [
        ["Date", "Float"],
        ["Integer2", "Float", "Date", "Integer", "String", "Boolean"],
        None,
    ],
)
@pytest.mark.parametrize("header", [True, False])
@pytest.mark.parametrize("index", [True, False])
@pytest.mark.parametrize("bool_box", [bool, np.bool_])
def test_csv_writer_column_and_header_options(
    columns, header, index, bool_box, pd_mixed_dataframe
):
    header = bool_box(header)
    index = bool_box(index)
    pdf = pd_mixed_dataframe
    df = cudf.from_pandas(pdf)

    cudf_buffer = BytesIO()
    df.to_csv(cudf_buffer, columns=columns, header=header, index=index)
    pd_buffer = BytesIO()
    pdf.to_csv(pd_buffer, columns=columns, header=header, index=index)

    expected = cudf.read_csv(pd_buffer, header=0 if header else None)
    got = cudf.read_csv(cudf_buffer, header=0 if header else None)

    expected_column_cnt = (1 if index else 0) + (
        len(columns) if columns else pdf.shape[1]
    )
    assert_eq(expected_column_cnt, got.shape[1])
    assert_eq(expected, got)


def test_csv_writer_empty_columns_parameter(cudf_mixed_dataframe):
    write_str = cudf_mixed_dataframe.to_csv(columns=[], index=False)
    assert_eq(write_str, "\n")


def test_csv_writer_multiindex(tmp_path):
    pdf_df_fname = tmp_path / "pdf_df_3.csv"
    gdf_df_fname = tmp_path / "gdf_df_3.csv"

    rng = np.random.default_rng(seed=0)
    gdf = cudf.DataFrame(
        {
            "a": rng.integers(0, 5, 20),
            "b": rng.integers(0, 5, 20),
            "c": range(20),
            "d": rng.random(20),
        }
    )
    gdg = gdf.groupby(["a", "b"]).mean()
    pdg = gdg.to_pandas()
    pdg.to_csv(pdf_df_fname)
    gdg.to_csv(gdf_df_fname)

    assert os.path.exists(pdf_df_fname)
    assert os.path.exists(gdf_df_fname)

    expect = pd.read_csv(pdf_df_fname)
    got = pd.read_csv(gdf_df_fname)
    assert_eq(expect, got)


@pytest.mark.parametrize("chunksize", [None, 2, 1000])
def test_csv_writer_chunksize(chunksize, numeric_types_as_str):
    cu_df = cudf.from_pandas(
        pd.DataFrame(
            {"col1": [1, 2, 3], "col2": [4, 5, 6]},
        ).astype(numeric_types_as_str)
    )

    buffer = BytesIO()
    cu_df.to_csv(buffer, chunksize=chunksize, index=False)

    got = cudf.read_csv(buffer, dtype=numeric_types_as_str)
    assert_eq(cu_df, got)


@pytest.mark.parametrize(
    "data",
    [
        {"vals": [1, 2, 3]},
        {"vals1": [1, 2, 3], "vals2": ["hello", "rapids", "cudf"]},
        {"vals1": [None, 2.0, 3.0], "vals2": ["hello", "rapids", None]},
    ],
)
def test_to_csv_empty_filename(data):
    df = cudf.DataFrame(data)
    pdf = df.to_pandas()

    actual = df.to_csv()
    expected = pdf.to_csv()

    assert actual == expected


@pytest.mark.parametrize(
    "data",
    [
        {"vals": [1, 2, 3]},
        {"vals1": [1, 2, 3], "vals2": ["hello", "rapids", "cudf"]},
        {"vals1": [None, 2.0, 3.0], "vals2": ["hello", "rapids", None]},
    ],
)
def test_to_csv_StringIO(data):
    df = cudf.DataFrame(data)
    cudf_io = StringIO()
    pandas_io = StringIO()

    pdf = df.to_pandas()

    df.to_csv(cudf_io)
    pdf.to_csv(pandas_io)

    cudf_io.seek(0)
    pandas_io.seek(0)

    assert cudf_io.read() == pandas_io.read()


def test_csv_writer_empty_dataframe(tmp_path):
    df_fname = tmp_path / "gdf_df_5.csv"
    gdf = cudf.DataFrame({"float_point": [], "integer": []})
    gdf["float_point"] = gdf["float_point"].astype("float")
    gdf["integer"] = gdf["integer"].astype("int")

    gdf.to_csv(df_fname, index=False)

    result = cudf.read_csv(df_fname)
    expect = cudf.DataFrame({"float_point": [], "integer": []}, dtype="str")
    assert_eq(expect, result)


def test_csv_write_chunksize_corner_case(tmp_path):
    # With this num of rows and chunksize
    # libcudf splits table such a way that it
    # will end up creating an empty table slice
    # which caused the issue 5588.
    df_fname = tmp_path / "gdf_df_17.csv"
    df = cudf.DataFrame({"a": np.arange(10_000)})
    df.to_csv(df_fname, chunksize=1000, index=False)
    got = cudf.read_csv(df_fname)

    assert_eq(df, got)


def test_csv_write_no_caller_manipulation():
    df = cudf.DataFrame({"a": [1, 2, 3]})
    df_copy = df.copy(deep=True)
    _ = df.to_csv(index=True)
    assert_eq(df, df_copy)


@pytest.mark.parametrize(
    "pdf",
    [
        pd.DataFrame({"a": [1, 2, 3], "": [10, 20, 40]}),
        pd.DataFrame({"": [10, 20, 40], "a": [1, 2, 3]}),
        pd.DataFrame(
            {"a": [1, 2, 3], "": [10, 20, 40]},
            index=pd.Index(["a", "z", "v"], name="custom name"),
        ),
    ],
)
@pytest.mark.parametrize("index", [True, False])
@pytest.mark.parametrize("columns", [["a"], [""], None])
def test_csv_write_empty_column_name(pdf, index, columns):
    df = cudf.DataFrame(pdf)
    expected = pdf.to_csv(index=index, columns=columns)
    actual = df.to_csv(index=index, columns=columns)

    assert expected == actual


@pytest.mark.parametrize("idx", [None, pd.Index([], name="index name")])
@pytest.mark.parametrize("index", [True, False])
def test_csv_write_empty_dataframe(idx, index):
    df = cudf.DataFrame(index=idx)
    pdf = df.to_pandas()

    expected = pdf.to_csv(index=index)
    actual = df.to_csv(index=index)

    assert expected == actual


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame(
            {
                "a": [1, 2, 3, None],
                "": ["a", "v", None, None],
                None: [12, 12, 32, 44],
            }
        ),
        pytest.param(
            pd.DataFrame(
                {
                    np.nan: [1, 2, 3, None],
                    "": ["a", "v", None, None],
                    None: [12, 12, 32, 44],
                }
            ),
            marks=pytest.mark.xfail(
                reason="https://github.com/NVIDIA/cudf/issues/16533, np.nan/None coerced to NA since pandas 3"
            ),
        ),
        pd.DataFrame({"": [1, None, 3, 4]}),
        pd.DataFrame({None: [1, None, 3, 4]}),
        pd.DataFrame(columns=[None, "", "a", "b"]),
        pd.DataFrame(columns=[None]),
        pd.DataFrame(columns=[""]),
    ],
)
@pytest.mark.parametrize(
    "na_rep", ["", "_NA_", "---", "_____CUSTOM_NA_REP______"]
)
def test_csv_write_dataframe_na_rep(df, na_rep):
    gdf = cudf.from_pandas(df)

    expected = df.to_csv(na_rep=na_rep)
    actual = gdf.to_csv(na_rep=na_rep)

    assert expected == actual


@pytest.mark.parametrize(
    "dtype",
    [
        "int",
        "str",
        "float",
        np.int32,
        np.dtype("float32"),
        {"a": "int32", "b": "float64", "c": "uint8"},
        int,
        str,
        pd.StringDtype(na_value=np.nan),
    ],
)
def test_csv_reader_dtypes(dtype):
    buf = "a,b,c\n1,10,111\n2,11,112\n3,12,113\n4,13,114\n"

    expected = pd.read_csv(StringIO(buf), dtype=dtype)
    actual = cudf.read_csv(StringIO(buf), dtype=dtype)

    assert_eq(expected, actual)


@pytest.mark.parametrize(
    "dtype", ["Int64", "UInt32", {"a": "UInt64", "b": "Float64", "c": "Int32"}]
)
def test_csv_reader_nullable_dtypes(dtype):
    buf = "a,b,c\n1,10,111\n2,11,112\n3,12,113\n4,13,114\n"

    expected = pd.read_csv(StringIO(buf), dtype=dtype)
    actual = cudf.read_csv(StringIO(buf), dtype=dtype)

    assert_eq(expected, actual.to_pandas(nullable=True))


def test_csv_reader_temporal_dtypes(temporal_types_as_str):
    buf = "a,b,c\n1,10,111\n2,11,112\n3,12,113\n43432423,13342,13243214\n"

    expected = pd.read_csv(StringIO(buf)).astype(temporal_types_as_str)
    actual = cudf.read_csv(StringIO(buf), dtype=temporal_types_as_str)

    assert_eq(expected, actual)


@pytest.mark.parametrize(
    "df",
    [
        lambda: cudf.DataFrame(
            {
                "a": cudf.Series([1, 2, 3, 1, 2], dtype="category"),
                "b": cudf.Series(["a", "c", "a", "b", "a"], dtype="category"),
            }
        ),
        lambda: cudf.DataFrame(
            {
                "a": cudf.Series([1.1, 2, 3, 1.1, 2], dtype="category"),
                "b": cudf.Series(
                    [None, "c", None, "b", "a"], dtype="category"
                ),
            }
        ),
        lambda: cudf.DataFrame(
            {
                "b": cudf.Series(
                    [1.1, 2, 3, 1.1, 2],
                    dtype="category",
                    index=cudf.CategoricalIndex(
                        ["abc", "def", "ghi", "jkl", "xyz"]
                    ),
                )
            }
        ),
    ],
)
def test_csv_writer_category(df):
    df = df()
    pdf = df.to_pandas()

    expected = pdf.to_csv()
    actual = df.to_csv()

    assert expected == actual


@pytest.mark.parametrize(
    "dtype",
    [
        "category",
        {"a": "category", "b": "str"},
        {"b": "category"},
        {"a": "category"},
        {"a": pd.CategoricalDtype([1, 2, 3])},
        {"b": pd.CategoricalDtype(["a", "b", "c"])},
        {"b": pd.CategoricalDtype(["b", "a", "c"]), "a": "str"},
    ],
)
def test_csv_reader_category(dtype):
    df = cudf.DataFrame({"a": [1, 2, 3, None], "b": ["a", "b", None, "c"]})
    csv_buf = df.to_csv()

    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(csv_buf), dtype=dtype)
    expected = pd.read_csv(StringIO(csv_buf), dtype=dtype)

    assert_eq(expected, actual, check_dtype=True)


def test_csv_writer_datetime_sep():
    df = cudf.DataFrame(
        {"a": cudf.Series([22343, 2323423, 234324234], dtype="datetime64[ns]")}
    )
    df["a"] = df["a"].astype("datetime64[s]")
    expected = df.to_pandas().to_csv(date_format="%Y-%m-%dT%H:%M:%SZ", sep="-")
    actual = df.to_csv(sep="-")
    assert expected == actual


def test_na_filter_empty_fields():
    test_na = "TEST_NAN"
    df = pd.DataFrame({"col0": ["valid", None, "also_valid", "", test_na]})
    buffer = df.to_csv(index=False)

    pdf = pd.read_csv(StringIO(buffer), na_filter=False)
    gdf = cudf.read_csv(StringIO(buffer), na_filter=False)
    assert_eq(pdf, gdf)

    pdf = pd.read_csv(StringIO(buffer), keep_default_na=False)
    gdf = cudf.read_csv(StringIO(buffer), keep_default_na=False)
    assert_eq(pdf, gdf)

    pdf = pd.read_csv(
        StringIO(buffer), keep_default_na=False, na_values=test_na
    )
    gdf = cudf.read_csv(
        StringIO(buffer), keep_default_na=False, na_values=test_na
    )
    assert_eq(pdf, gdf)


def test_csv_sep_error():
    pdf = pd.DataFrame({"a": [1, 2, 3]})
    gdf = cudf.DataFrame({"a": [1, 2, 3]})
    assert_exceptions_equal(
        lfunc=pdf.to_csv,
        rfunc=gdf.to_csv,
        lfunc_args_and_kwargs=([], {"sep": "abc"}),
        rfunc_args_and_kwargs=([], {"sep": "abc"}),
    )

    assert_exceptions_equal(
        lfunc=pdf.to_csv,
        rfunc=gdf.to_csv,
        lfunc_args_and_kwargs=([], {"sep": 1}),
        rfunc_args_and_kwargs=([], {"sep": 1}),
    )


def test_to_csv_encoding_error():
    # TODO: Remove this test once following
    # issue is fixed: https://github.com/NVIDIA/cudf/issues/2957
    df = cudf.DataFrame({"a": ["你好", "test"]})
    encoding = "utf-8-sig"
    error_message = (
        f"Encoding {encoding} is not supported. "
        + "Currently, only utf-8 encoding is supported."
    )
    with pytest.raises(NotImplementedError, match=re.escape(error_message)):
        df.to_csv("test.csv", encoding=encoding)


@pytest.mark.parametrize("compression", ["snappy", "gzip", "bz2", "xz"])
def test_to_csv_unsupported_compression_error(compression):
    df = cudf.DataFrame({"a": ["test"]})
    error_message = f"Compression {compression} is not supported"
    with pytest.raises(NotImplementedError, match=re.escape(error_message)):
        df.to_csv("test.csv", compression=compression)


def test_to_csv_compression_no_path_error():
    df = cudf.DataFrame({"a": ["test"]})
    with pytest.raises(
        ValueError, match="returning the CSV output as a string"
    ):
        df.to_csv(compression="zstd")


def test_to_csv_compression_text_sink_error():
    # a StringIO sink decodes what the writer hands it as UTF-8, which
    # compressed output is not
    df = cudf.DataFrame({"a": ["test"]})
    with pytest.raises(ValueError, match="text-mode"):
        df.to_csv(StringIO(), compression="zstd")


@pytest.mark.parametrize("chunksize", [None, 8])
def test_to_csv_zstd_compression(tmp_path, chunksize):
    df = cudf.DataFrame(
        {"int_col": list(range(100)), "str_col": ["x" * 100] * 100}
    )
    fname = tmp_path / "test_zstd.csv.zst"
    df.to_csv(fname, index=False, compression="zstd", chunksize=chunksize)

    assert_eq(df, pd.read_csv(fname))


@pytest.mark.parametrize("mode", ["w", "wb"])
def test_to_csv_zstd_compression_file_object(tmp_path, mode):
    # a text file object wraps a binary buffer, so it must not be rejected
    df = cudf.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    fname = tmp_path / "test_zstd.csv.zst"
    with open(fname, mode) as f:
        df.to_csv(f, index=False, compression="zstd")

    assert_eq(df, pd.read_csv(fname))


def test_to_csv_zstd_compression_remote_path():
    # fsspec opens remote paths in text mode, wrapping a binary buffer
    fsspec = pytest.importorskip("fsspec")
    df = cudf.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    df.to_csv("memory://test_zstd.csv.zst", index=False, compression="zstd")

    written = fsspec.filesystem("memory").cat("/test_zstd.csv.zst")
    assert_eq(df, pd.read_csv(BytesIO(written), compression="zstd"))


@pytest.mark.parametrize("compression", ["zstd", "infer"])
@pytest.mark.parametrize("ext", [".zst", ".zstd"])
def test_read_csv_zstd_extension(tmp_path, ext, compression):
    df = cudf.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    fname = tmp_path / f"test_zstd.csv{ext}"
    df.to_csv(fname, index=False, compression="zstd")

    assert_eq(df, cudf.read_csv(fname, compression=compression))


def test_empty_df_no_index():
    actual = cudf.DataFrame({})
    buffer = BytesIO()
    actual.to_csv(buffer, index=False)

    result = cudf.read_csv(buffer)

    assert_eq(actual, result)


def test_default_integer_bitwidth(
    cudf_mixed_dataframe, default_integer_bitwidth
):
    # Test that integer columns in csv are _inferred_ as user specified
    # bitwidth
    buf = BytesIO()
    cudf_mixed_dataframe.to_csv(buf)
    buf.seek(0)
    read = cudf.read_csv(buf)
    assert read["Integer"].dtype == np.dtype(
        f"i{default_integer_bitwidth // 8}"
    )
    assert read["Integer2"].dtype == np.dtype(
        f"i{default_integer_bitwidth // 8}"
    )


def test_default_integer_bitwidth_partial(
    cudf_mixed_dataframe, default_integer_bitwidth
):
    # Test that integer columns in csv are _inferred_ as user specified
    # bitwidth
    buf = BytesIO()
    cudf_mixed_dataframe.to_csv(buf)
    buf.seek(0)
    read = cudf.read_csv(buf, dtype={"Integer": "int64"})
    assert read["Integer"].dtype == np.dtype("i8")
    assert read["Integer2"].dtype == np.dtype(
        f"i{default_integer_bitwidth // 8}"
    )


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_default_integer_bitwidth_extremes(
    numeric_extremes_dataframe, default_integer_bitwidth
):
    # Test that integer columns in csv are _inferred_ as user specified
    # bitwidth
    buf = BytesIO()
    cudf.DataFrame(numeric_extremes_dataframe).to_csv(buf)
    buf.seek(0)
    read = cudf.read_csv(buf)

    assert read["int64"].dtype == np.dtype(f"i{default_integer_bitwidth // 8}")
    assert read["long"].dtype == np.dtype(f"i{default_integer_bitwidth // 8}")
    assert read["uint64"].dtype == np.dtype(
        f"u{default_integer_bitwidth // 8}"
    )


def test_default_float_bitwidth(cudf_mixed_dataframe, default_float_bitwidth):
    # Test that float columns in csv are _inferred_ as user specified
    # bitwidth
    buf = BytesIO()
    cudf_mixed_dataframe.to_csv(buf)
    buf.seek(0)
    read = cudf.read_csv(buf)
    assert read["Float"].dtype == np.dtype(f"f{default_float_bitwidth // 8}")


def test_default_float_bitwidth_partial(default_float_bitwidth):
    # Test that float columns in csv are _inferred_ as user specified
    # bitwidth
    read = cudf.read_csv(
        StringIO("float1,float2\n1.0,2.0\n3.0,4.0"),
        dtype={"float2": "float64"},
    )
    assert read["float1"].dtype == np.dtype(f"f{default_float_bitwidth // 8}")
    assert read["float2"].dtype == np.dtype("f8")


@pytest.mark.parametrize(
    "usecols,names",
    [
        # selection using indices; only names of selected columns are specified
        ([1, 2], ["b", "c"]),
        # selection using indices; names of all columns are specified
        ([1, 2], ["a", "b", "c"]),
        # selection using indices; duplicates
        ([2, 2], ["a", "b", "c"]),
        # selection using indices; out of order
        ([2, 1], ["a", "b", "c"]),
        # selection using names
        (["b"], ["a", "b", "c"]),
        # selection using names; multiple columns
        (["b", "c"], ["a", "b", "c"]),
        # selection using names; duplicates
        (["c", "c"], ["a", "b", "c"]),
        # selection using names; out of order
        (["c", "b"], ["a", "b", "c"]),
    ],
)
def test_column_selection_plus_column_names(usecols, names):
    lines = [
        "num,datetime,text",
        "123,2018-11-13T12:00:00,abc",
        "456,2018-11-14T12:35:01,def",
        "789,2018-11-15T18:02:59,ghi",
    ]

    buffer = "\n".join(lines) + "\n"

    assert_eq(
        pd.read_csv(StringIO(buffer), usecols=usecols, names=names),
        cudf.read_csv(StringIO(buffer), usecols=usecols, names=names),
    )


def test_read_compressed_BOM(tmp_path):
    buffer = 'int, string\n1, "a"\n2, "b"\n3, "c"\n'

    fname = tmp_path / "tmp_csvreader_file20.gz"
    with gzip.open(fname, "wt", encoding="utf-8") as f:
        f.write(codecs.BOM_UTF8.decode("utf-8"))
        f.write(buffer)

    assert_eq(pd.read_csv(fname), cudf.read_csv(fname))


def test_read_header_none_pandas_compat_column_type():
    data = "1\n2\n"
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.read_csv(StringIO(data), header=None).columns
    expected = pd.read_csv(StringIO(data), header=None).columns
    pd.testing.assert_index_equal(result, expected, exact=True)


@pytest.mark.parametrize("buffer", ["1", '"one"'])
def test_read_single_unterminated_row(buffer):
    gdf = cudf.read_csv(StringIO(buffer), header=None)
    assert_eq(gdf.shape, (1, 1))


@pytest.mark.parametrize("buffer", ["\n", "\r\n"])
def test_read_empty_only_row(buffer):
    gdf = cudf.read_csv(StringIO(buffer), header=None)
    assert_eq(gdf.shape, (0, 0))


def test_read_empty_only_row_custom_terminator():
    gdf = cudf.read_csv(StringIO("*"), header=None, lineterminator="*")
    assert_eq(gdf.shape, (0, 0))


def test_empty_file_pandas_compat_raises(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.touch()
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(pd.errors.EmptyDataError):
            cudf.read_csv(StringIO())
        with pytest.raises(pd.errors.EmptyDataError):
            cudf.read_csv(empty_file)
        with pytest.raises(pd.errors.EmptyDataError):
            cudf.read_csv(str(empty_file))


@pytest.mark.parametrize(
    "buffer,kwargs",
    [
        ("a,b\n", {}),
        ("", {"names": ["a", "b"]}),
    ],
)
def test_empty_csv_with_columns_pandas_compat(buffer, kwargs):
    with cudf.option_context("mode.pandas_compatible", True):
        got = cudf.read_csv(StringIO(buffer), **kwargs)

    expect = pd.read_csv(StringIO(buffer), **kwargs)
    # With no rows to infer from, pandas falls back to ``object`` for these
    # columns while cudf types them as strings. cudf has no object dtype
    # (``object`` maps to DEFAULT_STRING_DTYPE), so the dtypes can never
    # match here; what this test is about is that the columns survive at all.
    assert_eq(expect, got, check_dtype=False)


@pytest.mark.parametrize(
    "name,fmt",
    [
        ("archive.tar", "tar"),
        ("archive.tgz", "tar"),
        ("archive.tar.gz", "tar"),
        ("archive.tar.bz2", "tar"),
        ("archive.tar.xz", "tar"),
        ("archive.tar.zst", "tar"),
        ("data.xz", "xz"),
    ],
)
def test_read_csv_unreadable_compression_raises(tmp_path, name, fmt):
    # libcudf cannot decompress these, and left alone it parses the container's
    # bytes as CSV instead of failing -- an empty tar comes back as a (0, 1)
    # frame whose column name is a run of NULs. Raising keeps cudf.pandas
    # falling back to pandas, which reads them correctly.
    path = tmp_path / name
    path.write_bytes(b"\0" * 10240)
    with pytest.raises(NotImplementedError, match=fmt):
        cudf.read_csv(str(path))


def test_read_csv_explicit_unsupported_compression_raises(tmp_path):
    path = tmp_path / "does_not_exist.csv"
    with pytest.raises(NotImplementedError, match="tar"):
        cudf.read_csv(str(path), compression="tar")


def test_read_csv_empty_tar_matches_pandas(tmp_path):
    # Regression guard: pandas raises for a zero-file archive, so cudf must not
    # quietly return a frame built from the tar's padding.
    path = tmp_path / "empty.tar"
    path.write_bytes(b"\0" * 10240)
    with pytest.raises(ValueError):
        pd.read_csv(path)
    with pytest.raises(NotImplementedError):
        cudf.read_csv(str(path))


def test_read_csv_gcs(monkeypatch):
    gcsfs = pytest.importorskip("gcsfs")
    pdf = pd.DataFrame(
        {
            "Integer": np.array([2345, 11987, 9027, 9027]),
            "Float": np.array([9.001, 8.343, 6, 2.781]),
            "Integer2": np.array([2345, 106, 2088, 789277]),
            "String": np.array(["Alpha", "Beta", "Gamma", "Delta"]),
            "Boolean": np.array([True, False, True, False]),
        }
    )

    # Write to buffer
    fpath = "cudf-gcs-test-bucket/test_csv_reader.csv"
    buffer = pdf.to_csv(index=False)

    def mock_open(*args, **kwargs):
        return BytesIO(buffer.encode())

    def mock_size(*args):
        return len(buffer.encode())

    monkeypatch.setattr(gcsfs.GCSFileSystem, "open", mock_open)
    monkeypatch.setattr(gcsfs.GCSFileSystem, "size", mock_size)

    # Test read from explicit path.
    got = cudf.read_csv(f"gcs://{fpath}")
    assert_eq(pdf, got)

    # AbstractBufferedFile -> PythonFile conversion
    # will work fine with the monkey-patched FS if we
    # pass in an fsspec file object
    fs = gcsfs.GCSFileSystem()
    with fs.open(f"gcs://{fpath}") as f:
        got = cudf.read_csv(f)
    assert_eq(pdf, got)


@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_NONE])
def test_to_csv_quoting(quoting):
    """Test that to_csv quoting parameter works like pandas."""
    # Use simple data without special characters for pandas compatibility
    # pandas QUOTE_NONE requires data without delimiters/newlines/quotes
    # or an escapechar to be set
    df = cudf.DataFrame(
        {
            "a": [1, 2, 3],
            "b": ["hello", "world", "test"],
            "c": [4.5, 6.7, 8.9],
        }
    )
    pdf = df.to_pandas()

    cudf_output = df.to_csv(index=False, quoting=quoting)
    pandas_output = pdf.to_csv(index=False, quoting=quoting)

    assert cudf_output == pandas_output


def test_to_csv_quoting_minimal_with_special_chars():
    """Test QUOTE_MINIMAL properly quotes fields with special characters."""
    df = cudf.DataFrame(
        {
            "a": [1, 2, 3],
            "b": ["hello", "world,with,commas", 'quote"test'],
            "c": ["normal", "line\nbreak", "end"],
        }
    )
    pdf = df.to_pandas()

    cudf_output = df.to_csv(index=False, quoting=csv.QUOTE_MINIMAL)
    pandas_output = pdf.to_csv(index=False, quoting=csv.QUOTE_MINIMAL)

    assert cudf_output == pandas_output


@pytest.mark.parametrize("quoting", [csv.QUOTE_ALL, csv.QUOTE_NONNUMERIC])
def test_to_csv_quoting_unsupported(quoting):
    """Test that unsupported quoting styles raise NotImplementedError."""
    df = cudf.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    with pytest.raises(
        NotImplementedError, match=r"quoting=.* is not supported"
    ):
        df.to_csv(quoting=quoting)


@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_NONE])
def test_to_csv_quoting_empty_dataframe(quoting):
    """Test quoting parameter with empty DataFrame."""
    df = cudf.DataFrame()
    pdf = df.to_pandas()

    if quoting == csv.QUOTE_NONE:
        assert_exceptions_equal(
            lfunc=pdf.to_csv,
            rfunc=df.to_csv,
            lfunc_args_and_kwargs=([], {"quoting": quoting}),
            rfunc_args_and_kwargs=([], {"quoting": quoting}),
        )
        return

    cudf_output = df.to_csv(quoting=quoting)
    pandas_output = pdf.to_csv(quoting=quoting)

    assert cudf_output == pandas_output


@pytest.mark.parametrize("dtype", ["category", {"a": "category"}])
@pytest.mark.parametrize("options", [{"decimal": ","}, {"thousands": "."}])
def test_csv_category_numeric_separators(dtype, options):
    data = "a\n001\n1\nNA\n"
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(data), sep=";", dtype=dtype, **options)
    assert_eq(
        pd.read_csv(StringIO(data), sep=";", dtype=dtype, **options), actual
    )
    classic = cudf.read_csv(StringIO(data), dtype=dtype)
    assert classic["a"].cat.categories.to_arrow().to_pylist() == ["001", "1"]


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("names", [None, ["a", "b", "c"]])
@pytest.mark.parametrize("usecols", [None, ["b", "c"]])
def test_csv_positional_category_inference(names, usecols):
    data = "a;b;c\n001;001;01\n1;01;02\n"
    options = {"sep": ";", "header": 0, "names": names, "usecols": usecols}
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(
            StringIO(data), dtype=["category", str, "category"], **options
        )
        expected = cudf.read_csv(
            StringIO(data),
            dtype={"a": "category", "b": str, "c": "category"},
            **options,
        )
        assert_eq(expected, actual)
        assert actual["b"].to_arrow().to_pylist() == ["001", "01"]
        assert actual["c"].cat.categories.to_arrow().to_pylist() == [1, 2]
        single = cudf.read_csv(StringIO("a\n001\n1\n"), dtype=["category"])
        assert single["a"].cat.categories.to_arrow().to_pylist() == [1]


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("dtype", ["category", {"a": "category"}])
@pytest.mark.parametrize(
    "rows", ["9007199254740992\n9007199254740993", "NA\nNA", ""]
)
@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_NONNUMERIC])
def test_csv_category_inference_quoting(dtype, rows, quoting):
    data = f"a\n{rows}\n"
    expected = pd.read_csv(StringIO(data), dtype=dtype, quoting=quoting)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(data), dtype=dtype, quoting=quoting)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("name", ["data.csv", ".gz", ".GZ"])
def test_csv_category_from_local_symlink(tmp_path, name):
    data = b"key,cat\n100,1.2-\n200,001\n"
    target = tmp_path / "source"
    target.write_bytes(data if name == "data.csv" else gzip.compress(data))
    path = tmp_path / name
    path.symlink_to(target)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(path, dtype=[int, "category"])
    assert_eq(pd.read_csv(BytesIO(data), dtype={"cat": "category"}), actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("rule", ["nonmatching", "identity"])
@pytest.mark.parametrize("nrows", [None, 2])
def test_csv_category_keeps_local_source(tmp_path, monkeypatch, rule, nrows):
    data = b"key,cat\n100,1.2-\n200,001\n300,002\n"
    path = tmp_path / "data.csv"
    path.write_bytes(data)
    pattern, replacement = (
        ("unmatched-directory", "s3://unused")
        if rule == "nonmatching"
        else (str(tmp_path), "$&")
    )
    monkeypatch.setenv("LIBCUDF_MMAP_ENABLED", "OFF")
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN", pattern)
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN", replacement)

    def fail_if_buffered(*args):
        pytest.fail("Reading a local CSV should not buffer a remote snapshot")

    monkeypatch.setattr("cudf.io.csv._snapshot_csv_windows", fail_if_buffered)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(path, dtype=[int, "category"], nrows=nrows)
    expected = pd.read_csv(
        BytesIO(data), dtype={"cat": "category"}, nrows=nrows
    )
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("stage", ["header", "category"])
@pytest.mark.parametrize("change", ["replace", "rewrite", "preserve-mtime"])
def test_csv_category_detects_changed_file(
    tmp_path, monkeypatch, stage, change
):
    import pylibcudf as plc

    path = tmp_path / "data.csv"
    original = "key,cat\n100,1.2-\n200,001\n"
    updated = "key,cat\n300,2.1-\n400,002\n"
    path.write_text(original)
    reader = plc.io.csv.read_csv
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN", "unmatched")
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN", "s3://unused")

    def read_and_change(options):
        result = reader(options)
        if path.read_text() == original:
            if change == "replace":
                new_path = tmp_path / "new.csv"
                new_path.write_text(updated)
                new_path.replace(path)
            else:
                stat = path.stat()
                path.write_text(updated)
                if change == "preserve-mtime":
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return result

    monkeypatch.setattr(plc.io.csv, "read_csv", read_and_change)
    dtype = [int, "category"] if stage == "header" else {"cat": "category"}
    with cudf.option_context("mode.pandas_compatible", True):
        if change != "replace":
            with pytest.raises(OSError, match="CSV source changed"):
                cudf.read_csv(path, dtype=dtype)
        else:
            actual = cudf.read_csv(path, dtype=dtype)
            assert_eq(
                pd.read_csv(StringIO(original), dtype={"cat": "category"}),
                actual,
            )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize(
    "phase", ["header", "recovery", "new-schema", "one-pass"]
)
def test_csv_category_uses_one_s3_object(
    tmp_path, monkeypatch, phase, compressed
):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True)
    monkeypatch.setattr("cudf.io.csv._kvikio_s3_filesystem", lambda path: fs)
    if hasattr(fs, "max_concurrency"):
        monkeypatch.setattr(fs, "max_concurrency", 8)
    original = b"key,cat\n100,1.2-\n200,001\n"
    replacement = b"key,cat\n300,2.1-\n400,002\n"
    if phase == "one-pass":
        original = b"key,cat\n100,1\n200,2\n"
    elif phase == "new-schema":
        replacement = b"key,changed\n300,7\n"
    path = tmp_path / ("data.csv.gz" if compressed else "data.csv")
    uri = f"s3://bucket/{path.name}"
    encode = gzip.compress if compressed else bytes
    original_bytes, replacement_bytes = encode(original), encode(replacement)
    path.write_bytes(original_bytes)
    requests = []

    # Model an unversioned object that changes from A to B and back to A.
    # libcudf reads a real local file for the direct KvikIO path.
    source_info = plc.io.SourceInfo
    monkeypatch.setattr(
        plc.io,
        "SourceInfo",
        lambda sources: source_info([path] if sources == [uri] else sources),
    )
    reader = plc.io.csv.read_csv
    parses = 0

    def read_csv(options):
        nonlocal parses
        result = reader(options)
        parses += 1
        path.write_bytes(replacement_bytes if parses == 1 else original_bytes)
        return result

    monkeypatch.setattr(plc.io.csv, "read_csv", read_csv)

    def call_s3(method, **kwargs):
        assert method == "get_object" and "Range" not in kwargs
        requests.append(method)
        body = _CsvResponseBody(path.read_bytes())
        path.write_bytes(
            replacement_bytes if phase == "header" else original_bytes
        )
        return {"Body": body}

    monkeypatch.setattr(fs, "call_s3", call_s3)
    monkeypatch.setattr(fs, "info", lambda *args, **kwargs: {"ETag": "A"})
    expected_bytes = (
        original if phase in {"header", "one-pass"} else replacement
    )
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        actual = cudf.read_csv(
            uri,
            filesystem=fs,
            dtype=[int, "category"]
            if phase == "header"
            else {"cat": "category"},
        )
    assert_eq(
        pd.read_csv(BytesIO(expected_bytes), dtype={"cat": "category"}), actual
    )
    assert requests == ([] if phase == "one-pass" else ["get_object"])
    assert (
        parses
        == {"header": 3, "recovery": 3, "new-schema": 2, "one-pass": 1}[phase]
    )


class _CsvResponseBody(BytesIO):
    async def read(self, size):
        return super().read(size)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("values", ["1.2-\n001", "1\n2"])
def test_csv_compressed_category_row_limit_one_get(
    tmp_path, monkeypatch, positional, values
):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True, skip_instance_cache=True)
    data = ("id,cat\n1," + values.replace("\n", "\n2,") + "\n3,3\n").encode()
    compressed = gzip.compress(data)
    path = tmp_path / "input.csv.gz"
    path.write_bytes(compressed)
    uri = "s3://bucket/input.csv.gz"
    info = plc.io.SourceInfo
    monkeypatch.setattr(
        plc.io, "SourceInfo", lambda src: info([path] if src == [uri] else src)
    )
    monkeypatch.setattr("cudf.io.csv._kvikio_s3_filesystem", lambda _: fs)
    events = []

    def get_object(method, **kwargs):
        assert method == "get_object" and "Range" not in kwargs
        events.append("download")
        return {"Body": _CsvResponseBody(compressed)}

    reader = plc.io.csv.read_csv

    def read(options):
        events.append("parse")
        return reader(options)

    monkeypatch.setattr(fs, "call_s3", get_object)
    monkeypatch.setattr(plc.io.csv, "read_csv", read)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        actual = cudf.read_csv(
            uri,
            nrows=2,
            filesystem=fs,
            dtype=[int, "category"] if positional else {"cat": "category"},
        )
    assert_eq(
        pd.read_csv(BytesIO(data), nrows=2, dtype={"cat": "category"}), actual
    )
    assert events[0] == "download" and events.count("download") == 1


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize(
    "complete,large", [(True, False), (True, True), (False, False)]
)
def test_csv_s3_category_single_get(tmp_path, monkeypatch, complete, large):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True, skip_instance_cache=True)
    monkeypatch.setattr("cudf.io.csv._kvikio_s3_filesystem", lambda _: fs)
    data = b"id,cat\n100,1.2-\n200,001\n"
    if large:
        # Leave a short final block after the response rolls over to disk.
        data = b"#" + b"x" * ((2 << 20) - 2) + b"\n" + data
    path = tmp_path / "input.csv"
    path.write_bytes(data)
    uri = "s3://bucket/input.csv"
    info = plc.io.SourceInfo
    monkeypatch.setattr(
        plc.io, "SourceInfo", lambda src: info([path] if src == [uri] else src)
    )

    body = _CsvResponseBody(data)

    def get_object(method, **kwargs):
        assert method == "get_object"
        assert kwargs == {"Bucket": "bucket", "Key": "input.csv"}
        return {
            "Body": body,
            "ContentLength": len(data) if complete else len(data) + 1,
        }

    monkeypatch.setattr(fs, "call_s3", get_object)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        if complete:
            actual = cudf.read_csv(
                uri, filesystem=fs, dtype=[int, "category"], comment="#"
            )
            assert_eq(
                pd.read_csv(
                    BytesIO(data), dtype={"cat": "category"}, comment="#"
                ),
                actual,
            )
        else:
            with pytest.raises(OSError, match="Incomplete S3 object read"):
                cudf.read_csv(
                    uri, filesystem=fs, dtype=[int, "category"], comment="#"
                )
    assert body.closed


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize(
    "selection",
    [
        "rows",
        "max-rows",
        "skipped-prefix",
        "stalled-write",
        "parser-error",
        "offset",
        "initial",
        "empty",
        "changed",
        "blank-tail",
        "comment-tail",
    ],
)
def test_csv_s3_category_bounded_reads(
    tmp_path, monkeypatch, selection, positional
):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True, skip_instance_cache=True)
    monkeypatch.setattr("cudf.io.csv._kvikio_s3_filesystem", lambda path: fs)
    rows = b"100,1.2-\n200,001\n" * (1 << 17)
    options = {
        "dtype": [str, "category"] if positional else {"cat": "category"}
    }
    if selection == "max-rows":
        data = b"key,cat\n" + rows[: 17 * 8192]
        options["nrows"] = np.iinfo(np.int32).max
    elif selection == "skipped-prefix":
        data = rows * 5
        options.update(
            nrows=2, skiprows=160000, names=["key", "cat"], header=None
        )
    elif selection in {
        "rows",
        "changed",
        "empty",
        "stalled-write",
        "parser-error",
    }:
        data = (
            b'key,cat\n"' + b"q" * 66000 + b'\nblank",1.2-\n200,001\n' + rows
        )
        options["nrows"] = 0 if selection == "empty" else 2
    else:
        data = rows
        if selection in {"blank-tail", "comment-tail"}:
            tail = b"\n" if selection == "blank-tail" else b"# note\n"
            data = rows[: 17 * 8] + tail * (1 << 20)
            options["comment"] = "#"
        offset = len(rows) // 2 + 5 if selection == "offset" else 0
        options.update(header=None, byte_range=(offset, 145))
        if not positional:
            options["names"] = ["key", "cat"]
    path = tmp_path / "data.csv"
    path.write_bytes(data)
    uri = "s3://bucket/data.csv"
    info = plc.io.SourceInfo
    monkeypatch.setattr(
        plc.io,
        "SourceInfo",
        lambda sources: info([path] if sources == [uri] else sources),
    )
    requests = []
    scratch_files = []
    scratch_descriptors = []
    if selection in {
        "skipped-prefix",
        "stalled-write",
        "changed",
        "parser-error",
    }:
        import tempfile

        temp_file = tempfile.TemporaryFile

        class ShortWriter:
            def __init__(self, **kwargs):
                self.file = temp_file(**kwargs)
                scratch_files.append(self.file)
                scratch_descriptors.append(os.fstat(self.file.fileno()))

            def fileno(self):
                return self.file.fileno()

            def close(self):
                self.file.close()

            def write(self, data):
                if selection == "stalled-write" and self.file.tell():
                    return 0
                return self.file.write(data[:8192])

        monkeypatch.setattr("cudf.io.csv.tempfile.TemporaryFile", ShortWriter)
    monkeypatch.setattr(
        fs,
        "info",
        lambda *a, **k: {
            "name": "bucket/data.csv",
            "ETag": '"A"',
            "size": len(data),
            "type": "file",
        },
    )

    class Body(BytesIO):
        async def read(self):
            return super().read()

    async def call_s3(method, **kwargs):
        assert method == "get_object" and kwargs["IfMatch"] == '"A"'
        if selection == "changed" and requests:
            raise PermissionError("ETag changed")
        first, last = map(
            int, kwargs["Range"].removeprefix("bytes=").split("-")
        )
        requests.append((first, last))
        return {"Body": Body(data[first : last + 1]), "ETag": '"A"'}

    monkeypatch.setattr(fs, "_call_s3", call_s3)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        expected = cudf.read_csv(BytesIO(data), **options)
        if selection == "parser-error":
            original_parser = plc.io.csv.read_csv
            snapshot_reads = 0

            def fail_after_probe(options):
                nonlocal snapshot_reads
                if len(requests) > 1:
                    snapshot_reads += 1
                    if snapshot_reads == 2:
                        raise ValueError("CSV parse failed")
                return original_parser(options)

            monkeypatch.setattr(plc.io.csv, "read_csv", fail_after_probe)
        failures = {
            "stalled-write": (OSError, "snapshot write made no progress"),
            "changed": (PermissionError, "ETag changed"),
            "parser-error": (ValueError, "CSV parse failed"),
        }
        if selection in failures:
            exception_type, message = failures[selection]
            with pytest.raises(exception_type, match=message) as exc:
                cudf.read_csv(uri, filesystem=fs, **options)
            assert exc.traceback
            assert len(scratch_files) == 1 and scratch_files[0].closed
            # The traceback still holds the parser frame and its native options.
            for fd in os.listdir("/proc/self/fd"):
                try:
                    stat = os.fstat(int(fd))
                except OSError:
                    continue
                assert not os.path.samestat(stat, scratch_descriptors[0])
            return
        actual = cudf.read_csv(uri, filesystem=fs, **options)
    assert_eq(expected, actual)
    if selection == "skipped-prefix":
        assert len(scratch_files) == 1
        assert scratch_files[0].closed
    if selection == "max-rows":
        assert requests == [(0, len(data) - 1)]
    elif selection == "empty" and not positional:
        assert requests == []
    else:
        assert (
            0
            < sum(last - first + 1 for first, last in requests)
            < len(data) // 4
        )
        if selection in {"rows", "skipped-prefix"}:
            assert len(requests) > 1
            assert max(last - first + 1 for first, last in requests) <= 1 << 20
            assert all(
                first == previous + 1
                for (_, previous), (first, _) in pairwise(requests)
            )
        if selection in {"blank-tail", "comment-tail"}:
            padding = (
                plc.io.csv.CsvReaderOptions.builder(info([b""]))
                .build()
                ._get_byte_range_padding()
            )
            assert sum(last - first + 1 for first, last in requests) <= (
                options["byte_range"][1] + padding + 1
            )
        if selection == "offset":
            assert all(
                first >= options["byte_range"][0] - 1 for first, _ in requests
            )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize(
    "compression,filename",
    [
        ("infer", "test.csv.gz"),
        ("infer", ".gz"),
        ("infer", ".ZsT"),
        ("gzip", "test.csv"),
    ],
)
@pytest.mark.parametrize("byte_range", [(0, 20), (5, 0)])
def test_csv_compressed_s3_range_rejected_before_category_discovery(
    monkeypatch, compression, filename, byte_range
):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True)

    def unexpected_read(*args, **kwargs):
        pytest.fail("compressed ranges must be rejected before reading")

    monkeypatch.setattr(plc.io.csv, "read_csv", unexpected_read)
    monkeypatch.setattr(s3fs.S3FileSystem, "call_s3", unexpected_read)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        with pytest.raises(
            RuntimeError,
            match="Reading compressed data using `byte range` is unsupported",
        ):
            cudf.read_csv(
                f"s3://bucket/{filename}",
                header=None,
                filesystem=fs,
                dtype=[int, "category"],
                compression=compression,
                byte_range=byte_range,
            )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("header", ["infer", 0, 2])
@pytest.mark.parametrize(
    "offset,error,message",
    [
        (1, RuntimeError, "byte_range offset with header not supported"),
        (100, ValueError, "Invalid byte range offset"),
    ],
)
@pytest.mark.parametrize("size", [0, 20])
def test_csv_s3_header_offset_rejected_before_snapshot(
    tmp_path, monkeypatch, header, offset, error, message, size
):
    import pylibcudf as plc

    source = tmp_path / "data.csv"
    source.write_bytes(b"i,c\n1,x\n")
    info = plc.io.SourceInfo
    monkeypatch.setattr(plc.io, "SourceInfo", lambda sources: info([source]))
    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True)

    def unexpected_read(*args, **kwargs):
        pytest.fail(
            "invalid header and offset must be rejected before snapshot"
        )

    monkeypatch.setattr("cudf.io.csv._kvikio_s3_filesystem", unexpected_read)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        with pytest.raises(error, match=message):
            cudf.read_csv(
                "s3://bucket/data.csv",
                filesystem=fs,
                dtype=[int, "category"],
                byte_range=(offset, size),
                header=header,
            )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_s3_discovery_requires_native_remote_io(monkeypatch):
    import pylibcudf as plc

    s3fs = pytest.importorskip("s3fs")
    fs = s3fs.S3FileSystem(anon=True)
    calls = []

    class NativeUnavailable:
        def _open_file(self):
            calls.append("native")
            raise RuntimeError("native remote I/O unavailable")

    def unexpected_snapshot(*args, **kwargs):
        pytest.fail("snapshot attempted before native source validation")

    monkeypatch.setattr(
        plc.io, "SourceInfo", lambda sources: NativeUnavailable()
    )
    monkeypatch.setattr(
        "cudf.io.csv._kvikio_s3_filesystem", unexpected_snapshot
    )
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        with pytest.raises(
            RuntimeError, match="native remote I/O unavailable"
        ):
            cudf.read_csv(
                "s3://bucket/data.csv", filesystem=fs, dtype=[int, "category"]
            )
    assert calls == ["native"]


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_category_uses_buffer_snapshot(monkeypatch):
    import pylibcudf as plc

    original = b"key,cat\n100,1.2-\n200,001\n"
    updated = b"key,cat\n300,2.1-\n400,002\n"
    source = BytesIO(original)
    reader = plc.io.csv.read_csv

    def read_and_change(options):
        result = reader(options)
        source.seek(0)
        source.write(updated)
        return result

    monkeypatch.setattr(plc.io.csv, "read_csv", read_and_change)
    dtype = {"cat": "category"}
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(source, dtype=dtype)
    assert_eq(pd.read_csv(BytesIO(original), dtype=dtype), actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("spec", ["scalar", "mapping", "positional"])
@pytest.mark.parametrize("usecols", [None, [1, 2]])
@pytest.mark.parametrize(
    "rows", ["1.2-,NA\n001,002", "1.2-,NA", "NA,NA\n001,002"]
)
def test_csv_category_preserves_unparseable_numeric_tokens(
    spec, usecols, rows
):
    data = (
        "n,a,b\n" + "\n".join("99," + row for row in rows.splitlines()) + "\n"
    )
    expected_dtype = (
        "category" if spec == "scalar" else {"a": "category", "b": "category"}
    )
    actual_dtype = (
        [int, "category", "category"]
        if spec == "positional"
        else expected_dtype
    )
    expected = pd.read_csv(
        StringIO(data), dtype=expected_dtype, usecols=usecols
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(
            StringIO(data), dtype=actual_dtype, usecols=usecols
        )
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("dtype", ["category", {"a": "category"}])
@pytest.mark.parametrize("rows", ["10,NA\n20,001\n", "10,1.2-\n20,001\n"])
def test_csv_category_recovery_respects_partial_names_and_positions(
    dtype, rows
):
    options = {"names": ["a"], "usecols": [1], "dtype": dtype}
    expected = pd.read_csv(StringIO(rows), **options)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(rows), **options)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("usecols", [[1, 2], [2, 1], [2, 1, 2]])
def test_csv_positional_dtype_selected_names(usecols):
    data = BytesIO(b"9,1.2-,01\n8,003,02\n")
    options = {"names": ["cat", "n"], "header": None, "usecols": usecols}
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(
            data, **options, dtype=["int64", "category", "int32"]
        )
        data.seek(0)
        with pytest.raises(
            ValueError, match="Specify data types for all columns"
        ):
            cudf.read_csv(data, **options, dtype=["category", "int32"])
    expected = pd.DataFrame(
        {
            "cat": pd.Categorical(["1.2-", "003"]),
            "n": np.array([1, 2], dtype="int32"),
        }
    )
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("header", [None, 0])
def test_csv_positional_dtype_empty_names(header):
    data = b"a,b\n1.2-,1\n003,2\n" if header == 0 else b"1.2-,1\n003,2\n"
    options = {"names": [], "usecols": [0], "header": header}
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(
            BytesIO(data), dtype=["category", int], **options
        )
        expected = cudf.read_csv(BytesIO(data), dtype="category", **options)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_positional_dtype_uses_ranged_schema(tmp_path):
    path = tmp_path / "part.csv"
    # Only the selected data has three columns.
    path.write_bytes(b"x,zz\n9,1.2-,01\n8,003,02\n1,2,3\n")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(
            path,
            header=None,
            byte_range=(5, 60),
            dtype=["int64", "category", "int32"],
        )
        expected = cudf.read_csv(
            path,
            header=None,
            byte_range=(5, 60),
            dtype={"0": "int64", "1": "category", "2": "int32"},
        )
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("size", [0, 1024])
def test_csv_ranged_positional_schema_does_not_decode_values(
    tmp_path, monkeypatch, size
):
    import pylibcudf as plc

    path = tmp_path / "data.csv"
    prefix = b"prefix,only\n"
    row = b"42,text," + b"x" * 600 + b"\n"
    path.write_bytes(prefix + row * 100)
    original = plc.io.csv.read_csv
    shapes = []

    def record(options):
        parsed = original(options)
        shapes.append((parsed.tbl.num_rows(), parsed.tbl.num_columns()))
        return parsed

    monkeypatch.setattr(plc.io.csv, "read_csv", record)
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.read_csv(
            path,
            header=None,
            usecols=[0, 1],
            byte_range=(len(prefix) - 1, size),
            dtype=["int64", "category", str],
        )
    assert shapes[0] == (0, 3)
    assert shapes[1:] == [(len(result), 2)]
    assert result[0].to_arrow().to_pylist() == [42] * len(result)
    assert len(result) == (2 if size else 100)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("outcome", ["success", "schema-error", "changed"])
def test_csv_categorical_releases_local_source(tmp_path, monkeypatch, outcome):
    import pylibcudf as plc

    process = pytest.importorskip("psutil").Process()
    path = tmp_path / "data.csv"
    path.write_bytes(b"x,y\n1,abc\n")
    reader = plc.io.csv.read_csv
    owners = []

    class Source(plc.io.SourceInfo):
        def _open_file(self, *args, **kwargs):
            opened = super()._open_file(*args, **kwargs)
            owners.append(opened)
            return opened

    def rewrite(options):
        result = reader(options)
        path.write_bytes(b"x,y\n2,newer\n")
        return result

    monkeypatch.setattr(plc.io, "SourceInfo", Source)
    if outcome == "changed":
        monkeypatch.setattr(plc.io.csv, "read_csv", rewrite)
    with cudf.option_context("mode.pandas_compatible", True):
        if outcome == "success":
            assert len(cudf.read_csv(path, dtype=[int, "category"])) == 1
        else:
            error = OSError if outcome == "changed" else ValueError
            types = (
                [int, "category"]
                if outcome == "changed"
                else [int, "category", str]
            )
            with pytest.raises(error) as exc:
                cudf.read_csv(path, dtype=types)
            assert exc.traceback
    assert len(owners) == 1
    assert str(path) not in {file.path for file in process.open_files()}
    with pytest.raises(ValueError, match="closed file"):
        owners[0].read(0, 1)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("usecols", [None, [0], [1], [1, 2]])
def test_csv_duplicate_header_positional_dtype(usecols):
    data = BytesIO(b"a,a,c\n1,1.2-,001\n2,003,002\n")
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.read_csv(
            data,
            usecols=usecols,
            mangle_dupe_cols=False,
            dtype=["int16", "category", "int32"],
        )
    expected = {}
    if usecols is None or 0 in usecols:
        expected["a"] = np.array([1, 2], dtype="int16")
    else:
        expected["a"] = pd.Categorical(["1.2-", "003"])
    if usecols is None or 2 in usecols:
        expected["c"] = np.array([1, 2], dtype="int32")
    assert_eq(pd.DataFrame(expected), result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize(
    "separators", [{}, {"decimal": ","}, {"thousands": "_"}]
)
@pytest.mark.parametrize(
    "rows,tokens",
    [
        ("True\nFaLsE\nNA", {}),
        ("TrUe\nFalse\nNA", {"false_values": ["TrUe"]}),
        ("True\nTrUe\nTRUE", {"false_values": ["True", "TrUe"]}),
        ("False\nFaLsE\nfalse", {"true_values": ["false"]}),
        (
            "shared\nTrUe\nFaLsE",
            {"true_values": ["shared"], "false_values": ["shared"]},
        ),
        ("T\nF\nNA", {"true_values": ["T"], "false_values": ["F"]}),
        ("01\n02", {}),
        ("nonboolean\n1_000", {}),
    ],
)
def test_csv_category_booleans_with_numeric_separators(
    separators, rows, tokens
):
    data = f"flag\n{rows}\n"
    kwargs = {"sep": ";", "dtype": "category", **separators, **tokens}
    expected = pd.read_csv(StringIO(data), **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(data), **kwargs)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("rows", ["1\n2", "1.5\n2.5\nNA", "T\nF", "T\n2"])
def test_csv_category_numeric_precedence_over_boolean_tokens(rows):
    data = f"flag\n{rows}\n"
    kwargs = {
        "dtype": {"flag": "category"},
        "true_values": ["1", "1.5", "T"],
        "false_values": ["2", "2.5", "F"],
    }
    expected = pd.read_csv(StringIO(data), **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.read_csv(StringIO(data), **kwargs)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize(
    "dtype", [["category", int], {"0": "category", "1": int}]
)
def test_csv_category_byte_range_preserves_dtype_width(dtype):
    value = "x" * 1200
    contents = f"{value},7\n" + "next,8\n" * 40
    kwargs = {"header": None, "byte_range": (0, 100)}
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.read_csv(StringIO(contents), dtype=dtype, **kwargs)
    assert result.iloc[0, 0] == value
    assert result.iloc[0, 1] == 7


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("usecols", [[1], ["flag"], [2, 1]])
@pytest.mark.parametrize("options", [{"decimal": ","}, {"thousands": "_"}])
def test_csv_projected_categories_with_separators(
    usecols, options, monkeypatch
):
    import pylibcudf as plc

    parsed = []
    native_read = plc.io.csv.read_csv

    def read(opts):
        parsed.append(opts)
        return native_read(opts)

    monkeypatch.setattr(plc.io.csv, "read_csv", read)
    data = b"id;flag;other\n1;True;040\n2;False;050\n"
    kwargs = {"sep": ";", "usecols": usecols, **options}
    expected = pd.read_csv(
        BytesIO(data),
        dtype={"id": int, "flag": "category", "other": str},
        **kwargs,
    )
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.read_csv(
            BytesIO(data), dtype=[int, "category", str], **kwargs
        )
    if isinstance(usecols[0], int):
        assert len(parsed) == 1
    assert_eq(expected, result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_empty_schema_with_positional_categories(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(pd.errors.EmptyDataError):
            cudf.read_csv(path, dtype=[int, "category"])
        path.write_text("one\n")
        with pytest.raises(
            ValueError, match="Specify data types for all columns"
        ):
            cudf.read_csv(path, dtype=[int, "category"])


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("chunksize", [None, 1])
@pytest.mark.parametrize("placement", ["column", "index", "multiindex"])
def test_csv_writer_arrow_timestamps_use_scalar_precision(
    unit, chunksize, placement
):
    values = pd.to_datetime(
        [
            "2025-01-01",
            "2025-01-02 12:00:01.123",
            "2025-01-03 12:00:02.000001",
            "2025-01-04 12:00:03.000000001",
            None,
        ],
        format="mixed",
    ).as_unit(unit)
    frame = pd.DataFrame(
        {
            "arrow": pd.array(values, dtype=pd.ArrowDtype(pa.timestamp(unit))),
            "numpy": values,
        }
    )
    if placement == "index":
        frame = frame.set_index("arrow")
    elif placement == "multiindex":
        frame = frame.set_index(["arrow", "numpy"])
    kwargs = {"chunksize": chunksize, "na_rep": "missing"}
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame).to_csv(**kwargs)
    assert actual == frame.to_csv(**kwargs)
