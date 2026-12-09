# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pickle

import pytest

from polars import _plr as polars

from cudf_polars.dsl.expressions.boolean import BooleanFunction
from cudf_polars.dsl.expressions.datetime import TemporalFunction
from cudf_polars.dsl.expressions.string import StringFunction
from cudf_polars.dsl.expressions.struct import StructFunction
from cudf_polars.utils.versions import POLARS_VERSION_LT_22


@pytest.fixture(
    params=[BooleanFunction, StringFunction, TemporalFunction, StructFunction]
)
def function(request):
    return request.param


def test_function_name_serialization_all_values(function):
    # Test serialization and deserialization for all values of function.Name
    for name in function.Name:
        serialized_name = pickle.dumps(name)
        deserialized_name = pickle.loads(serialized_name)
        assert deserialized_name is name


def test_function_name_invalid(function):
    # Test invalid attribute name
    with pytest.raises(AttributeError, match="InvalidAttribute"):
        assert function.Name.InvalidAttribute is function.Name.InvalidAttribute


def test_from_polars_all_names(function):
    # Test that all valid names of polars expressions are correctly converted
    polars_function = getattr(polars._expr_nodes, function.__name__)
    polars_names = {name for name in dir(polars_function) if not name.startswith("_")}
    # Check names advertised by polars are the same as we advertise
    expected_names = set(function.Name.__members__)
    if function == StructFunction:
        expected_names -= {"FieldByIndex", "MultipleFields"}
    if POLARS_VERSION_LT_22:
        expected_names -= {"DateDiff", "FormatWithSpecs", "FromCodePoint"}
    assert polars_names == expected_names
    for name in polars_names:
        attr = getattr(polars_function, name)
        assert function.Name.from_polars(attr) is function.Name[name]


def test_from_polars_invalid_attribute(function):
    # Test converting from invalid attribute name
    with pytest.raises(ValueError, match=f"{function.__name__} required"):
        function.Name.from_polars("InvalidAttribute")


def test_from_polars_invalid_polars_attribute(function):
    # Test converting from polars function with invalid attribute name
    with pytest.raises(AttributeError, match="InvalidAttribute"):
        function.Name.from_polars(f"{function.__name__}.InvalidAttribute")
