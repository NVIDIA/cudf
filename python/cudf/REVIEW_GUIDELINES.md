# cudf Review Guidelines

These guidelines apply only to `python/cudf`. They include cudf.pandas, in
`python/cudf/cudf/pandas`.

Code examples are simplified mock code.

## Correctness

cudf APIs that mirror pandas APIs are expected to match pandas signatures and results wrapped
in cudf objects where applicable. Intentional differences from pandas must be documented.

pandas source code, hosted at https://github.com/pandas-dev/pandas, should be used as the source of truth to understand pandas
runtime implementation.

## Specific review topics

### cudf

#### Avoid private pandas APIs

Do not import or call symbols in non-public API namespaces as defined in the pandas documentation,
https://pandas.pydata.org/docs/reference/index.html. The pandas
API policy makes them unstable. Use public pandas APIs or equivalent local
logic. Vendor the APIs or logic from private pandas APIs as a last resort.

```python
# Bad
from pandas._libs.tslibs.parsing import guess_datetime_format
from pandas.core.dtypes.common import is_bool_dtype

# Good
from pandas.api.types import is_bool_dtype
from pandas.tseries.api import guess_datetime_format
```

#### Do not use PyArrow as a CPU backend

Do not run an operation through `pyarrow.compute` on the CPU instead of pylibcudf.
Arrow is an interchange format, not an execution backend for cudf
operations.

```python
# Bad: copies to the host and computes on the CPU
result = pc.utf8_upper(self._column.to_arrow())
return cudf.Series.from_arrow(result)

# Good
return self._return_or_inplace(self._column.to_upper())
```

#### Return cudf objects from cudf APIs

Public cudf methods must not return `pd.Series`, `pd.Index`, or
`pd.DataFrame` unless explicitly documented.

```python
# Bad
return pd.Series(new_col.values_host)

# Good
return self._return_or_inplace(new_col)
```

#### Access column buffers through `PylibcudfFunction` or `ColumnBase.access`

Pass `ColumnBase.plc_column` to pylibcudf only inside a `ColumnBase.access`
context. Outside the context, a spillable buffer is permanently marked as
unspillable, and a write does not trigger copy-on-write.

- Use `mode="read"` when pylibcudf only reads the column, and `mode="write"`
  when pylibcudf modifies the column in place.
- Use `scope="internal"` when the pointer stays within cudf. Use
  `scope="external"` only when the pointer leaves cudf, such as in
  `__cuda_array_interface__`, because it makes the buffer unspillable.

Use `PylibcudfFunction` when one pylibcudf function takes the columns and
returns the result. It accesses every `ColumnBase` argument, packs a
`ColumnList` argument into a `plc.Table`, and sets the result dtype with a
dtype policy, such as `same_dtype_policy`. Use `ColumnBase.access` directly only
when the operation needs more than one pylibcudf call, modifies the column in
place, or does not return a column.

```python
# Bad: the plc_column is used outside an access context
return ColumnBase.create(
    plc.strings.case.to_upper(self.plc_column), self.dtype
)

# Good
return PylibcudfFunction(
    plc.strings.case.to_upper, same_dtype_policy
).execute_with_args(self)

# Good: pylibcudf modifies the column in place
with self.access(mode="write", scope="internal"):
    plc.filling.fill_in_place(self.plc_column, begin, end, plc_fill_value)
```

#### Get the MLIR type of an extension struct from the data model

Only the data model of an extension type, such as `MaskedTypeModel`, creates
its identified struct type. Lowering code must get that type from the builder.
Another `llvm.StructType.new_identified` call creates a different type that
does not match the model.

```python
# Bad
struct_ty = llvm.StructType.new_identified(
    masked_type.name, [value_mlir, valid_mlir]
)

# Good
struct_ty = builder.get_mlir_type(masked_type)
```

#### Do not assert the payload of a null value

`MaskedType` holds a payload and a validity bit. The payload of an invalid
value is undefined. Tests must not assert it.

```python
sr = cudf.Series([1, None])
result = sr.apply(lambda x: x + 1)

# Bad: reads the payload of the null row
data = cp.asarray(result._column.data).view(np.int64)
assert data.tolist() == [2, 1]

# Good
assert_eq(result, cudf.Series([2, None]))
```

#### Test string UDFs with multi-byte UTF-8

`len` and other character-based string operations count characters, not
bytes. Test them with multi-byte UTF-8 strings.

```python
# Bad: ASCII input cannot tell characters from bytes
sr = cudf.Series(["abc", "de"])

# Good
sr = cudf.Series(["abc", "ñé", "日本語"])
```

### cudf.pandas

cudf.pandas wraps pandas objects in proxy types that try cudf on the GPU first
and fall back to pandas on the CPU. Its goal is to behave exactly like pandas.
The cudf rules also apply to cudf.pandas, and to every cudf change that fixes a
cudf.pandas failure.

#### Do not raise only to force the cudf.pandas fallback to match pandas

Do not raise an exception in cudf only to make cudf.pandas fall back to
pandas on the CPU to produce identical behavior as pandas.

```python
# Bad: the GPU path is small to add, but the fix raises instead
if method == "nearest":
    raise NotImplementedError("method='nearest' is not supported")
```

#### Verify fixes without the CPU fallback

A fix that changes cudf behavior needs a regression test that compares with
pandas, such as with `assert_eq` or `assert_exceptions_equal`. The test must
pass with `CUDF_PANDAS_FAIL_ON_FALLBACK=1`, unless it tests the fallback
itself. CI does not set this variable, so a test can pass through the pandas
fallback after the GPU path raises.

```bash
CUDF_PANDAS_FAIL_ON_FALLBACK=1 python -m pytest -p cudf.pandas \
    python/cudf/cudf_pandas_tests/test_cudf_pandas.py::test_new_behavior
```

#### Propagate pandas errors

Proxy overrides must not suppress an exception that pandas raises, or return a
different value. If pandas raises an error, cudf.pandas must raise the same
error.

```python
# Bad: pandas raises KeyError, but the proxy returns None
def __getitem__(self, key):
    try:
        return super().__getitem__(key)
    except KeyError:
        return None
```

#### Avoid new `mode.pandas_compatible` conditionals

The default cudf behavior, without cudf.pandas, should already match pandas behavior.
Avoid adding new `mode.pandas_compatible` conditional logic to make cudf.pandas match
pandas behavior.

```python
# Bad: the default cudf behavior differs from pandas
if cudf.get_option("mode.pandas_compatible"):
    return result.astype("float64")
return result
```
