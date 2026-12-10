# cudf Review Guidelines

These guidelines apply only to `python/cudf`. They add to the shared Python rules in
[`python/REVIEW_GUIDELINES.md`](../REVIEW_GUIDELINES.md). The root
[`REVIEW_GUIDELINES.md`](../../REVIEW_GUIDELINES.md) defines severity.
cudf.pandas has more rules in
[`python/cudf/cudf/pandas/REVIEW_GUIDELINES.md`](cudf/pandas/REVIEW_GUIDELINES.md).

For cudf, null handling, memory safety, and pandas API compatibility are paramount.

## pandas Compatibility

- The API must match pandas behavior where pandas documents it.
- Differences from pandas must be documented.
- Use nullable dtypes throughout, not NumPy masked arrays.

### Unacceptable fixes

Flag a change that uses one of these patterns, even if it makes a test pass.
They apply to all cudf code, including fixes for cudf.pandas failures.

- **Special cases for one test.** Narrow logic that targets only the failing
  tests, such as a special case for one dtype and shape. The fix must correct
  the general mismatch with the pandas API contract.
- **CPU fallback as the fix.** Raising an exception in cudf only to force the
  cudf.pandas fallback to pandas. This is acceptable only when GPU support
  needs a large new feature in cudf, such as a new class.
- **Private pandas APIs.** Imports or calls of symbols from `pandas.core`,
  `pandas.compat`, or any underscored pandas module, such as
  `pandas._libs.tslibs.parsing`. The pandas API policy makes them unstable. Use
  public pandas APIs or equivalent local logic.
- **PyArrow as a CPU backend.** Running an operation through `pyarrow.compute`
  on the CPU instead of cudf or libcudf. Arrow is an interchange format, not an
  execution backend for cudf operations. The only exception is an operation
  whose exact semantics libcudf does not support, when the PR description
  states this and the fallback was agreed with a maintainer.
- **pandas objects from cudf APIs.** Public cudf methods that return
  `pd.Series`, `pd.Index`, or `pd.DataFrame`. They must return cudf objects,
  built with `_return_or_inplace`, `_from_column`, or the other cudf container
  helpers.

## Type System

- Handle the cuDF-specific types (decimal, struct, list) correctly.
- Type promotion rules must match the expected behavior.
- Categorical handling must be consistent with pandas.

## UDFs

These rules apply to the user-defined function (UDF) code in
`python/cudf/cudf/core/udf/` and its `mlir_backend/` subdirectory. The UDFs
compile with numba-cuda-mlir (`numba_cuda_mlir`). Row, groupby, and rolling
`apply` each have their own path. Review a change to one path with its own
tests: support in one path does not show support in another.

### One compiler backend

- Types, signatures, typing templates, registries, and data models must come
  from `numba_cuda_mlir` and its vendored Numba namespace
  (`numba_cuda_mlir.numba_cuda`). Do not mix in classes from stock `numba` or
  `numba.cuda`. A class that looks the same can fail dispatch by identity.
- Register typing and lowering with the registries that the active compiler
  uses (`typing_registry`, `lowering_registry`, `register_model`), before the
  first compilation.

### Types and data models agree

- For each extension type, the logical type, the MLIR representation, the
  byte size, the field order, the alignment, the argument handler, and the
  output marshaller must agree.
- Get the model of a type from the active model manager where possible. Do not
  build a second copy of an identified struct type.
- An extension struct that crosses a kernel boundary, such as `mlir_string`, is
  passed by pointer, not as an array element.
- A change to one stage of a type (typing, model, lowering, marshalling, or
  cleanup) must update every producer and consumer of that representation. A
  type without a matching model, lowering, marshaller, or cleanup path is
  incomplete even if its unit test passes.

### Null semantics

- `MaskedType` holds a payload and a validity bit. The payload of an invalid
  value is undefined. Tests must not assert it.
- Operator typing resolves the payload operation. Lowering propagates validity:
  for two masked operands, the result is valid only when both are valid. A
  masked value and a scalar keep the validity of the masked value.
- `cudf.NA`, `NAType`, branch unification (`MaskedType.unify`), casts, and
  `pack_return` form one chain. A change to one of them must keep the others
  consistent.
- Datetime and timedelta operations must use the unit-aware scalar lowering,
  not integer operations on the raw payload.

### Ownership of strings and other managed values

- Decide for each value whether it is borrowed or owned. A borrowed value,
  such as an `mlir_string` with a null `meminfo` or a `CooperativeArrayType`
  group view, is never freed. It must not outlive the column that it points
  into.
- An owned value must expose its NRT `MemInfo`, stay alive when it escapes into
  an output slot, and be released exactly once for each owned reference.
- Read-only string operations (`len`, comparisons, `find`, `startswith`, and
  similar) must not allocate. `len` counts characters, not bytes. Test it with
  multi-byte UTF-8.
- Balanced NRT allocation statistics do not show that no use-after-free
  happens. When ownership changes, ask for behavior tests and a Compute
  Sanitizer run.

### Cooperative execution

- Row `apply` runs one thread per row. Groupby `apply` runs one CUDA block per
  group, and one thread writes the result of the group.
- A block-shared allocation needs one allocating thread, a broadcast of the
  pointer and its owner, and synchronization before each consumer and before
  the memory is freed. Per-thread NRT reasoning does not show that a
  cooperative operation is safe.
- Check empty groups, shared-memory sizes of multi-stage reductions such as
  variance, and the accumulator dtype of reductions.

### Rolling apply

- Rolling UDFs compile in `rolling_utils.py`. Check the window bounds,
  `min_periods`, the output validity, empty input, and the kernel cache keys.
- Rolling `apply` rejects input with nulls with `NotImplementedError`. A change
  must keep this, unless the change deliberately supports nulls and tests it.

### Test scope

- A typing test shows that typing resolves, not that the representation or the
  execution is correct. A small kernel test shows that registration and
  lowering work, not cuDF marshalling.
- An integration test through the cuDF API (`DataFrame.apply`,
  `Series.apply`, `GroupBy.apply`, `Rolling.apply`) shows only the path that it
  reaches. Check that it reaches the changed code.
- New tests must fail without the change, for the intended reason.
- Test borrowed and owned values, literal and runtime validity, nullable
  inputs, and unsupported types where they apply.
