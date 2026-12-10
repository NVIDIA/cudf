# cudf.pandas Review Guidelines

These guidelines apply only to `python/cudf/cudf/pandas`. They add to
[`python/cudf/REVIEW_GUIDELINES.md`](../../REVIEW_GUIDELINES.md) and
[`python/REVIEW_GUIDELINES.md`](../../../REVIEW_GUIDELINES.md). The root
[`REVIEW_GUIDELINES.md`](../../../../REVIEW_GUIDELINES.md) defines severity.

cudf.pandas wraps pandas objects in proxy types that try cudf on the GPU first
and fall back to pandas on the CPU. Its goal is to behave exactly like pandas.

## Unacceptable fixes

Flag a change that uses one of these patterns, even if it makes a test pass.
The "Unacceptable fixes" in
[`python/cudf/REVIEW_GUIDELINES.md`](../../REVIEW_GUIDELINES.md) also apply to
cudf.pandas, and to every cudf change that fixes a cudf.pandas failure.

- **Behavior that differs from pandas.** Proxy overrides that suppress an
  exception that pandas raises, or that return a different value. If pandas
  raises an error, cudf.pandas must raise the same error.

## Other rules

- A new `mode.pandas_compatible` conditional needs a reason, such as a
  significant performance cost. cudf.pandas sets this mode to `True`, and the
  default cudf behavior must already agree with pandas.
- Fix the API that gives the wrong result. Do not change testing APIs such as
  `assert_frame_equal` or `assert_series_equal` to hide it.
- A fix for a failure that also happens under plain pandas is not a cudf.pandas
  fix. Such failures come from a missing test dependency or from pandas.
- Proxy fixes belong in `_wrappers/pandas.py`, which registers the proxy types,
  or in the conversion through `cudf.from_pandas` and `to_pandas`. Changes to
  `fast_slow_proxy.py` and `module_accelerator.py` need a reason in the PR.
- In `scripts/pandas-testing-plugin.py`, keep the keys of each dictionary in
  alphabetical order. A reason in `NODEIDS_THAT_FAIL` must name the root cause,
  such as "openpyxl limitation", not only the error type.
- A fix that changes cudf behavior needs a unit test that compares with pandas
  (`assert_eq` or `assert_exceptions_equal`), in `python/cudf/cudf/tests/` for
  cudf or in `python/cudf/cudf_pandas_tests/` for cudf.pandas. A fix must still
  pass with `CUDF_PANDAS_FAIL_ON_FALLBACK=1`, unless the test checks fallback
  behavior.
