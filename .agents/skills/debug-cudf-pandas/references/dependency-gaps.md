# Step 4c detail: fix a dependency or environment gap

1. **Identify the missing dependency.** Check what pandas CI installs by examining their CI config files (available in `pandas-testing/pandas/ci/deps/`). Common culprits: `xlsxwriter`, `lxml`, `odfpy`, `python-calamine`, `pyxlsb`.

2. **Add to `dependencies.yaml`** under the `test_python_pandas_tests` section, which the `pandas_tests` file key includes. Pip installs get these packages from the `pandas[...]` extras; conda environments list them explicitly in the `output_types: [conda]` block:

```yaml
  test_python_pandas_tests:
    common:
      ...
      # mimics pandas extras for conda
      - output_types: [conda]
        packages:
          - <new-package>
```

3. **Regenerate dependency files:**

```bash
rapids-dependency-file-generator
```

This propagates the change to `python/cudf/pyproject.toml` and any other generated files.

4. **If the test still fails even with the dependency present** (e.g. the test has a genuine pandas/upstream bug that happens regardless), xfail it with an explanation:

```python
"tests/io/excel/test_openpyxl.py::test_name": "<root cause explanation>",
```

The explanation string in the xfail dict should describe the *root cause* (e.g. "openpyxl limitation", "pandas test bug: assumes xlsxwriter present"), not just the error message.
