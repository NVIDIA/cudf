# The pandas test harness for cudf.pandas

This file describes `python/cudf/cudf/pandas/scripts/run-pandas-tests.sh` and
`python/cudf/cudf/pandas/scripts/pandas-testing-plugin.py`. The
`update-pandas-testing` and `debug-cudf-pandas` skills both use them.

## The `pandas-testing/` checkout

`run-pandas-tests.sh` creates a `pandas-testing/` directory in the current
working directory. It has two independent guards:

- It clones the `v<installed pandas version>` tag into `pandas-testing/pandas/`
  only if that directory is missing.
- It copies the tests into `pandas-testing/pandas-tests/` only if that directory
  is missing. The copy includes `conftest.py`, a vendored `pyproject.toml`, and
  the `tests/` tree with its `pandas.tests` imports rewritten to relative
  imports.

The script never refreshes an existing checkout. So:

- If the checkout is from an earlier pandas version, the script silently reuses
  the old tests. Use a fresh working directory, or remove the whole
  `pandas-testing/`, for each pandas version.
- If you change `run-pandas-tests.sh` in a way that changes what it puts in
  `pandas-testing/`, remove the checkout before you run it again.
- Removing only `pandas-tests/` copies a clean test tree from the existing clone.
  It does not fetch a new pandas version.
- Edits under `pandas-testing/` persist into every later run. Never edit the
  vendored pandas test files.

```bash
rm -rf pandas-testing/pandas-tests/   # copy a clean test tree from the existing clone
rm -rf pandas-testing/                # full reset, for a new pandas version or a changed run-pandas-tests.sh
```

Never stage or commit files from `pandas-testing/`.

## How the script runs pytest

The script runs `python -m pytest` from `pandas-testing/pandas-tests/` with:

- `-p cudf.pandas` and `-p cudf.pandas.scripts.pandas-testing-plugin`. The
  plugin is imported from the installed cudf package, so cudf must be an
  editable install from this repository. Otherwise, edits to the plugin have no
  effect. Check with `python -c "import cudf; print(cudf.__file__)"`.
- `--import-mode=importlib`.
- `-m "not slow and not single_cpu and not db and not network"`, which deselects
  some tests.
- `--disable-warnings`.
- `PANDAS_CI=1` in the environment.

Extra arguments go to pytest, for example node IDs or `--report-log=pr.json`.
After the run, the script moves `*.json` files from `pandas-tests/` up to
`pandas-testing/`.

The vendored `pyproject.toml` sets `xfail_strict = true`. So a test that is
marked `xfail` without `strict=False` and passes is reported as
`XPASS(strict)` and fails the run. The `xfail(strict=False)` marker of
`NODEIDS_THAT_MAY_FAIL` overrides this: such a test reports `XPASS` and does
not fail the run.

## The plugin dictionaries

Most dictionaries have keys that are pytest node IDs of the form
`tests/<path>.py::<test>[<params>]`, and values that are a short reason.
`NODEIDS_PATHS_TO_SKIP` has keys that are only file paths (`tests/<path>.py`)
or directory paths (`tests/<dir>/`). All paths and node IDs are relative to
`pandas-testing/pandas-tests/`. Keep the keys in each dictionary in
alphabetical order.

| Dictionary | Action | Use for |
|---|---|---|
| `NODEIDS_PATHS_TO_SKIP` | Ignore at collection | Whole files or directories of tests that cudf.pandas cannot support |
| `NODEIDS_TO_SKIP` | Deselect before running | Individual tests of behavior that cudf.pandas cannot support, for example tests of private pandas APIs |
| `NODEIDS_TO_SKIP_WHEN_SHARDED` | `skip`, only with `--num-shards` > 1 | Tests that fail only because sharding changes the test order |
| `NODEIDS_THAT_MAY_FAIL` | `xfail(strict=False)` | Flaky or environment-sensitive tests |
| `NODEIDS_THAT_FAIL` | `xfail` (strict) | Tests that fail because of a bug in cudf.pandas, or a bug or bad assumption in pandas |

By default, `pytest_ignore_collect` ignores every file and directory in
`NODEIDS_PATHS_TO_SKIP`, and `pytest_collection_modifyitems` deselects every
test in `NODEIDS_TO_SKIP`. These tests do not appear in the output at all. Pass
`--collect-skipped` to collect them with `skip` markers instead, for example to
list every test with `--collect-only`.

`pytest_ignore_collect` and `pytest_collection_modifyitems` apply only the first
matching dictionary in this order: `NODEIDS_TO_SKIP`,
`NODEIDS_TO_SKIP_WHEN_SHARDED`, `NODEIDS_PATHS_TO_SKIP`,
`NODEIDS_THAT_MAY_FAIL`, `NODEIDS_THAT_FAIL`.

A test in `NODEIDS_THAT_FAIL` that now passes reports `XPASS(strict)`. Remove
its entry. A test that pandas itself marks `xfail(strict=True)` and that passes
under cudf.pandas must go in `NODEIDS_TO_SKIP`, because an `xfail` marker from
the plugin does not override the strict marker from pandas.
