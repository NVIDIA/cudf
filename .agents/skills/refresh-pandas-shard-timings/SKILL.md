---
name: refresh-pandas-shard-timings
description: Refresh or validate cuDF's pandas test shard timing snapshot during a pandas upgrade or off-cycle, including when earlier measurements came from an unreliable runner.
---

# Refresh pandas shard timings

A shard layout defines how pandas tests are assigned to CI jobs.

- **Node-ID sharding (nightly CI)** collects the full suite on every shard, then assigns each test to a shard by hashing its pytest node ID.
- **Hybrid sharding (PR CI)** assigns most files whole to one shard, balancing them with the measured runtimes in `ci/cudf_pandas_scripts/pandas-tests/shard-file-timings.json`. Other shards skip collecting those files. Six heavy files are collected on every shard and split by node ID.

Use a fresh working directory outside the checkout and set `repo` to the absolute checkout path. Activate a CI-like environment with the target pandas version and the pandas test dependencies. Verify that `python -c "import cudf; print(cudf.__file__)"` points to the checkout being tested. For an off-cycle refresh, use the pandas version whose suite PR CI currently runs.

## Measure and generate a candidate

Reuse a complete, passing, unsharded pytest report from the target version if its timings are representative. If the source runner was overloaded or unhealthy, discard its timings and remeasure on a healthy, otherwise idle runner comparable to PR CI. A passing exit code alone does not establish timing quality.

Run the full suite with eight workers when a fresh report is needed. The runner stages tests for the installed pandas version and moves the report to `pandas-testing/pr.json`.

```bash
runner="$repo/python/cudf/cudf/pandas/scripts/run-pandas-tests.sh"
bash "$runner" --numprocesses 8 --tb=line --max-worker-restart=3 \
  --dist worksteal --report-log=pr.json > timing-baseline.txt 2>&1
```

Generate the candidate outside the checkout. If reusing a report, pass its absolute path in place of `pandas-testing/pr.json`.

```bash
snapshot="$repo/ci/cudf_pandas_scripts/pandas-tests/shard-file-timings.json"
timings="$PWD/shard-file-timings.json"
python "$repo/ci/cudf_pandas_scripts/pandas-tests/generate-shard-file-timings.py" \
  --output "$timings" pandas-testing/pr.json
```

## Verify both shard layouts

For validation without updating weights, set `timings` to the absolute path of the checked-in snapshot and start here.

Run both layouts using the shard count in `.github/workflows/pr.yaml` (currently three). Compare collected node IDs and skip/xfail markers from the actual eight-worker runs. A green run can still lose tests if file assignment changes import-time parametrization.

```bash
set -eo pipefail
runner="$repo/python/cudf/cudf/pandas/scripts/run-pandas-tests.sh"
scripts="$repo/.agents/skills/refresh-pandas-shard-timings/scripts"
num_shards=3
for layout in node hybrid; do
  layout_args=()
  if [[ $layout == hybrid ]]; then layout_args=("--shard-file-timings=$timings"); fi
  for ((shard=0; shard<num_shards; shard++)); do
    output="$layout-$shard"
    PYTHONPATH="$scripts${PYTHONPATH:+:$PYTHONPATH}" bash "$runner" \
      --numprocesses 8 --tb=line --max-worker-restart=3 --dist worksteal \
      --shard-id "$shard" --num-shards "$num_shards" "${layout_args[@]}" \
      -p check_shard_coverage --shard-coverage-output="$PWD/$output.jsonl" \
      --report-log="$output.json" > "$output.txt" 2>&1
    test -s "$output.jsonl"
  done
  LC_ALL=C sort "$layout"-[0-9]*.jsonl > "$layout.coverage"
  jq -c '.[0]' "$layout.coverage" | uniq -d > "$layout.duplicates"
  test ! -s "$layout.duplicates"
done
diff -u node.coverage hybrid.coverage
```

Investigate coverage or marker differences and sharding-only failures before changing skip rules. If markers change during a version upgrade, regenerate from the final passing unsharded report and repeat the checks. For a refresh, run `cp "$timings" "$snapshot"` only after both layouts pass and agree. Report the pandas version, runner, and slowest hybrid shard time. If comparing old and new weights, measure both on the same healthy runner configuration.
