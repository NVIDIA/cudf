# dask_cudf Review Guidelines

These guidelines apply only to `python/dask_cudf`. They add to the shared Python
rules in [`python/REVIEW_GUIDELINES.md`](../REVIEW_GUIDELINES.md). The root
[`REVIEW_GUIDELINES.md`](../../REVIEW_GUIDELINES.md) defines severity.

## Dask Integration

- dask_cudf must work with the Dask DataFrame API. Flag API compatibility
  issues.
- Serialization and deserialization of GPU objects must be correct.
- Partition operations must preserve data integrity. Flag incorrect partition
  handling.
