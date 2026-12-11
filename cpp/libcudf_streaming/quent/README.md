# Native Quent prototype

The bridge generates C++ bindings and a Rust static archive from the existing cuDF Quent telemetry model. The graph runner and Parquet example link the archive directly. They use no Python runtime.

From the cuDF checkout, build the archive with Cargo.

```sh
bridge_target=/tmp/cudf-streaming-quent-bridge
cargo build --locked --manifest-path cpp/libcudf_streaming/quent/Cargo.toml --target-dir "$bridge_target" --release
```

Configure the libcudf_streaming build with `BUILD_EXAMPLES=ON`, `CUDF_STREAMING_QUENT_BRIDGE_LIBRARY` set to `$bridge_target/release/libcudf_streaming_quent_bridge.a`, and `CUDF_STREAMING_QUENT_BRIDGE_INCLUDE` set to the Cargo build script's `out/cxxbridge/include` directory. That directory contains `cudf-streaming-quent-bridge/gen/quent.hpp` and `rust/cxx.h`.

Run `example_actor_graph` with `CUDF_STREAMING_QUENT_TRACE_DIR` set to a local trace destination. The arguments are output directory, input column name, and one or more input Parquet paths. The example passes RapidsMPF options to the graph, declares its logical plan, and associates each native actor with its source node. The output directory contains one Parquet part per nonempty input row group and the trace destination contains a Quent context with model metadata and event streams.

Create one Quent observer per graph run. The observer flushes the trace when it is destroyed after `run()` returns. With UCXX enabled, the example uses `rrun` to create a communicator for Quent. Rank 0 owns the query and logical plan. All ranks record their own workers and physical actors under the same query and report their status before rank 0 records the terminal event.

Set `CUDF_STREAMING_QUENT_COLLECTOR` to use an external collector. For local file export, every rank should use the same trace directory. The analyzer can group the resulting context directories by engine ID.

SPMD setup has a deadline. Completion waits for all live ranks by default so work skew does not fail a healthy query. A caller can set `quent_spmd::completion_timeout`. The graph may abort the tracing communicator on a control-collective error, so dedicate that communicator to tracing.
