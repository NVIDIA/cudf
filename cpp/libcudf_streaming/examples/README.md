# Experimental table actor graph

This prototype requires a build containing
[RapidsMPF #1397](https://github.com/rapidsai/rapidsmpf/pull/1397). Install that
build before configuring libcudf_streaming.

Build libcudf_streaming with `BUILD_EXAMPLES=ON`. `example_actor_graph` reads one named column from local Parquet, sorts each nonempty physical row group independently, and writes each result to a separate file.

```sh
CUDA_VISIBLE_DEVICES=0 build/examples/example_actor_graph out key input.parquet
```

The example writes `out/rank-0/part-N.parquet` in the single-device case. Use a fresh output path. The sink publishes complete parts and rejects existing part files.

C++ callers use `cudf_streaming::experimental`. Include `<cudf_streaming/experimental/table_actors.hpp>` for table factories. This example uses the table builder, which also supports native Quent tracing. `sort_chunk` and `estimate_sort_bytes` stand for the evaluator and memory estimate defined in [the full example](example_actor_graph.cpp). Under `MESSAGE_BEFORE`, a map also supplies a metadata transform.

```cpp
namespace graph = cudf_streaming::experimental;
graph::actor_graph_builder builder;
auto input  = builder.add(graph::parquet_scan({"input.parquet"}, {"key"}));
auto sorted = builder.add(graph::map(sort_chunk, estimate_sort_bytes), input);
builder.add(graph::parquet_directory_sink("out", {"key"}), sorted);
builder.build().run();
```

Use `rrun` to assign one GPU per rank. The example distributes input files across ranks. [Native Quent setup](../quent/README.md) is available when the optional bridge is enabled.

To use table factories with the RapidsMPF builder, pass `as_actor_spec(parquet_scan(...))`
to `rapidsmpf::streaming::experimental::actor_graph_builder::add()`. The adapter
returns a RapidsMPF actor specification. Use the table builder above when native
table graph tracing is needed. Shared outputs in `MESSAGE_BEFORE` mode also
require a table metadata fanout hook, which the table builder provides.
