# Experimental table actor graph

Build libcudf_streaming with `BUILD_EXAMPLES=ON`. `example_actor_graph` reads one named column from local Parquet, sorts each nonempty physical row group independently, and writes each result to a separate file.

```sh
CUDA_VISIBLE_DEVICES=0 build/examples/example_actor_graph out key input.parquet
```

The example writes `out/rank-0/part-N.parquet` in the single-device case. Use a fresh output path. The sink publishes complete parts and rejects existing part files.

C++ callers use `cudf_streaming::experimental`. Include `<cudf_streaming/experimental/table_actors.hpp>` for the built-in factories or `<cudf_streaming/experimental/actor_graph.hpp>` for the builder and custom actor specifications. Build a graph once and run it once. `map` takes a memory estimate for the UDF's output and scratch space and uses it with the cost of reloading spilled input. Under `SINGLE_MESSAGE_FIRST`, actors receive one metadata message before any chunks and a map supplies a transform for that message.

```cpp
namespace graph = cudf_streaming::experimental;
graph::actor_graph_builder builder;
auto input  = builder.add(graph::parquet_scan({"input.parquet"}, {"key"}));
auto sorted = builder.add(graph::map(sort_chunk, estimate_sort_bytes), input);
builder.add(graph::parquet_directory_sink("out", {"key"}), sorted);
builder.build().run();
```

Use `rrun` to assign one GPU per rank. The example distributes input files across ranks. [Native Quent setup](../quent/README.md) is available when the optional bridge is enabled.
