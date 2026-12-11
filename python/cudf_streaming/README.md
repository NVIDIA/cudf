# cudf_streaming

cudf_streaming provides Python/Cython bindings for libcudf_streaming, enabling GPU-accelerated streaming data processing built on top of libcudf and rapidsmpf.

## Installation

```bash
pip install cudf-streaming-cu12  # For CUDA 12
pip install cudf-streaming-cu13  # For CUDA 13
```

## Experimental actor graphs

Use `cudf_streaming.experimental.actor_graph` to build a graph of native Parquet actors and Python custom actors. Import `ActorGraphBuilder` and the actor factories from that module. The builder returns references to outputs, inserts bounded fanout for shared outputs, and validates the graph before execution. The API may change as we test it with more operators.

The graph runs once with a caller-owned RapidsMPF context. Each actor supports at most one input and one output. The caller holds any reserved collective IDs until execution finishes. With `MetadataMode.SINGLE_MESSAGE_FIRST`, every producer sends one `ChannelMetadata` message before its table chunks. Fanout forwards that message to each branch. Each fanout branch must read its initial metadata or close its channel. Active branches must make progress concurrently. If a graph fails while a native actor is waiting for memory, the borrowed runner may wait for that request to finish under the context's reservation policy.

`ActorGraph.run()` starts an asyncio loop for graphs that contain Python coroutine actors. Native actors can run alongside those actors. `map` creates a Python coroutine actor whose evaluator handles reload and reservations. `map_sync` creates a native actor that reserves memory, reloads the chunk, and calls a synchronous Python evaluator. A graph that contains only native actors can call Python this way without starting an asyncio loop. Both map actors require an explicit preservation policy or a metadata transform in metadata-first mode.

See the [pointwise Polars example](../cudf_polars/examples/pointwise_streaming_graph.py) for a native Parquet scan, a native map actor that calls a Python projection, and a native directory sink. See the [C++ examples](../../cpp/libcudf_streaming/examples/README.md) for a standalone graph and native Quent tracing.
