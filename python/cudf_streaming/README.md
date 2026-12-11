# cudf_streaming

cudf_streaming provides Python/Cython bindings for libcudf_streaming, enabling GPU-accelerated streaming data processing built on top of libcudf and rapidsmpf.

## Installation

```bash
pip install cudf-streaming-cu12  # For CUDA 12
pip install cudf-streaming-cu13  # For CUDA 13
```

## Experimental actor graphs

Use `cudf_streaming.experimental.actor_graph` to build a graph of native Parquet actors and custom actors. The builder returns references to outputs, inserts fanout for shared outputs, and validates the graph before execution. Fanout defaults to spillable buffering so each branch can advance independently. In either metadata mode, the builder can use bounded fanout when every branch passes through zero or more `CHUNKWISE` actors to a `DRAIN_FIRST` actor. The API may change as we test it with more operators.

The graph runs once with a caller-owned RapidsMPF context. Pass a tuple of input references to `add()` for an actor with several ordered inputs. Built-in factories and custom actor specifications declare their ports, supported metadata modes, collective ID counts, and any input progress guarantees. The caller holds the assigned collective IDs until execution finishes. In `MetadataMode.SINGLE_MESSAGE_FIRST`, each producer sends one `ChannelMetadata` message before its table chunks. Each fanout branch reads its own metadata or closes its channel. If a graph fails while a native actor is waiting for memory, the borrowed runner may wait for that request to finish under the context's reservation policy.

Wrap a custom Python coroutine with `ActorSpec`. It receives ordered channels, the context, and its assigned IDs through `ActorIO`. The runner handles cleanup of graph channels. `receive()` yields a sequence number and a `TableChunk`, which may still be spilled, and returns `None` at end of input. A metadata-first actor handles metadata on the channel before it starts receiving table chunks.

Declare `InputProgress.CHUNKWISE` for a unary actor with an output that handles one chunk and sends its result before reading the next chunk. It also handles the initial metadata and end of input without waiting on unrelated work. Declare `InputProgress.DRAIN_FIRST` for a unary actor that can receive any initial metadata and drain or close its input while its output remains unread. Both guarantees require progress independent of sibling branches. If an actor has no such guarantee, use the default `UNSPECIFIED`. Both map variants declare `CHUNKWISE`, so their evaluators must be able to finish each call independently of end of input and other branches.

```python
from cudf_streaming.experimental.actor_graph import ActorSpec

async def append(io):
    sequence = 0
    for port in range(2):
        while (item := await io.receive(port)) is not None:
            _, chunk = item
            if not await io.send(chunk, sequence=sequence):
                return
            sequence += 1

rows = builder.add(ActorSpec(append, inputs=2), (left, right))
```

In C++, wrap a coroutine that takes `actor_io` in an `actor_spec` and use `receive_chunk()` and `send_chunk()` from `experimental/table_actors.hpp`. Both APIs expose the underlying channels and context for algorithms that buffer, sample, or replay their inputs.

`ActorGraph.run()` starts an asyncio loop for graphs that contain Python coroutine actors. Native actors can run alongside those actors. `map` creates a Python coroutine actor whose evaluator handles reload and reservations. `map_sync` creates a native actor that reserves memory, reloads the chunk, and calls a synchronous Python evaluator. A graph that contains only native actors can call Python this way without starting an asyncio loop. Both map actors require an explicit preservation policy or a metadata transform in metadata-first mode.

See the [pointwise Polars example](../cudf_polars/examples/pointwise_streaming_graph.py) for a native Parquet scan, a native map actor that calls a Python projection, and a native directory sink. See the [C++ examples](../../cpp/libcudf_streaming/examples/README.md) for a standalone graph and native Quent tracing.

The [static Polars join example](../cudf_polars/examples/static_join_streaming_graph.py) compares shuffle and broadcast layouts for inner, left, and right equijoins. Run it with `rrun -n 2 python python/cudf_polars/examples/static_join_streaming_graph.py /path/to/fresh/shared/scratch --how left`. These actors use `MetadataMode.NO_MESSAGES`. Each collective stream needs at least one typed chunk globally, which can be empty. The current Parquet scan skips empty row groups. Join output columns follow logical left/right order and row order is unspecified.

Use a dedicated communicator because a collective failure can abort it. Treat any rank failure as a failed run. Output parts are published individually, so a failed run may leave partial results on disk.
