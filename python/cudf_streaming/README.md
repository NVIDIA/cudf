# cudf_streaming

cudf_streaming provides Python/Cython bindings for libcudf_streaming, enabling GPU-accelerated streaming data processing built on top of libcudf and rapidsmpf.

## Installation

```bash
pip install cudf-streaming-cu12  # For CUDA 12
pip install cudf-streaming-cu13  # For CUDA 13
```

## Experimental actor graphs

This prototype requires C++ and Python builds containing
[RapidsMPF #1397](https://github.com/rapidsai/rapidsmpf/pull/1397). Install those
before building cudf_streaming. The normal package dependencies do not yet provide
these experimental interfaces.

RapidsMPF connects and runs the actors. cudf_streaming provides table actor
factories for Parquet I/O, maps, shuffles, and static joins. The interfaces are
experimental and may change.

Given a caller-owned RapidsMPF `context`, compose a pipeline with the generic
builder:

```python
from rapidsmpf.streaming.experimental.actor_graph import ActorGraphBuilder
from cudf_streaming.experimental.actor_graph import (
    parquet_scan,
    parquet_directory_sink,
)

builder = ActorGraphBuilder()
rows = builder.add(parquet_scan(["input.parquet"], columns=["key"]))
builder.add(parquet_directory_sink("output", ["key"]), rows)
builder.build().run(context)
```

Each factory declares its required inputs and outputs. Pass a tuple of references
for an actor with several inputs. Reusing a reference adds fanout. The graph runs
once, and the caller retains any collective ID reservations until it finishes.
See the [shared builder guide](https://github.com/rjzamora/rapidsmpf/blob/feature/actor-graph-builder/docs/source/background/actor-graphs.md)
for metadata modes and fanout guarantees.

### Custom table actors

Use RapidsMPF `ActorSpec` for actors that exchange raw messages. Use `table_actor_spec`
for table chunk helpers. Given output references `left` and `right`, this actor
consumes their chunks in order:

```python
from cudf_streaming.experimental.actor_graph import table_actor_spec


async def append(io):
    sequence = 0
    for port in range(2):
        while (item := await io.receive(port)) is not None:
            _, chunk = item
            if not await io.send(chunk, sequence=sequence):
                return
            sequence += 1


rows = builder.add(table_actor_spec(append, inputs=2), (left, right))
```

`receive()` returns a sequence number and a `TableChunk`, or `None` at end of input.
The chunk may be spilled. The actor can access the underlying channels and context
for metadata, reloading, and memory reservations.

`map` accepts an async Python evaluator. `map_sync` runs a native actor that
reserves memory, reloads input, and calls a synchronous evaluator. Map evaluators
must finish each chunk without waiting for end of input or sibling branches.

### Table metadata and examples

In `MESSAGE_BEFORE` mode, producers send one `ChannelMetadata` message before their
chunks. Maps need an explicit preservation policy or metadata transform. In Python,
shared outputs also need `fanout_factory=table_fanout`. The table module's
`ActorGraphBuilder` convenience function supplies this hook automatically while
native metadata-aware fanout is developed in RapidsMPF.

See the [pointwise Polars example](../cudf_polars/examples/pointwise_streaming_graph.py)
for scan, projection, and sink composition, and the
[static join example](../cudf_polars/examples/static_join_streaming_graph.py) for
shuffle and broadcast layouts. Static joins currently use `NO_MESSAGES` and require
at least one typed chunk globally per collective input stream. A dedicated
communicator is needed because collective failure can abort it. Failed runs may
leave completed output parts on disk.

The [C++ examples](../../cpp/libcudf_streaming/examples/README.md) cover native
composition and optional Quent tracing.
