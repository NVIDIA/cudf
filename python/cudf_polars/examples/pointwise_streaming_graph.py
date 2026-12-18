# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Run a pointwise cuDF Polars IR fragment through the experimental graph builder."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

import rmm
from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.experimental.actor_graph import (
    map_sync,
    parquet_directory_sink,
    parquet_scan,
)
from rapidsmpf.communicator.single import new_communicator
from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.progress_thread import ProgressThread
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.experimental.actor_graph import ActorGraphBuilder, MetadataMode

from cudf_polars.dsl import ir
from cudf_polars.dsl.translate import Translator
from cudf_polars.streaming.actor_graph.partitioning import maybe_remap_partitioning
from cudf_polars.streaming.actor_graph.utils import (
    _evaluate_chunk_sync,
    _leading_order_keys,
    set_memory_resource,
)


def lower(node, builder, execution):
    """Lower this demo's local scan, row-preserving projection, and directory sink."""
    match node:
        case ir.Scan(
            typ="parquet",
            predicate=None,
            row_index=None,
            skip_rows=0,
            n_rows=-1,
            include_file_paths=None,
            hive_parts=None,
            lake_options=None,
        ):
            return builder.add(
                parquet_scan(node.paths, columns=node.with_columns or ())
            )
        case ir.Select() if node.preserves_output_order:
            input_ordering = None

            def evaluate(ctx, chunk, _metadata):
                return _evaluate_chunk_sync(
                    chunk,
                    (node,),
                    execution,
                    ctx.br(),
                    ordering_metadata=input_ordering,
                    consume_input=True,
                )

            def transform_metadata(ctx, metadata):
                nonlocal input_ordering
                input_ordering = _leading_order_keys(metadata)
                return ChannelMetadata(
                    local_count=metadata.local_count,
                    partitioning=maybe_remap_partitioning(
                        node, metadata.partitioning, context=ctx
                    ),
                    duplicated=metadata.duplicated,
                )

            child = lower(node.children[0], builder, execution)
            return builder.add(
                map_sync(
                    evaluate,
                    estimate_bytes=lambda input_bytes: input_bytes,
                    transform_metadata=transform_metadata,
                ),
                child,
            )
        case ir.Sink(kind="Parquet"):
            (child,) = node.children
            return builder.add(
                parquet_directory_sink(node.path, child.schema),
                lower(child, builder, execution),
            )
        case _:
            raise ValueError(f"Unsupported demo node {type(node).__name__}")


def main():
    """Run the translated graph and check its Parquet output."""
    options = Options(get_environment_variables())
    with TemporaryDirectory() as scratch:
        source = Path(scratch) / "input.parquet"
        output = Path(scratch) / "output"
        table = pl.DataFrame({"a": [8, 4, 5, 6, 1, 2, 3], "b": [2, 0, 1, 0, 2, 3, 4]})
        table.write_parquet(source, row_group_size=4)
        select = pl.scan_parquet(source).select(
            ((pl.col("a") + pl.col("b")) / 2).alias("mean")
        )
        query = select.sink_parquet(output, lazy=True)
        engine = pl.GPUEngine(
            executor="streaming",
            raise_on_fail=True,
            executor_options={"min_device_size": 1 << 30},
        )
        plan = Translator(query._ldf.visit(), engine).translate_ir()
        comm = new_communicator(options, ProgressThread())
        with Context.from_options(
            comm.logger, rmm.mr.get_current_device_resource(), options
        ) as ctx:
            builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
            execution = ir.IRExecutionContext(
                get_cuda_stream=ctx.br().stream_pool.get_stream
            )
            lower(plan, builder, execution)
            with set_memory_resource(ctx.br().device_mr):
                builder.build().run(ctx)

        parts = sorted(output.glob("*.parquet"))
        assert len(parts) == 2, parts
        actual, expected = pl.read_parquet(parts), select.collect()
        assert actual.schema == expected.schema
        assert actual.equals(expected), (actual, expected)
        print(
            f"Scan → Select → Sink: {actual.height} rows, {len(parts)} files, {actual.schema}"
        )


if __name__ == "__main__":
    main()
