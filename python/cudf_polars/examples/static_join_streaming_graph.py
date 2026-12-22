# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Translate a Polars equijoin into either static graph, then check both results."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

import rmm
from cudf_streaming.experimental.actor_graph import (
    BroadcastSide,
    JoinKind,
    allgather,
    hash_shuffle,
    join_broadcasted,
    join_partitioned,
    parquet_directory_sink,
    parquet_scan,
)
from rapidsmpf import bootstrap
from rapidsmpf.communicator.single import new_communicator
from rapidsmpf.communicator.ucxx import barrier
from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.progress_thread import ProgressThread
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.experimental.actor_graph import ActorGraphBuilder

from cudf_polars.dsl import ir
from cudf_polars.dsl.expressions.base import Col
from cudf_polars.dsl.translate import Translator


def lower(node, builder, comm, *, broadcast):
    """Lower local scans and unordered joins on plain column keys."""
    match node:
        case ir.Scan(typ="parquet", predicate=None, n_rows=-1, skip_rows=0):
            return builder.add(
                parquet_scan(
                    node.paths[comm.rank :: comm.nranks],
                    columns=node.with_columns or (),
                )
            )
        case ir.Join(predicate=None):
            how, nulls_equal, slice_, _, coalesce, order = node.options
            if (
                how not in ("Inner", "Left", "Right")
                or nulls_equal
                or slice_ is not None
                or coalesce
                or order != "none"
                or not all(
                    isinstance(key.value, Col)
                    for key in (*node.left_on, *node.right_on)
                )
            ):
                raise ValueError("This example requires a plain unordered equijoin")
            kind = JoinKind[how.upper()]
            left, right = node.children
            left_keys = [
                list(left.schema).index(key.value.name) for key in node.left_on
            ]
            right_keys = [
                list(right.schema).index(key.value.name) for key in node.right_on
            ]
            lhs = lower(left, builder, comm, broadcast=broadcast)
            rhs = lower(right, builder, comm, broadcast=broadcast)
            if broadcast:
                side = (
                    BroadcastSide.LEFT
                    if kind == JoinKind.RIGHT
                    else BroadcastSide.RIGHT
                )
                if side == BroadcastSide.LEFT:
                    lhs = builder.add(allgather(comm), lhs)
                else:
                    rhs = builder.add(allgather(comm), rhs)
                actor = join_broadcasted(
                    left_keys, right_keys, kind=kind, build_side=side
                )
            else:
                lhs = builder.add(hash_shuffle(comm, left_keys), lhs)
                rhs = builder.add(hash_shuffle(comm, right_keys), rhs)
                actor = join_partitioned(left_keys, right_keys, kind=kind)
            return builder.add(actor, (lhs, rhs))
        case _:
            raise ValueError(f"Unsupported demo node {type(node).__name__}")


def main():
    """Read shared inputs and write one directory per strategy and rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Fresh shared scratch directory")
    parser.add_argument("--how", choices=("inner", "left", "right"), default="left")
    args = parser.parse_args()
    options = Options(get_environment_variables())
    progress = ProgressThread()
    launched = bootstrap.is_running_with_rrun()
    comm = (
        bootstrap.create_ucxx_comm(progress_thread=progress, options=options)
        if launched
        else new_communicator(options, progress)
    )
    left_paths = [args.directory / f"left-{i}.parquet" for i in range(2)]
    right_paths = [args.directory / f"right-{i}.parquet" for i in range(2)]
    if comm.rank == 0:
        args.directory.mkdir(exist_ok=True)
        for paths, key, payload, values in (
            (left_paths, "lk", "left", [[1, 2, None], [2, 5]]),
            (right_paths, "rk", "right", [[2, 2], [3, None]]),
        ):
            for path, keys in zip(paths, values, strict=True):
                pl.DataFrame(
                    {key: keys, payload: list(range(len(keys)))}
                ).write_parquet(path)
    if launched:
        barrier(comm)
    query = pl.scan_parquet(left_paths).join(
        pl.scan_parquet(right_paths),
        left_on="lk",
        right_on="rk",
        how=args.how,
        coalesce=False,
    )
    engine = pl.GPUEngine(executor="streaming", raise_on_fail=True)
    plan = Translator(query._ldf.visit(), engine).translate_ir()
    with Context.from_options(
        comm.logger, rmm.mr.get_current_device_resource(), options
    ) as ctx:
        for strategy, ids in (("shuffle", (0, 1)), ("broadcast", (2,))):
            builder = ActorGraphBuilder()
            result = lower(plan, builder, comm, broadcast=strategy == "broadcast")
            output = args.directory / strategy / f"rank-{comm.rank}"
            builder.add(parquet_directory_sink(output, plan.schema), result)
            builder.build(collective_ids=ids).run(ctx)
    if launched:
        barrier(comm)
    if comm.rank == 0:
        expected = query.collect().sort(pl.all())
        for strategy in ("shuffle", "broadcast"):
            parts = sorted((args.directory / strategy).glob("rank-*/part-*.parquet"))
            actual = pl.read_parquet(parts).sort(pl.all())
            assert actual.equals(expected), (strategy, actual, expected)
            print(f"{strategy}: {actual.height} rows match Polars")


if __name__ == "__main__":
    main()
