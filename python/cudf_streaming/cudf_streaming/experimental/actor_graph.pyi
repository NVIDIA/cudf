# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine, Iterable
from enum import IntEnum
from os import PathLike
from typing import Any

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import AvailableTableChunk, TableChunk
from rapidsmpf.communicator.communicator import Communicator
from rapidsmpf.streaming.core.actor import CppActor
from rapidsmpf.streaming.core.channel import Channel
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.core.fanout import FanoutPolicy
from rapidsmpf.streaming.experimental.actor_graph import (
    ActorGraphBuilder as _GraphBuilder,
    ActorIO as _GenericActorIO,
    ActorSpec as _ActorSpec,
    InputProgress as InputProgress,
    MetadataMode as MetadataMode,
)

class JoinKind(IntEnum):
    INNER = ...
    LEFT = ...
    RIGHT = ...

class BroadcastSide(IntEnum):
    LEFT = ...
    RIGHT = ...

_Actor = CppActor | Coroutine[Any, Any, None]
_Path = str | PathLike[str]

class ActorIO:
    @property
    def context(self) -> Context: ...
    @property
    def inputs(self) -> tuple[Channel[TableChunk], ...]: ...
    @property
    def output(self) -> Channel[TableChunk] | None: ...
    @property
    def outputs(self) -> tuple[Channel[TableChunk], ...]: ...
    @property
    def collective_ids(self) -> tuple[int, ...]: ...
    @property
    def metadata_mode(self) -> MetadataMode: ...
    async def receive(
        self, port: int = 0
    ) -> tuple[int, TableChunk] | None: ...
    async def send(self, chunk: TableChunk, *, sequence: int) -> bool: ...

def table_actor_spec(
    execute: Callable[[ActorIO], _Actor],
    *,
    inputs: int,
    outputs: int = 1,
    collective_id_count: int = 0,
    metadata: Iterable[MetadataMode] = (MetadataMode.NO_MESSAGES,),
    progress: InputProgress = InputProgress.UNSPECIFIED,
) -> _ActorSpec: ...
def ActorGraphBuilder(
    *,
    metadata_mode: MetadataMode = MetadataMode.NO_MESSAGES,
) -> _GraphBuilder: ...
def table_fanout(
    io: _GenericActorIO,
    policy: FanoutPolicy,
    producer_index: int,
) -> CppActor: ...
def parquet_scan(
    paths: Iterable[_Path], *, columns: Iterable[str] = ()
) -> _ActorSpec: ...
def parquet_directory_sink(
    directory: _Path, column_names: Iterable[str]
) -> _ActorSpec: ...
def hash_shuffle(
    communicator: Communicator, keys: Iterable[int]
) -> _ActorSpec: ...
def allgather(communicator: Communicator) -> _ActorSpec: ...
def join_partitioned(
    left_keys: Iterable[int], right_keys: Iterable[int], *, kind: JoinKind
) -> _ActorSpec: ...
def join_broadcasted(
    left_keys: Iterable[int],
    right_keys: Iterable[int],
    *,
    kind: JoinKind,
    build_side: BroadcastSide,
) -> _ActorSpec: ...
def map(
    evaluate: Callable[
        [Context, TableChunk, ChannelMetadata | None], Awaitable[TableChunk]
    ],
    *,
    preserve_metadata: bool = False,
    transform_metadata: Callable[[Context, ChannelMetadata], ChannelMetadata]
    | None = None,
) -> _ActorSpec: ...
def map_sync(
    evaluate: Callable[
        [Context, AvailableTableChunk, ChannelMetadata | None],
        AvailableTableChunk,
    ],
    *,
    estimate_bytes: Callable[[int], int],
    preserve_metadata: bool = False,
    transform_metadata: Callable[[Context, ChannelMetadata], ChannelMetadata]
    | None = None,
) -> _ActorSpec: ...
