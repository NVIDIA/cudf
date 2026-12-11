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

class MetadataMode(IntEnum):
    NO_MESSAGES = ...
    SINGLE_MESSAGE_FIRST = ...

class MetadataSupport(IntEnum):
    BOTH = ...
    NO_MESSAGES = ...
    SINGLE_MESSAGE_FIRST = ...

class InputProgress(IntEnum):
    UNSPECIFIED = ...
    CHUNKWISE = ...
    DRAIN_FIRST = ...

class JoinKind(IntEnum):
    INNER = ...
    LEFT = ...
    RIGHT = ...

class BroadcastSide(IntEnum):
    LEFT = ...
    RIGHT = ...

_Actor = CppActor | Coroutine[Any, Any, None]
_ActorFactory = Callable[
    [
        Context,
        Channel[TableChunk] | None,
        Channel[TableChunk] | None,
        tuple[int, ...],
        MetadataMode,
    ],
    _Actor,
]
_MultiInputFactory = Callable[
    [
        Context,
        tuple[Channel[TableChunk], ...],
        Channel[TableChunk] | None,
        tuple[int, ...],
        MetadataMode,
    ],
    _Actor,
]
_Path = str | PathLike[str]

class DataReference: ...

class ActorIO:
    @property
    def context(self) -> Context: ...
    @property
    def inputs(self) -> tuple[Channel[TableChunk], ...]: ...
    @property
    def output(self) -> Channel[TableChunk] | None: ...
    @property
    def collective_ids(self) -> tuple[int, ...]: ...
    @property
    def metadata_mode(self) -> MetadataMode: ...
    async def receive(
        self, port: int = 0
    ) -> tuple[int, TableChunk] | None: ...
    async def send(self, chunk: TableChunk, *, sequence: int) -> bool: ...

class ActorSpec:
    def __init__(
        self,
        execute: Callable[[ActorIO], _Actor],
        *,
        inputs: int,
        output: bool = True,
        collective_id_count: int = 0,
        metadata: MetadataSupport = MetadataSupport.NO_MESSAGES,
        progress: InputProgress = InputProgress.UNSPECIFIED,
    ) -> None: ...

class ActorGraph:
    def instantiate(self, context: Context) -> list[_Actor]: ...
    def run(self, context: Context) -> None: ...

class ActorGraphBuilder:
    def __init__(
        self, *, metadata_mode: MetadataMode = MetadataMode.NO_MESSAGES
    ) -> None: ...
    def add(
        self,
        factory: ActorSpec | _ActorFactory | _MultiInputFactory,
        input: DataReference | tuple[DataReference, ...] | None = None,
        *,
        output: bool | None = None,
        collective_id_count: int = 0,
    ) -> DataReference | None: ...
    def build(self, *, collective_ids: Iterable[int] = ()) -> ActorGraph: ...

def parquet_scan(
    paths: Iterable[_Path], *, columns: Iterable[str] = ()
) -> ActorSpec: ...
def parquet_directory_sink(
    directory: _Path, column_names: Iterable[str]
) -> ActorSpec: ...
def hash_shuffle(
    communicator: Communicator, keys: Iterable[int]
) -> ActorSpec: ...
def allgather(communicator: Communicator) -> ActorSpec: ...
def join_partitioned(
    left_keys: Iterable[int], right_keys: Iterable[int], *, kind: JoinKind
) -> ActorSpec: ...
def join_broadcasted(
    left_keys: Iterable[int],
    right_keys: Iterable[int],
    *,
    kind: JoinKind,
    build_side: BroadcastSide,
) -> ActorSpec: ...
def map(
    evaluate: Callable[
        [Context, TableChunk, ChannelMetadata | None], Awaitable[TableChunk]
    ],
    *,
    preserve_metadata: bool = False,
    transform_metadata: Callable[[Context, ChannelMetadata], ChannelMetadata]
    | None = None,
) -> ActorSpec: ...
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
) -> ActorSpec: ...
