# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine, Iterable
from enum import IntEnum
from os import PathLike
from typing import Any

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import AvailableTableChunk, TableChunk
from rapidsmpf.streaming.core.actor import CppActor
from rapidsmpf.streaming.core.channel import Channel
from rapidsmpf.streaming.core.context import Context

class MetadataMode(IntEnum):
    NO_MESSAGES = ...
    SINGLE_MESSAGE_FIRST = ...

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
_Path = str | PathLike[str]

class DataReference: ...

class ActorGraph:
    def instantiate(self, context: Context) -> list[_Actor]: ...
    def run(self, context: Context) -> None: ...

class ActorGraphBuilder:
    def __init__(
        self, *, metadata_mode: MetadataMode = MetadataMode.NO_MESSAGES
    ) -> None: ...
    def add(
        self,
        factory: _ActorFactory,
        input: DataReference | None = None,
        *,
        output: bool | None = None,
        collective_id_count: int = 0,
    ) -> DataReference | None: ...
    def build(self, *, collective_ids: Iterable[int] = ()) -> ActorGraph: ...

def parquet_scan(
    paths: Iterable[_Path], *, columns: Iterable[str] = ()
) -> _ActorFactory: ...
def parquet_directory_sink(
    directory: _Path, column_names: Iterable[str]
) -> _ActorFactory: ...
def map(
    evaluate: Callable[
        [Context, TableChunk, ChannelMetadata | None], Awaitable[TableChunk]
    ],
    *,
    preserve_metadata: bool = False,
    transform_metadata: Callable[[Context, ChannelMetadata], ChannelMetadata]
    | None = None,
) -> _ActorFactory: ...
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
) -> _ActorFactory: ...
