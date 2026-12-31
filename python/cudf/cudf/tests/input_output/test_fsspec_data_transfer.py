# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import time

import pytest

from cudf.utils.ioutils import _fsspec_data_transfer


class _SharedPositionFile:
    """File object whose position is shared by all readers, like an fsspec file.

    Yielding after ``seek`` lets a concurrent reader move the position before
    this reader's ``read``, which is what an unsynchronized threaded read can
    run into.
    """

    def __init__(self, data):
        self._data = data
        self._pos = 0
        self.size = len(data)

    def __iter__(self):
        return iter(())

    def seek(self, pos):
        self._pos = pos
        time.sleep(0.01)

    def read(self, nbytes):
        return self._data[self._pos : self._pos + nbytes]


@pytest.mark.parametrize("bytes_per_thread", [32, 100])
def test_fsspec_data_transfer_file_object_threads(bytes_per_thread):
    data = os.urandom(2048)
    fob = _SharedPositionFile(data)
    assert (
        _fsspec_data_transfer(fob, bytes_per_thread=bytes_per_thread) == data
    )
