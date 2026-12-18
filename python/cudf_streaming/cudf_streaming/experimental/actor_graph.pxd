# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cdef extern from "<cudf_streaming/experimental/join_actors.hpp>" nogil:
    cpdef enum class JoinKind "cudf_streaming::experimental::join_kind":
        INNER
        LEFT
        RIGHT

    cpdef enum class BroadcastSide "cudf_streaming::experimental::broadcast_side":
        LEFT
        RIGHT
